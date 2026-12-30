"""TRAP4-Morad Bot — escáner de SEÑALES a Telegram (BingX perpetuos).

SOLO SEÑALES: este bot no coloca órdenes en ningún momento. No hay claves
de exchange, no hay código de trading. Las señales se emiten sobre la ÚLTIMA
VELA CERRADA (sin repintado) y la entrada real sería en la vela siguiente.

Uso:
    python main.py            # bucle continuo
    python main.py --once     # una pasada (smoke test / cron)
"""
from __future__ import annotations

import argparse
import logging
import signal as os_signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from clm import confluence
from config import Config, ConfigError, get_config
from exchange import Exchange, MarketPaused, _TF_MS
from notify import TelegramNotifier
from trap_strategy import compute_signals

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("main")

_shutdown = False


def _handle_sigterm(signum, frame) -> None:  # noqa: ANN001
    global _shutdown
    _shutdown = True
    log.info("SIGTERM recibido: apagado limpio en curso...")


def format_signal(symbol: str, side: int, row, prev_close: float) -> str:
    direction = "LONG" if side == 1 else "SHORT"
    entry = row["close"]
    stop = row["stop"]
    target = row["target"]
    dist_stop = abs(entry - stop)
    rr = abs(target - entry) / dist_stop if dist_stop > 0 else 0.0
    stop_pct = dist_stop / entry * 100.0
    chg = (entry - prev_close) / prev_close * 100.0 if prev_close > 0 else 0.0
    return (
        f"🎯 TRAP4-Morad · {direction} {symbol}\n"
        f"Entrada (vela siguiente): {entry:.6g}\n"
        f"Stop: {stop:.6g} ({stop_pct:.2f}%)\n"
        f"Objetivo (EMA base): {target:.6g}\n"
        f"R:R objetivo: {rr:.2f}\n"
        f"Cierre vela señal: {chg:+.2f}% | vela cerrada\n"
        f"⚠️ Solo señal: este bot NO opera. Gestiona el riesgo tú."
    )


def analyze(cfg: Config, ex: Exchange, symbol: str) -> dict | None:
    """Analiza un símbolo. Devuelve la señal de la última vela cerrada o None."""
    if _shutdown:
        return None
    df = ex.fetch_closed_ohlcv(symbol, cfg.timeframe, cfg.candles)
    if len(df) < 200:
        return None
    tf_ms = _TF_MS[cfg.timeframe]
    if int(df["ts"].iloc[-1]) < (int(time.time() * 1000) // tf_ms - 2) * tf_ms:
        return None  # datos atrasados (par parado o sin actividad)
    res = compute_signals(df, cfg.trap)
    last = res.iloc[-1]
    side = int(last["signal"])
    if side == 0:
        return None
    score, reasons = 0, []
    if cfg.timeframe == "5m":  # las confluencias CLM están definidas para 5m
        score, reasons = confluence(df, len(df) - 1, side)
        if score < cfg.clm_min_score:
            return None
    return {"symbol": symbol, "side": side, "row": last, "ts": int(last["ts"]),
            "prev_close": float(res.iloc[-2]["close"]), "score": score, "reasons": reasons}


def scan_once(cfg: Config, ex: Exchange, tg: TelegramNotifier,
              last_signal_ts: dict[str, int], symbols: list[str]) -> int:
    """Una pasada por todos los símbolos. Devuelve nº de señales enviadas."""
    start = time.time()
    found: list[dict] = []
    errors = 0
    active = [s for s in symbols if not ex.is_paused(s)]
    paused = len(symbols) - len(active)
    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futures = {pool.submit(analyze, cfg, ex, s): s for s in active}
        for fut in as_completed(futures):
            try:
                sig = fut.result()
            except MarketPaused:
                paused += 1
                continue
            except Exception as exc:  # noqa: BLE001 — un símbolo no mata el escaneo
                errors += 1
                log.warning("%s falló: %s", futures[fut], exc)
                continue
            if sig and last_signal_ts.get(sig["symbol"]) != sig["ts"]:
                found.append(sig)
    found.sort(key=lambda x: x["score"], reverse=True)
    sent = 0
    for sig in found[:cfg.max_signals]:
        msg = format_signal(sig["symbol"], sig["side"], sig["row"], sig["prev_close"])
        if cfg.timeframe == "5m":
            msg += f"\nConfluencias CLM: {sig['score']}/5"
            msg += "".join(f"\n  • {r}" for r in sig["reasons"])
        if tg.send(msg):
            last_signal_ts[sig["symbol"]] = sig["ts"]
            sent += 1
        else:
            log.error("No se pudo enviar la señal de %s", sig["symbol"])
    log.info("Escaneo: %d pares en %.0fs, %d señales, %d enviadas, %d pausados, %d errores",
             len(symbols), time.time() - start, len(found), sent, paused, errors)
    return sent


def main() -> int:
    parser = argparse.ArgumentParser(description="Bot de señales TRAP4-Morad (solo Telegram)")
    parser.add_argument("--once", action="store_true", help="una pasada y salir")
    args = parser.parse_args()

    os_signal.signal(os_signal.SIGTERM, _handle_sigterm)
    os_signal.signal(os_signal.SIGINT, _handle_sigterm)

    try:
        cfg = get_config()
    except ConfigError as exc:
        log.error("%s", exc)
        return 2

    ex = Exchange()
    ex.interval = 1.0 / cfg.req_per_sec
    tg = TelegramNotifier(cfg.tg_token, cfg.tg_chat_id)
    log.info("Bot de señales iniciado. SOLO SEÑALES (no opera).")

    last_signal_ts: dict[str, int] = {}
    symbols: list[str] = [] if cfg.all_symbols else cfg.symbols
    loaded_at = 0.0
    last_candle = -1
    total = 0
    tf_ms = _TF_MS[cfg.timeframe]

    while not _shutdown:
        try:
            if cfg.all_symbols and time.time() - loaded_at > 3600:
                symbols = ex.all_swap_symbols(cfg.min_vol_usdt, cfg.include_tradfi)
                loaded_at = time.time()
                log.info("Universo: %d perpetuos USDT (%s TradFi)", len(symbols),
                         "con" if cfg.include_tradfi else "sin")
            else:
                ex.ex.load_markets()
            # un escaneo por vela cerrada, con 5s de margen
            candle = int((time.time() * 1000 - 5000) // tf_ms)
            if candle != last_candle or args.once:
                total += scan_once(cfg, ex, tg, last_signal_ts, symbols)
                last_candle = candle
        except Exception as exc:  # noqa: BLE001 — el bucle nunca muere
            log.exception("Ciclo falló (sigue vivo): %s", exc)
            if args.once:
                return 1
        if args.once:
            break
        for _ in range(5):
            if _shutdown:
                break
            time.sleep(1)
    log.info("Apagado limpio. Señales enviadas en esta sesión: %d", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
