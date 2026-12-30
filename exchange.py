"""Acceso a datos públicos de BingX (SOLO LECTURA: tickers/velas).

Sin claves de API: este bot de señales no necesita ni usa acceso a cuenta.
"""
from __future__ import annotations

import logging
import re
import threading
import time

import ccxt
import pandas as pd

log = logging.getLogger("exchange")

_TF_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000,
}

# Perpetuos que NO son cripto: acciones (NCSK), índices (NCSI), materias
# primas (NCCO) y divisas (NCFX). Muchos cierran fuera de horario de bolsa.
_TRADFI_PREFIXES = ("NCSK", "NCSI", "NCCO", "NCFX")


class MarketPaused(Exception):
    """El par está pausado en BingX (error 109415): no es un fallo del bot."""


class Exchange:
    def __init__(self) -> None:
        self.ex = ccxt.bingx({"enableRateLimit": True})
        self._lock = threading.Lock()
        self._next = 0.0
        self.interval = 0.125  # segundos entre peticiones del escáner
        self._paused_until: dict[str, int] = {}  # símbolo -> reapertura (ms)

    def is_paused(self, symbol: str) -> bool:
        return time.time() * 1000 < self._paused_until.get(symbol, 0)

    def _throttle(self) -> None:
        """Límite de ritmo compartido por todos los hilos."""
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if wait:
            time.sleep(wait)

    def all_swap_symbols(self, min_vol_usdt: float = 0.0,
                         include_tradfi: bool = False) -> list[str]:
        """Perpetuos USDT activos (solo cripto salvo include_tradfi),
        opcionalmente filtrados por volumen 24h."""
        markets = self.ex.load_markets(True)
        syms = sorted(s for s, m in markets.items()
                      if m.get("swap") and m.get("linear") and m.get("quote") == "USDT"
                      and m.get("active") is not False)
        if not include_tradfi:
            syms = [s for s in syms if not s.startswith(_TRADFI_PREFIXES)]
        if min_vol_usdt > 0:
            tickers = self.ex.fetch_tickers(params={"type": "swap"})
            syms = [s for s in syms
                    if (tickers.get(s, {}).get("quoteVolume") or 0) >= min_vol_usdt]
        return syms

    def fetch_closed_ohlcv(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Velas CERRADAS únicamente (descarta la vela en curso).

        Devuelve DataFrame con columnas: ts, open, high, low, close, volume.
        """
        tf_ms = _TF_MS[timeframe]
        now_ms = int(time.time() * 1000)
        # La vela cuyo cierre aún no ha ocurrido está en curso: la excluimos.
        last_closed_open = (now_ms // tf_ms) * tf_ms - tf_ms
        self._throttle()
        try:
            raw = self.ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit + 2)
        except ccxt.ExchangeError as exc:
            msg = str(exc)
            if '"code":109415' not in msg:
                raise
            # El mensaje trae la próxima sesión: "... UTC (1798704195000) to ..."
            reopen = re.search(r"\((\d{13})\)", msg)
            if reopen:
                self._paused_until[symbol] = int(reopen.group(1))
            raise MarketPaused(symbol) from exc
        rows = sorted(r for r in raw if r[0] <= last_closed_open)
        if not rows:
            return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        return df.astype({"ts": "int64", "open": float, "high": float,
                          "low": float, "close": float, "volume": float})

    def fetch_history(self, symbol: str, timeframe: str, max_calls: int = 30) -> pd.DataFrame:
        """Histórico paginado (para backtest). BingX 5m da ~45 días.

        VERIFICADO EN VIVO: BingX ignora `since` en fetch_ohlcv (devuelve
        siempre la ventana más reciente); la paginación hacia atrás funciona
        con params={'until': <ts>} (devuelve velas anteriores a ese ts).
        """
        tf_ms = _TF_MS[timeframe]
        now_ms = int(time.time() * 1000)
        last_closed_open = (now_ms // tf_ms) * tf_ms - tf_ms
        all_rows: list[list] = []
        until: int | None = None
        for _ in range(max_calls):
            params = {"until": until} if until is not None else {}
            batch = self.ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=1000, params=params)
            batch = [r for r in batch if r[0] <= last_closed_open]
            if not batch:
                break
            all_rows = batch + all_rows
            if len(all_rows) >= 2 and all_rows[-1][0] - all_rows[0][0] >= 44 * 86_400_000:
                break  # BingX 5m no da más de ~45 días
            until = batch[0][0] - 1
            time.sleep(self.ex.rateLimit / 1000.0)
        # dedup por timestamp y orden cronológico
        seen: dict[int, list] = {}
        for r in all_rows:
            seen[r[0]] = r
        rows = [seen[k] for k in sorted(seen)]
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        return df.astype({"ts": "int64", "open": float, "high": float,
                          "low": float, "close": float, "volume": float})
