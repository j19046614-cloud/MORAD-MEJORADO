"""Confluencias del "Cartel Liquidity Model 5m" (Pine) sobre velas CERRADAS.

No genera señales: puntúa de 0 a 5 las señales TRAP4. Solo usa velas <= i.
Aproximaciones: sin delta intravela (la absorción usa la forma de la vela);
sin DXY, pips ni parámetros pensados para el oro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trap_strategy import _atr, _rsi

WINDOW = 1000          # mismas velas en vivo y en backtest
_TF5 = 300_000
_DAY = 86_400_000


def _pivots(x: np.ndarray, n: int, high: bool) -> list[int]:
    """Índices de pivotes ya confirmados (con n velas a cada lado)."""
    f = np.max if high else np.min
    return [k for k in range(n, len(x) - n) if x[k] == f(x[k - n:k + n + 1])]


def _bias(df: pd.DataFrame, tf_ms: int, n: int = 2) -> int:
    """Sesgo por rotura de estructura en TF superior (solo velas HTF cerradas)."""
    g = df.groupby(df["ts"] // tf_ms).agg(high=("high", "max"), low=("low", "min"),
                                          close=("close", "last"))
    close_time = int(df["ts"].iloc[-1]) + _TF5
    g = g[(g.index + 1) * tf_ms <= close_time]
    h, l, c = (g[k].to_numpy(float) for k in ("high", "low", "close"))
    ph, pl = set(_pivots(h, n, True)), set(_pivots(l, n, False))
    lh = ll = None
    d = 0
    for i in range(len(c)):
        if i - n in ph:
            lh = h[i - n]
        if i - n in pl:
            ll = l[i - n]
        if lh is not None and c[i] > lh:
            d, lh = 1, None
        if ll is not None and c[i] < ll:
            d, ll = -1, None
    return d


def _levels(ts, h, l, atr) -> list[tuple[str, float, int, bool]]:
    """(nombre, precio, índice desde el que existe, es_máximo)."""
    out = []
    day = ts // _DAY
    hour = (ts % _DAY) // 3_600_000
    for d in np.unique(day):
        # día anterior (solo si está completo en la ventana)
        m = np.where(day == d)[0]
        nxt = np.where(day == d + 1)[0]
        if len(m) == 288 and len(nxt):
            out += [("PDH", h[m].max(), nxt[0], True), ("PDL", l[m].min(), nxt[0], False)]
        for name, a, b in (("Asia", 0, 7), ("Londres", 7, 13), ("NY", 13, 17)):
            s = m[(hour[m] >= a) & (hour[m] < b)]
            if len(s) == (b - a) * 12 and s[-1] + 1 < len(ts):
                out += [(f"{name} H", h[s].max(), s[-1] + 1, True),
                        (f"{name} L", l[s].min(), s[-1] + 1, False)]
    for arr, is_high, name in ((h, True, "EQH"), (l, False, "EQL")):
        p = _pivots(arr, 8, is_high)
        for a, b in zip(p, p[1:]):
            if abs(arr[a] - arr[b]) <= atr[b] * 0.20:
                price = max(arr[a], arr[b]) if is_high else min(arr[a], arr[b])
                out.append((name, price, b + 9, is_high))
    return out


def confluence(df: pd.DataFrame, i: int, side: int) -> tuple[int, list[str]]:
    """Puntuación 0-5 de la señal de la vela i (side +1 long / -1 short)."""
    w = df.iloc[max(0, i + 1 - WINDOW): i + 1]
    ts = w["ts"].to_numpy(np.int64)
    o, h, l, c = (w[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(w)
    reasons: list[str] = []

    for tf_ms, name in ((3_600_000, "1H"), (900_000, "15m")):
        if _bias(w, tf_ms) == side:
            reasons.append(f"Sesgo {name} a favor")

    atr = _atr(c, h, l, 14)
    for name, price, start, is_high in _levels(ts, h, l, atr):
        if is_high != (side == -1) or start >= n:
            continue
        x = h if is_high else l
        hits = np.where(x[start:] > price if is_high else x[start:] < price)[0]
        if not len(hits):
            continue
        k = start + hits[0]  # primera vez que se toca el nivel
        back = c[k] < price if is_high else c[k] > price
        if back and n - 1 - k <= 8:
            reasons.append(f"Barrido de {name}")
            break

    r = _rsi(c, 14)
    p = _pivots(l if side == 1 else h, 8, side == -1)
    if len(p) >= 2:
        a, b = p[-2], p[-1]
        diverge = (l[b] < l[a] and r[b] > r[a]) if side == 1 else (h[b] > h[a] and r[b] < r[a])
        if diverge and n - 1 - (b + 8) <= 24:
            reasons.append("Divergencia RSI")

    for k in range(max(12, n - 12), n):
        mid = (h[k] + l[k]) / 2
        if side == 1:
            absorb = l[k] < l[k - 12:k].min() and c[k] > o[k] and c[k] > mid
        else:
            absorb = h[k] > h[k - 12:k].max() and c[k] < o[k] and c[k] < mid
        if absorb:
            reasons.append("Vela de absorción")
            break
    return len(reasons), reasons
