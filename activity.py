"""How busy is a coin right now, compared with its own normal? Builds the tables used by the notebook.

    python activity.py        reads data/{COIN}.parquet, writes results/

The day is split into three 8-hour sessions, named after the Asian day: east 00-08, central 08-16, west 16-24 UTC.

    normal     weighted average daily volume of the previous 7 days (weights 7..1, yesterday counts most)
    activity   session volume so far / what `normal` would have traded by now.  1 = normal, 2 = twice as busy
    seasonal   the same, but "by now" uses the usual volume of these minutes of the day over the previous 28 days
"""
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).parent
DAY, SESSION, WARMUP = 1440, 480, 60                 # minutes
BIG_COIN = 10_000_000                                # $ a day. Smaller coins need a stronger signal
THRESHOLD_BIG, THRESHOLD_SMALL = 2.0, 4.0
UP_MOVE = 0.03
HOLDS = (60, 240)                                    # minutes
SKIP_DAY = "2025-10-10"                              # market-wide liquidation crash: one event would dominate


def load(path) -> tuple[int, dict]:
    """Whole UTC days on a gapless minute grid. Returns the first day number and arrays shaped (days, 1440)."""
    t = pl.read_parquet(path, columns=["opentime", "open", "high", "quote_volume"])
    minute = t["opentime"].to_numpy() // 60_000
    first, last = -(-minute.min() // DAY), (minute.max() + 1) // DAY
    keep = (minute >= first * DAY) & (minute < last * DAY)
    grid = {}
    for name in ("open", "high", "quote_volume"):
        x = np.full((last - first) * DAY, 0.0 if name == "quote_volume" else np.nan)
        x[minute[keep] - first * DAY] = t[name].to_numpy()[keep]
        grid[name] = x.reshape(-1, DAY)
    return int(first), grid


def normal_volume(volume: np.ndarray) -> np.ndarray:
    """Per day: weighted average of the previous 7 days' volume. NaN for the first 7 days."""
    daily = volume.sum(axis=1)
    out = np.full(len(daily), np.nan)
    for lag, weight in zip(range(1, 8), range(7, 0, -1)):
        out[7:] = np.nan_to_num(out[7:]) + daily[7 - lag:len(daily) - lag] * weight / 28
    return out


def activity(volume: np.ndarray, normal: np.ndarray, usual_share=None) -> np.ndarray:
    """Session volume so far / expected so far, at the END of each minute. Shape (days, 3, 480)."""
    traded = np.cumsum(volume.reshape(-1, 3, SESSION), axis=2)
    if usual_share is None:
        expected = np.broadcast_to(np.arange(1, SESSION + 1) / DAY, traded.shape)
    else:
        expected = np.cumsum(usual_share.reshape(-1, 3, SESSION), axis=2)
    with np.errstate(all="ignore"):
        return traded / (normal[:, None, None] * expected)


def usual_shares(volume: np.ndarray) -> np.ndarray:
    """Per day and minute: this minute's usual share of a day's volume, over the previous 28 days."""
    with np.errstate(all="ignore"):
        share = volume / volume.sum(axis=1, keepdims=True)
    total = np.concatenate([np.zeros((1, DAY)), np.cumsum(np.nan_to_num(share), axis=0)])
    out = np.full_like(volume, np.nan)
    out[28:] = (total[28:-1] - total[:-29]) / 28
    return out


def rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    """Median of the last `window` values along the last axis; fewer values at the start (as in the original scanner)."""
    flat = pl.DataFrame({"row": np.repeat(np.arange(x.size // x.shape[-1]), x.shape[-1]), "x": x.ravel()})
    return flat.select(pl.col("x").rolling_median(window, min_samples=1).over("row")).to_series().to_numpy().reshape(x.shape)


def later_return(price: np.ndarray, at: np.ndarray, hold: int) -> np.ndarray:
    """bps from the open one minute after minute `at` has ended to the open `hold` minutes later."""
    entry, end = at + 2, at + 2 + hold
    ok = end < len(price)
    out = np.full(len(at), np.nan)
    out[ok] = np.log(price[end[ok]] / price[entry[ok]]) * 1e4
    return out


def coin_tables(path):
    coin = Path(path).stem
    first, g = load(path)
    price, volume = g["open"].ravel(), g["quote_volume"]
    normal = normal_volume(volume)
    flat, seasonal = activity(volume, normal), activity(volume, normal, usual_shares(volume))
    days = len(normal)
    day, session = np.repeat(np.arange(days), 3), np.tile(np.arange(3), days)
    start = day * DAY + session * SESSION

    # Table 1: one row per session, looked at one hour after it opened.
    at = start + WARMUP - 1
    base = {"coin": np.full(len(day), coin), "day": first + day, "session": session, "normal": normal[day],
            "activity": flat[:, :, WARMUP - 1].ravel(), "seasonal": seasonal[:, :, WARMUP - 1].ravel(),
            "move_so_far": np.log(price[at] / price[start]) * 1e4}
    sessions = pl.DataFrame(base | {f"next_{h}m": later_return(price, at, h) for h in HOLDS})

    # Table 2: the scanner. First minute of each session whose 60-minute median activity is above the threshold.
    limit = np.where(normal >= BIG_COIN, THRESHOLD_BIG, THRESHOLD_SMALL)[:, None, None]
    median = rolling_median(flat, 60)
    opening = g["open"].reshape(days, 3, SESSION)[:, :, :1]
    is_up = g["high"].reshape(days, 3, SESSION) >= opening * (1 + UP_MOVE)
    late = np.arange(SESSION) >= WARMUP - 1
    rules = {"original": median >= limit, "original + 3% up": (median >= limit) & is_up,
             "after 1 hour": (median >= limit) & late, "after 1 hour + 3% up": (median >= limit) & late & is_up}
    fired = []
    for name, hit in rules.items():
        hit = hit.reshape(-1, SESSION)
        rows = np.flatnonzero(hit.any(axis=1))
        minute = hit[rows].argmax(axis=1)
        at = start[rows] + minute
        fired.append(pl.DataFrame({"rule": np.full(len(rows), name), "coin": np.full(len(rows), coin), "day": first + day[rows], "session": session[rows],
                                   "minute": minute} | {f"next_{h}m": later_return(price, at, h) for h in HOLDS}))

    # Table 3: volume by hour and weekday, as a share of the coin's normal hour.
    with np.errstate(all="ignore"):
        share = volume.reshape(days, 24, 60).sum(axis=2) / (normal[:, None] / 24)
    clock = pl.DataFrame({"coin": np.full(days * 24, coin), "day": first + np.repeat(np.arange(days), 24), "hour": np.tile(np.arange(24), days), "volume": share.ravel()})
    return sessions, pl.concat(fired), clock


if __name__ == "__main__":
    files = sorted((HERE / "data").glob("*.parquet"))
    with multiprocessing.get_context("spawn").Pool(3) as pool:
        parts = pool.map(coin_tables, files, chunksize=1)
    date = pl.from_epoch(pl.col("day"), "d").alias("date")
    for i, name in enumerate(("sessions", "signals", "clock")):
        t = pl.concat([p[i] for p in parts]).fill_nan(None).with_columns(date).drop("day")
        t = t.filter(pl.col("date") != pl.lit(SKIP_DAY).str.to_date())
        if name == "clock":
            t = t.drop_nulls().group_by(pl.col("date").dt.weekday().alias("weekday"), "hour").agg(pl.col("volume").median()).sort("weekday", "hour")
        t.write_parquet(HERE / "results" / f"{name}.parquet")
        print(name, t.shape)
