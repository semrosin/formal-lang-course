"""Descriptive statistics and conservative comparisons for the third series."""

import numpy as np
import pandas as pd
from scipy.stats import binom, shapiro

KEYS = [
    "graph",
    "query",
    "stage",
    "population",
    "size",
    "seed",
    "algorithm",
    "matrix",
    "frontier",
]
CASE = ["graph", "query"]
POINT = [*CASE, "population", "size"]
MARGIN = 1.05


def summarize(raw, repeats=40):
    """Distribution-free two-sided interval for the median via order statistics."""
    series = raw.groupby(KEYS)
    if (
        raw.empty
        or (raw.ns <= 0).any()
        or raw.duplicated(KEYS + ["repeat"]).any()
        or not (series.size() == repeats).all()
    ):
        raise ValueError("Missing or repeated measurements")
    if raw[KEYS].isna().any().any() or not raw["repeat"].between(0, repeats - 1).all():
        raise ValueError("Invalid series identifiers")
    if not (
        (raw.productive >= 0)
        & (raw.productive <= raw["size"])
        & (raw.productive <= raw.pairs)
    ).all():
        raise ValueError("Invalid source counts")
    data = raw.sort_values(KEYS + ["ns"])
    values = data.ns.to_numpy().reshape(-1, repeats) / 1e6
    # P(X <= k-1) <= .025, X ~ Binomial(repeats, .5)
    k = int(binom.ppf(0.025, repeats, 0.5))
    result = (
        data.iloc[::repeats][KEYS + ["productive", "pairs"]]
        .reset_index(drop=True)
        .copy()
    )
    result["ms"] = np.median(values, axis=1)
    result["mean"] = values.mean(axis=1)
    result["sd"] = values.std(axis=1, ddof=1)
    result["cv"] = result.sd / result["mean"]
    result["lo"] = values[:, k - 1]
    result["hi"] = values[:, -k]
    result["shapiro_p"] = shapiro(values, axis=1).pvalue
    q1, q3 = np.quantile(values, [0.25, 0.75], axis=1)
    delta = 1.5 * (q3 - q1)
    result["outliers"] = (
        (values < (q1 - delta)[:, None]) | (values > (q3 + delta)[:, None])
    ).sum(axis=1)
    return result


def formats(summary):
    from .benchmark import FORMATS, LAYOUTS

    runs = summary.query("stage=='format'").copy()
    runs["layout"] = runs.matrix.str.upper() + "/" + runs.frontier.str.upper()
    rows = []
    for (graph, q, algo, size), frame in runs.groupby(CASE + ["algorithm", "size"]):
        ranked = frame.sort_values("ms")
        required = {(fmt, "-") for fmt in FORMATS} if algo == "tensor" else set(LAYOUTS)
        if (
            len(ranked) != len(required)
            or set(zip(frame.matrix, frame.frontier)) != required
        ):
            raise ValueError("Incomplete format comparison")
        best = ranked.iloc[0]
        rest = ranked.iloc[1:]
        winner = best.layout if best.hi * MARGIN < rest.lo.min() else "неясно"
        rows.append((graph, q, algo, size, best.layout, winner))
    return pd.DataFrame(rows, columns=CASE + ["algorithm", "size", "fastest", "winner"])


def compare(summary):
    """Compare every seed at the measured size, including full-set copy cost."""
    tensors = summary.query("algorithm=='tensor'").set_index(CASE + ["matrix"])
    cols = ["ms", "lo", "hi"]
    scales = summary.query("stage=='scale'")
    idx = POINT + ["seed"]
    bfs = scales.query("algorithm=='bfs'").set_index(idx)
    filt = scales.query("algorithm=='filter'").set_index(idx)
    if not bfs.index.equals(filt.index) or not bfs.pairs.equals(filt.pairs):
        raise ValueError("Unpaired answers")
    out = (
        filt.reset_index()
        .join(
            tensors[cols].add_prefix("tensor_"),
            on=CASE + ["matrix"],
            validate="many_to_one",
        )
        .set_index(idx)
    )
    for c in cols:
        out["all_" + c] = out["tensor_" + c] + out[c]
        out["bfs_" + c] = bfs[c]
    out["ratio"] = out.bfs_ms / out.all_ms
    out["low"] = out.bfs_lo / out.all_hi
    out["high"] = out.bfs_hi / out.all_lo
    out["no_copy_ratio"] = out.bfs_ms / out.tensor_ms
    if out.low.isna().any():
        raise ValueError("Missing tensor time")
    points = (
        out.groupby(level=POINT)
        .agg(
            ratio=("ratio", "median"),
            low=("low", "min"),
            high=("high", "max"),
            productive=("productive", "median"),
            pairs=("pairs", "median"),
            count=("ratio", "size"),
        )
        .reset_index()
    )
    points["winner"] = np.select(
        [points.low > MARGIN, points.high < 1 / MARGIN],
        ["Все пары", "MS-BFS"],
        default="неясно",
    )
    return out.reset_index(), points


def transitions(points):
    """Report only stable wins with a preceding confirmed opposite result."""
    rows = []
    for key, frame in points.groupby(POINT[:-1]):
        frame = frame.sort_values("size")
        wins = frame[frame.winner == "Все пары"]
        before = frame[frame.winner == "MS-BFS"]
        if wins.empty:
            label = "нет подтверждения"
        elif before.empty:
            label = "нет нижней границы"
        elif before["size"].max() >= wins["size"].min():
            label = "немонотонно"
        else:
            label = f"{before['size'].max()}–{wins['size'].min()}"
        rows.append((*key, label))
    return pd.DataFrame(rows, columns=[*POINT[:-1], "interval"])
