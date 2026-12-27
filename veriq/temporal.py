"""Experimental, rule-based temporal analysis (not a trained model)."""
import numpy as np
import pandas as pd

from veriq import config


def analyse_temporal(frames, features):
    """Add smoothed scores and change measures. Returns (table, sample gap in seconds)."""
    table = frames.copy()
    table["smoothed"] = np.nan
    table["score_change"] = np.nan
    table["feature_change"] = np.nan
    table["unusual_change"] = False
    table["segment"] = -1
    gap = float(np.median(np.diff(table["time_sec"]))) if len(table) > 1 else 0.0

    # A segment is a run of neighbouring sampled frames that all contain a face.
    segment, previous = -1, None
    for i in table.index:
        if not table.at[i, "face_found"]:
            previous = None
            continue
        if previous is None:
            segment += 1
        else:
            a, b = features[previous], features[i]
            norm = float(np.linalg.norm(a) * np.linalg.norm(b))
            table.at[i, "feature_change"] = 1 - float(np.dot(a, b)) / norm if norm else 0.0
        table.at[i, "segment"] = segment
        previous = i

    for _, group in table[table.face_found].groupby("segment"):
        smooth = group["score"].rolling(5, center=True, min_periods=1).median()
        table.loc[group.index, "smoothed"] = smooth
        table.loc[group.index, "score_change"] = smooth.diff().abs()

    change = table["feature_change"].dropna()
    if len(change) >= 6:
        median = change.median()
        spread = 1.4826 * (change - median).abs().median()
        limit = max(median + 3.5 * spread, 0.05)
        table["unusual_change"] = table["feature_change"] > limit
    return table, gap


def suspicious_intervals(table):
    """Runs of at least MIN_RUN consecutive face frames with elevated smoothed score."""
    intervals, run = [], []

    def close():
        # The raw scores must agree with the smoothed ones, not only the median filter.
        if len(run) >= config.MIN_RUN and table.loc[run].score.mean() >= config.SCORE_THRESHOLD:
            part = table.loc[run]
            peak = part["score"].idxmax()
            intervals.append({
                "start_sec": float(part.time_sec.iloc[0]),
                "end_sec": float(part.time_sec.iloc[-1]),
                "frames": len(part),
                "mean_score": float(part.score.mean()),
                "peak_score": float(part.score.max()),
                "peak_row": int(peak),
                "unusual_changes": int(part.unusual_change.sum()),
            })
        run.clear()

    last_segment = None
    for i, row in table.iterrows():
        high = row.face_found and row.smoothed >= config.SCORE_THRESHOLD
        if not high or row.segment != last_segment:
            close()
        if high:
            run.append(i)
        last_segment = row.segment
    close()
    return pd.DataFrame(intervals)
