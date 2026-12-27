"""Transparent rule-based fusion of spatial, temporal and reliability evidence."""
from veriq import config

SUSPICIOUS = "SUSPICIOUS"
NO_SIGNAL = "NO STRONG MANIPULATION SIGNAL"
INCONCLUSIVE = "INCONCLUSIVE"


def assess(table, intervals, stress_summary=None):
    """Return (verdict, list of reasons, evidence rows)."""
    faces = table[table.face_found]
    n, total = len(faces), len(table)
    coverage = n / total if total else 0.0

    quality = []
    if n < config.MIN_FACE_FRAMES:
        quality.append(f"Only {n} frames with a face (at least {config.MIN_FACE_FRAMES} needed).")
    if coverage < config.MIN_FACE_COVERAGE:
        quality.append(f"A face was found in only {coverage:.0%} of sampled frames.")
    if n and faces.face_px.median() < config.MIN_FACE_PIXELS:
        quality.append(f"Faces are very small (median {faces.face_px.median():.0f} px wide).")
    if n and faces.sharpness.median() < config.MIN_SHARPNESS:
        quality.append("Face crops are very blurry.")

    evidence = []
    if n:
        high = float((faces.smoothed >= config.SCORE_THRESHOLD).mean())
        inside = int(intervals.unusual_changes.sum()) if len(intervals) else 0
        evidence = [
            ("Spatial", "Mean frame score", f"{faces.score.mean():.3f}"),
            ("Spatial", "Frames with elevated smoothed score", f"{high:.0%}"),
            ("Temporal", "Sustained suspicious intervals", str(len(intervals))),
            ("Temporal", "Unusual visual changes (all)", str(int(table.unusual_change.sum()))),
            ("Temporal", "Unusual visual changes inside intervals", str(inside)),
        ]
    else:
        high = 0.0

    unstable = []
    if stress_summary is not None and len(stress_summary):
        worst = stress_summary.loc[stress_summary.agreement.idxmin()]
        evidence.append(("Reliability", "Lowest stress-test agreement",
                         f"{worst.agreement:.0%} ({worst.transformation})"))
        if worst.agreement < config.MIN_AGREEMENT:
            unstable.append(f"The result changes under {worst.transformation.lower()}: "
                            f"only {worst.agreement:.0%} of tested frames kept the same side of the threshold.")

    if quality:
        return INCONCLUSIVE, quality, evidence
    if unstable:
        return INCONCLUSIVE, unstable, evidence

    note = ([] if stress_summary is not None else
            ["Reliability stress tests have not been run for this video."])
    if len(intervals):
        reasons = [f"The frame detector stayed elevated in {len(intervals)} interval(s) of at least "
                   f"{config.MIN_RUN} sampled frames."]
        if intervals.unusual_changes.sum():
            reasons.append("Unusual visual changes also occur inside those intervals. This supports "
                           "a closer look but is not proof by itself.")
        return SUSPICIOUS, reasons + note, evidence
    if high >= config.SCATTERED_SHARE:
        return INCONCLUSIVE, [f"{high:.0%} of frames are elevated but not in a sustained run."] + note, evidence
    reasons = ["The frame detector did not stay elevated for long enough to form a suspicious interval."]
    if table.unusual_change.any():
        reasons.append("Some sudden visual changes exist, but on their own they are not treated as manipulation.")
    return NO_SIGNAL, reasons + note, evidence
