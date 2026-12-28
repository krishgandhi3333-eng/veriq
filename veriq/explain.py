"""Plain-language summary and video quality warnings. Neither changes scores or verdicts."""
from veriq import config, fusion

MIN_SHORT_SIDE = 360      # pixels; rule of thumb, not validated
MIN_CLEAR_FACE = 128      # face width in pixels
MIN_DURATION = 3.0        # seconds


def summary(verdict, intervals):
    """Return (what it means, what to do next)."""
    if verdict == fusion.SUSPICIOUS:
        times = ", ".join(f"{r.start_sec:.1f}-{r.end_sec:.1f} s" for r in intervals.itertuples())
        return (f"The detector's scores stayed high for part of the video ({times}). This is a reason "
                "to look closer. It does not prove the video is fake; real videos can be flagged too.",
                "Watch those moments, then check where the video came from and look for the original.")
    if verdict == fusion.NO_SIGNAL:
        return ("The detector did not find a sustained sign of manipulation. This does not prove the "
                "video is real; some fakes can be missed.",
                "If the video matters, still confirm its source.")
    return ("VERIQ cannot give a reliable answer for this video. This does not mean it is fake, "
            "and it does not mean it is real.",
            "Try the original, higher-quality file with a clear, well-lit face, and confirm its source.")


def quality_warnings(meta, table):
    """Reasons to trust the scores less."""
    warnings = []
    width, height = (int(v) for v in meta["resolution"].split(" x "))
    if min(width, height) < MIN_SHORT_SIDE:
        warnings.append(f"Low resolution ({meta['resolution']}). Fine facial detail is missing.")
    faces = table[table.face_found]
    if len(faces) and faces.face_px.median() < MIN_CLEAR_FACE:
        warnings.append(f"Small face (about {faces.face_px.median():.0f} pixels wide).")
    if len(faces) and faces.sharpness.median() < 2 * config.MIN_SHARPNESS:
        warnings.append("The face looks blurry.")
    if meta.get("duration_sec") and meta["duration_sec"] < MIN_DURATION:
        warnings.append(f"Very short video ({meta['duration_sec']} s).")
    if len(table) and len(faces) / len(table) < 0.8:
        warnings.append(f"A face was found in only {len(faces) / len(table):.0%} of sampled frames.")
    if "whatsapp" in meta["filename"].lower():
        warnings.append("The file name suggests a WhatsApp copy. Messaging apps compress video; "
                        "use the original file if you have it.")
    return warnings
