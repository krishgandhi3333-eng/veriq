"""CSV and PDF exports."""
import io
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from veriq import config, explain

CSV_COLUMNS = ["frame_index", "time_sec", "face_found", "score", "smoothed",
               "feature_change", "unusual_change"]


def frames_csv(table):
    return table[CSV_COLUMNS].rename(columns={"score": "model_score"}).to_csv(index=False).encode()


def evidence_rows(result, limit=6):
    """Peak frame of each interval first, then the highest scoring other frames."""
    table, intervals = result["table"], result["intervals"]
    picks = [] if intervals.empty else intervals.sort_values("peak_score", ascending=False).peak_row.tolist()
    for i in table[table.face_found].sort_values("score", ascending=False).index:
        if i not in picks:
            picks.append(i)
    return sorted(picks[:limit])


def fmt(value):
    return "-" if value != value else f"{value:.3f}"  # NaN != NaN


def pdf_report(result):
    styles = getSampleStyleSheet()
    body, head, small = styles["BodyText"], styles["Heading2"], styles["Code"]

    def p(text, style=body):
        return Paragraph(escape(str(text)), style)

    def grid(rows, widths, header=True):
        data = [[p(c) for c in row] for row in rows]
        t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe7ff")))
        t.setStyle(TableStyle(style))
        return t

    table, intervals, stress = result["table"], result["intervals"], result["stress_summary"]
    meta = result["meta"]
    story = [p("VERIQ Forensic Report", styles["Title"]),
             p("Don't Just Detect the Fake. Verify the Evidence."),
             p(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Prototype output, not a certified forensic finding."),
             p("Assessment", head), p(result["verdict"], styles["Heading3"])]
    story += [p("- " + r) for r in result["reasons"]]
    meaning, action = explain.summary(result["verdict"], intervals)
    story += [p("What this means: " + meaning), p("What to do next: " + action)]
    warnings = explain.quality_warnings(meta, table)
    if warnings:
        story += [p("Video quality warnings", head)] + [p("- " + w) for w in warnings]

    story += [p("Video metadata", head),
              grid([[k, v if v is not None else "unknown"] for k, v in meta.items()], [50, 120], False),
              p("Model information", head),
              grid(list(config.MODEL_INFO.items()), [40, 130], False),
              p("Processing", head),
              grid(list(result["processing"].items()), [60, 110], False)]

    story.append(p("Combined evidence (rule-based fusion)", head))
    story.append(grid([["Source", "Measure", "Value"]] + [list(e) for e in result["evidence"]], [30, 90, 50])
                 if result["evidence"] else p("No face evidence was available."))

    story.append(p("Suspicious intervals", head))
    if intervals.empty:
        story.append(p("None met the interval rule."))
    else:
        rows = [["Start (s)", "End (s)", "Frames", "Mean score", "Peak score"]]
        rows += [[f"{r.start_sec:.2f}", f"{r.end_sec:.2f}", r.frames, fmt(r.mean_score), fmt(r.peak_score)]
                 for r in intervals.itertuples()]
        story.append(grid(rows, [34] * 5))

    story.append(p("Temporal analysis (experimental, rule-based)", head))
    story.append(p(f"Unusual visual changes between neighbouring frames: {int(table.unusual_change.sum())}. "
                   "A sudden change alone is not evidence of manipulation."))

    story.append(p("Reliability stress tests", head))
    if stress is None:
        story.append(p("Not run."))
    else:
        rows = [["Transformation", "Original mean", "Transformed mean", "Mean abs. diff.", "Agreement"]]
        rows += [[r.transformation, fmt(r.original_mean), fmt(r.transformed_mean),
                  fmt(r.mean_abs_difference), f"{r.agreement:.0%}"] for r in stress.itertuples()]
        story.append(grid(rows, [46, 31, 31, 31, 31]))
        story.append(p("Settings: " + ", ".join(f"{k}={v}" for k, v in result["stress_settings"].items())))
        story.append(p("Agreement means prediction consistency. It is not detection accuracy."))

    picks = evidence_rows(result)
    if picks:
        cells = []
        for i in picks:
            row = table.loc[i]
            path = Path(result["work_dir"]) / row.crop_file
            cells.append([Image(str(path), 50 * mm, 50 * mm),
                          p(f"t = {row.time_sec:.2f} s, score {fmt(row.score)}")])
        cells += [""] * (-len(cells) % 3)
        story.append(KeepTogether([p("Evidence images (model input crops)", head),
                                   Table([cells[i:i + 3] for i in range(0, len(cells), 3)], colWidths=[57 * mm] * 3)]))

    story.append(p("Limitations and disclaimer", head))
    story += [p("- " + item) for item in config.LIMITATIONS]

    story += [p("All frame scores", head)]
    rows = [["Time (s)", "Face", "Model score", "Smoothed", "Unusual change"]]
    rows += [[f"{r.time_sec:.3f}", "yes" if r.face_found else "no", fmt(r.score), fmt(r.smoothed),
              "yes" if r.unusual_change else ""] for r in table.itertuples()]
    story.append(grid(rows, [34] * 5))

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      title="VERIQ Forensic Report").build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()


def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.drawString(20 * mm, 10 * mm, "VERIQ prototype. Detector: DeepfakeBench Xception, CC BY-NC 4.0.")
    canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")
