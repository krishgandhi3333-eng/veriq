"""VERIQ - run with:  streamlit run app.py"""
import logging
import shutil
import tempfile
import threading
import time
from html import escape
from pathlib import Path

import streamlit as st
import torch

from veriq import charts, config, explain, fusion, media, pipeline, report, stress, temporal
from veriq.spatial import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("veriq")

st.set_page_config(page_title="VERIQ", page_icon=":material/policy:", layout="wide")

st.markdown("""<style>
.stApp {background: radial-gradient(1200px 500px at 70% -10%, #10213f 0%, #070b14 60%);}
[data-testid="stSidebar"] {background:#0a101d; border-right:1px solid #1b2740;}
[data-testid="stMetric"] {background:#0d1526; border:1px solid #1b2740; border-radius:14px; padding:14px 16px;}
.brand {font-size:1.6rem; font-weight:800; letter-spacing:.2em; color:#fff;}
.tag {color:#7ea6ff; font-size:.82rem; margin-bottom:1.2rem;}
.verdict {border-radius:16px; padding:22px 26px; border:1px solid; margin-bottom:14px; background:#0d1526;}
.verdict h2 {margin:0; padding:0; font-size:1.5rem; letter-spacing:.04em;}
.eyebrow {color:#8b9ab8; font-size:.72rem; letter-spacing:.18em; text-transform:uppercase;}
</style>""", unsafe_allow_html=True)

VERDICT_COLOURS = {fusion.SUSPICIOUS: "#f59e0b", fusion.NO_SIGNAL: "#3b82f6", fusion.INCONCLUSIVE: "#94a3b8"}


@st.cache_resource(show_spinner=False)
def get_model():
    """Loaded once and shared by all visitors."""
    path = media.ensure_weights()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    model, device = load_model(path)
    return model, device, threading.Lock()


def result():
    return st.session_state.get("result")


def heading(title, note):
    st.markdown(f"<div class='eyebrow'>VERIQ</div>", unsafe_allow_html=True)
    st.title(title)
    st.caption(note)


def need_result():
    if result() is None:
        st.info("No video has been analysed yet.")
        st.page_link(PAGES["analyse"], label="Go to Analyse Video", icon=":material/upload:")
        return True
    return False


def verdict_panel(r):
    colour = VERDICT_COLOURS[r["verdict"]]
    st.markdown(f"<div class='verdict' style='border-color:{colour}'><div class='eyebrow'>Assessment for "
                f"{escape(r['meta']['filename'])}</div><h2 style='color:{colour}'>{r['verdict']}</h2></div>",
                unsafe_allow_html=True)
    meaning, action = explain.summary(r["verdict"], r["intervals"])
    with st.container(border=True):
        st.markdown(f"**What this means:** {meaning}")
        st.markdown(f"**What to do next:** {action}")
    warnings = explain.quality_warnings(r["meta"], r["table"])
    if warnings:
        st.warning("**Video quality: treat the scores with extra caution.**\n\n"
                   + "\n".join(f"- {w}" for w in warnings))
    st.markdown("**Why this result**")
    for reason in r["reasons"]:
        st.markdown(f"- {reason}")


def open_frame(row):
    st.session_state.selected = int(row)
    st.switch_page(PAGES["frames"])


def interval_buttons(r, key):
    if r["intervals"].empty:
        st.caption("No suspicious interval met the rule.")
    for n, it in enumerate(r["intervals"].itertuples()):
        label = f"{it.start_sec:.2f}s to {it.end_sec:.2f}s, peak {it.peak_score:.2f}"
        if st.button(label, key=f"{key}{n}", icon=":material/search:"):
            open_frame(it.peak_row)


def run_analysis(upload, max_frames, do_stress):
    old = st.session_state.pop("result", None)
    if old:
        shutil.rmtree(old["work_dir"], ignore_errors=True)
    st.session_state.pop("selected", None)

    work = Path(tempfile.mkdtemp(prefix="veriq_"))
    bar = st.progress(0.0, "Starting")
    keep = False
    try:
        source = work / ("upload" + Path(upload.name).suffix.lower())
        source.write_bytes(upload.getbuffer())
        meta = {"filename": upload.name, **media.video_info(source)}
        bar.progress(0.02, "Loading the model (the first run downloads 88 MB)")
        model, device, lock = get_model()
        start = time.time()
        bar.progress(0.03, "Waiting for the detector")
        with lock:
            table, features = pipeline.analyse(source, work, model, device, max_frames,
                                               lambda f, t: bar.progress(f * (0.6 if do_stress else 0.95), t))
            table, gap = temporal.analyse_temporal(table, features)
            intervals = temporal.suspicious_intervals(table)
            detail = summary = None
            if do_stress:
                detail, summary = stress.run_stress(
                    source, table, model, device, max_frames,
                    progress=lambda f, t: bar.progress(0.6 + 0.35 * f, t))
        verdict, reasons, evidence = fusion.assess(table, intervals, summary)
        bar.progress(0.97, "Preparing the video preview")
        preview = media.make_preview(source, work / "preview.mp4")
        st.session_state.result = {
            "work_dir": str(work), "source": str(source), "preview": str(preview) if preview else None,
            "meta": meta, "table": table, "intervals": intervals, "max_frames": max_frames,
            "stress_detail": detail, "stress_summary": summary, "stress_settings": dict(stress.DEFAULTS),
            "verdict": verdict, "reasons": reasons, "evidence": evidence,
            "processing": {
                "Device": device,
                "Sampled frames": str(len(table)),
                "Frames with a face": str(int(table.face_found.sum())),
                "Seconds between samples": f"{gap:.3f}",
                "Processing time (s)": f"{time.time() - start:.1f}",
            },
        }
        keep = True
    except (ValueError, RuntimeError) as error:
        log.exception("Analysis failed")
        st.error(f"INCONCLUSIVE: {error}")
    except Exception:
        log.exception("Unexpected failure")
        st.error("INCONCLUSIVE: the analysis failed unexpectedly. No scores were produced. See the server log.")
    finally:
        bar.empty()
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def page_overview():
    heading("Forensic overview", "Don't Just Detect the Fake. Verify the Evidence.")
    r = result()
    if r is None:
        cols = st.columns(3)
        for col, (title, text) in zip(cols, [
                ("Frame evidence", "A pretrained Xception detector scores each detected face."),
                ("Temporal check", "Scores and visual features are compared over time."),
                ("Stress test", "The same detector is re-run under five distortions.")]):
            with col.container(border=True):
                st.subheader(title)
                st.write(text)
        st.page_link(PAGES["analyse"], label="Analyse a video", icon=":material/upload:")
        st.warning("Prototype for investigation support. It cannot prove that a video is real or fake.")
        return
    verdict_panel(r)
    faces = r["table"][r["table"].face_found]
    a, b, c, d = st.columns(4)
    a.metric("Sampled frames", len(r["table"]))
    b.metric("Frames with a face", len(faces))
    c.metric("Mean model score", "-" if faces.empty else f"{faces.score.mean():.3f}")
    d.metric("Suspicious intervals", len(r["intervals"]))
    if not faces.empty:
        st.plotly_chart(charts.timeline(r["table"], r["intervals"]))
    st.subheader("Suspicious timestamps")
    interval_buttons(r, "ov")
    st.subheader("Spatial-temporal fusion")
    st.caption("A transparent rule combines the evidence below. It is not a trained fusion model.")
    if r["evidence"]:
        st.table([{"Source": s, "Measure": m, "Value": v} for s, m, v in r["evidence"]])
    with st.expander("Model limitations and uncertainty"):
        for item in config.LIMITATIONS:
            st.markdown(f"- {item}")
    with st.expander("Processing information"):
        st.table([{"Item": k, "Value": v} for k, v in r["processing"].items()])


def page_analyse():
    heading("Analyse video", f"MP4, MOV or AVI, up to {config.MAX_UPLOAD_MB} MB. Short clips work best.")
    upload = st.file_uploader("Video file", type=["mp4", "mov", "avi"])
    max_frames = st.slider("Maximum frames to analyse", 24, 240, 48, 8,
                           help="More frames give finer detail and take longer.")
    do_stress = st.checkbox("Run reliability stress tests (recommended)", value=True)
    if st.button("Run forensic analysis", type="primary", disabled=upload is None):
        if upload.size > config.MAX_UPLOAD_MB * 1_000_000:
            st.error("The file is too large.")
        else:
            run_analysis(upload, max_frames, do_stress)
    r = result()
    if r is None:
        return
    st.divider()
    verdict_panel(r)
    left, right = st.columns([3, 2])
    with left:
        if r["preview"]:
            st.video(r["preview"])
        else:
            st.info("A browser preview could not be made (FFmpeg unavailable or conversion failed). "
                    "The analysis itself is unaffected.")
    with right:
        m = r["meta"]
        st.table([{"Property": k, "Value": str(v)} for k, v in [
            ("File", m["filename"]), ("Duration (s)", m["duration_sec"] or "unknown"),
            ("FPS", m["fps"]), ("Resolution", m["resolution"]), ("Size (MB)", m["size_mb"])]])


def page_frames():
    heading("Frame evidence", "Face detection results and the model score for every sampled frame.")
    if need_result():
        return
    r = result()
    table, work = r["table"], Path(r["work_dir"])
    st.subheader("Suspicious timestamps")
    interval_buttons(r, "fr")

    faces = table[table.face_found]
    default = st.session_state.get("selected")
    if default is None:
        default = int(faces.score.idxmax()) if not faces.empty else 0
    chosen = st.selectbox(
        "Inspect frame", list(table.index), index=default,
        format_func=lambda i: f"{table.time_sec[i]:.2f}s  " + (
            f"score {table.score[i]:.3f}" if table.face_found[i] else "no face"))
    st.session_state.selected = chosen
    row = table.loc[chosen]
    left, right = st.columns([3, 2])
    left.image(str(work / row.frame_file), caption="Video frame with detected face")
    if row.face_found:
        right.image(str(work / row.crop_file), caption="Model input crop", width=256)
        right.metric("Model score (not calibrated)", f"{row.score:.3f}")
    else:
        right.warning("No face detected, so this frame has no score.")

    st.subheader("Extracted frames")
    per_page = 12
    pages = (len(table) - 1) // per_page + 1
    number = st.number_input("Gallery page", 1, pages, 1) if pages > 1 else 1
    cols = st.columns(4)
    for n, item in enumerate(table.iloc[(number - 1) * per_page:number * per_page].itertuples()):
        text = f"score {item.score:.3f}" if item.face_found else "no face"
        cols[n % 4].image(str(work / item.frame_file), caption=f"{item.time_sec:.2f}s, {text}")

    st.subheader("All frame scores")
    st.dataframe(table[report.CSV_COLUMNS].rename(columns={"score": "model_score"}), hide_index=True)


def page_temporal():
    heading("Temporal analysis", "Experimental, rule-based. This is not a trained temporal model.")
    if need_result():
        return
    r = result()
    table = r["table"]
    if not table.face_found.any():
        st.warning("No faces were found, so there is nothing to compare over time.")
        return
    st.plotly_chart(charts.timeline(table, r["intervals"]))
    st.plotly_chart(charts.feature_changes(table))
    st.info("Sudden changes can come from head motion, lighting, scene cuts or compression. "
            "They are never treated as proof of manipulation on their own.")
    if float(r["processing"]["Seconds between samples"]) > 0.5:
        st.warning("Samples are far apart for this video, so temporal comparison is weak.")
    odd = table[table.unusual_change]
    st.subheader(f"Unusual visual changes: {len(odd)}")
    for i, row in odd.head(10).iterrows():
        if st.button(f"Inspect {row.time_sec:.2f}s", key=f"tc{i}"):
            open_frame(i)


def page_reliability():
    heading("Reliability testing", "The real detector is re-run on distorted copies of the frames.")
    if need_result():
        return
    r = result()
    if not r["table"].face_found.any():
        st.warning("No faces were found, so stress tests cannot run.")
        return
    s = dict(r["stress_settings"])
    with st.expander("Change distortion strength"):
        s["jpeg_quality"] = st.slider("JPEG quality", 10, 90, s["jpeg_quality"])
        s["blur_sigma"] = st.slider("Blur sigma", 0.5, 4.0, s["blur_sigma"], 0.5)
        s["crop_scale"] = st.slider("Crop margin (normal is 1.3)", 0.9, 1.25, s["crop_scale"], 0.05)
        s["resize_factor"] = st.slider("Downscale factor", 0.25, 0.9, s["resize_factor"], 0.05)
        s["brightness"] = st.slider("Brightness multiplier", 0.4, 1.6, s["brightness"], 0.1)
    if st.button("Run stress tests with these settings", type="primary"):
        bar = st.progress(0.0, "Starting")
        try:
            model, device, lock = get_model()
            with lock:
                detail, summary = stress.run_stress(
                    r["source"], r["table"], model, device, r["max_frames"], s,
                    progress=lambda f, t: bar.progress(f, t))
            r.update(stress_detail=detail, stress_summary=summary, stress_settings=s)
            r["verdict"], r["reasons"], r["evidence"] = fusion.assess(r["table"], r["intervals"], summary)
        except Exception:
            log.exception("Stress test failed")
            st.error("The stress test failed. Earlier results are unchanged. See the server log.")
        finally:
            bar.empty()
    summary, detail = r["stress_summary"], r["stress_detail"]
    if summary is None:
        st.info("Stress tests have not been run for this video.")
        return
    st.warning("Consistency shows whether the output stays stable. It does not show that the output is correct.")
    st.plotly_chart(charts.stress_means(summary))
    st.plotly_chart(charts.stress_agreement(summary))
    st.dataframe(summary, hide_index=True)
    name = st.selectbox("Per-frame comparison", summary.transformation.tolist())
    st.plotly_chart(charts.stress_lines(detail, name))
    st.download_button("Download stress results (CSV)", detail.to_csv(index=False).encode(),
                       "veriq_stress_tests.csv", "text/csv")


def page_report():
    heading("Forensic report", "Export the evidence for review.")
    if need_result():
        return
    r = result()
    verdict_panel(r)
    st.download_button("Download frame scores (CSV)", report.frames_csv(r["table"]),
                       "veriq_frames.csv", "text/csv")
    try:
        pdf = report.pdf_report(r)
    except Exception:
        log.exception("PDF generation failed")
        st.error("The PDF could not be generated. The CSV is still available. See the server log.")
        return
    st.download_button("Download forensic report (PDF)", pdf, "veriq_report.pdf", "application/pdf",
                       type="primary")
    st.caption("The report contains face images from your video. Share it carefully.")


def page_about():
    heading("About VERIQ", "Deepfake Detection & Forensic Reliability Intelligence")
    st.subheader("Pipeline")
    st.code("video > sampled frames > face crops > Xception score + features\n"
            "      > temporal rules > fusion rules > stress tests > assessment", language=None)
    st.subheader("Model and attribution")
    for key, value in config.MODEL_INFO.items():
        st.markdown(f"**{key}:** {value}")
    st.subheader("Decision rules")
    st.markdown(f"""
- **Suspicious:** smoothed score at or above {config.SCORE_THRESHOLD} for at least {config.MIN_RUN} consecutive sampled frames.
- **Inconclusive:** too few or too small faces, very blurry crops, unstable stress tests, scattered elevated frames, or a failure.
- **No strong manipulation signal:** none of the above.

These thresholds are hand-chosen and have not been validated.""")
    st.subheader("Not yet done")
    st.markdown("- Celeb-DF v2 cross-dataset evaluation\n- Trained temporal model\n- Trained fusion model\n- Score calibration")
    st.subheader("Limitations")
    for item in config.LIMITATIONS:
        st.markdown(f"- {item}")
    st.subheader("Privacy")
    st.write("Uploads are kept in temporary storage on the server running this app and replaced when you "
             "analyse another video. They are not permanently erased on a schedule, so avoid sensitive videos.")


PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
    "analyse": st.Page(page_analyse, title="Analyse Video", icon=":material/upload:", url_path="analyse"),
    "frames": st.Page(page_frames, title="Frame Evidence", icon=":material/frame_inspect:", url_path="frames"),
    "temporal": st.Page(page_temporal, title="Temporal Analysis", icon=":material/timeline:", url_path="temporal"),
    "reliability": st.Page(page_reliability, title="Reliability Testing", icon=":material/science:", url_path="reliability"),
    "report": st.Page(page_report, title="Forensic Report", icon=":material/description:", url_path="report"),
    "about": st.Page(page_about, title="About VERIQ", icon=":material/info:", url_path="about"),
}

with st.sidebar:
    st.markdown("<div class='brand'>VERIQ</div><div class='tag'>Don't Just Detect the Fake. "
                "Verify the Evidence.</div>", unsafe_allow_html=True)
current = st.navigation(list(PAGES.values()), position="hidden")
with st.sidebar:
    for item in PAGES.values():
        st.page_link(item)
current.run()
