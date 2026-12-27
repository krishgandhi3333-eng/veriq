# VERIQ: Deepfake Detection & Forensic Reliability Intelligence
*Don't Just Detect the Fake. Verify the Evidence.*

Prototype that scores faces in a video with a pretrained detector, checks how scores and features
change over time, stress-tests the result and produces CSV and PDF evidence. It is not a certified
forensic tool.

## Run it
Python 3.12 recommended.

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux, macOS, Replit shell
    pip install -r requirements.txt
    python download_weights.py      # about 88 MB, once
    streamlit run app.py

## Test it
    python -m unittest discover tests -v
Model tests are skipped until the weights are downloaded. Tests check that the code runs and that
the rules behave as written. They do not measure detection accuracy.

## Deploy on Streamlit Community Cloud (free)
1. Create a public GitHub repository and upload these files, including the `.streamlit` folder.
   Do not upload `weights/`; the app downloads them on first use.
2. Sign in at share.streamlit.io with GitHub and choose to create an app.
3. Pick the repository, set the main file to `app.py`, choose Python 3.12 under advanced settings, deploy.
4. Analyse one short video yourself before sharing the URL. This downloads the weights.
The app sleeps after 12 hours without traffic, so open it shortly before judging.

## Deploy on Replit
1. Create a Python app and upload the unzipped files (keep `.replit` and `.streamlit`).
2. In the Shell: `pip install -r requirements.txt && python download_weights.py`
3. Press Run and check the preview, then use Publish.
The free Starter plan allows one published app, which goes down after 30 days, and publishing draws
on the plan's credits. These steps and the `.replit` file have not been tested on Replit.

## Layout
    app.py                 Streamlit pages
    veriq/video.py, faces.py, xception.py, spatial.py   frames, faces, model
    veriq/pipeline.py      video to scores
    veriq/temporal.py      rule-based temporal analysis
    veriq/fusion.py        rule-based fusion and assessment
    veriq/stress.py        five distortion tests
    veriq/report.py        CSV and PDF
    veriq/config.py        thresholds and limitations
    extract_faces.py, score_faces.py                    command-line tools

## How the assessment works
- SUSPICIOUS: smoothed and raw mean score at or above 0.5 for 3 or more consecutive sampled frames.
- INCONCLUSIVE: too few or small faces, blurry crops, unstable stress tests, scattered elevated
  frames, or a failure.
- NO STRONG MANIPULATION SIGNAL: none of the above.
The thresholds are hand-chosen and unvalidated.

## Not done
Celeb-DF v2 cross-dataset evaluation, trained temporal and fusion models, score calibration.
No accuracy metrics are claimed.

## Licence and attribution
Detector weights and the adapted `veriq/xception.py` come from
[DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) (CUHK-Shenzhen), CC BY-NC 4.0:
non-commercial use only. Face detection uses
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), MIT licence. The weights were trained on FaceForensics++ by the DeepfakeBench authors.
