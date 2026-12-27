"""All thresholds in one place. These are hand-chosen rules, NOT validated on a dataset."""
SCORE_THRESHOLD = 0.5       # smoothed model score at or above this is "elevated"
MIN_RUN = 3                 # consecutive sampled frames needed for a suspicious interval
MIN_FACE_FRAMES = 8         # fewer scored faces -> Inconclusive
MIN_FACE_COVERAGE = 0.5     # share of sampled frames that need a face
MIN_FACE_PIXELS = 80        # median face width in the original video
MIN_SHARPNESS = 15.0        # median Laplacian variance of the face crops
MIN_AGREEMENT = 0.7         # stress-test agreement below this -> Inconclusive
SCATTERED_SHARE = 0.2       # many elevated frames without a sustained run -> Inconclusive
MAX_UPLOAD_MB = 100

MODEL_INFO = {
    "Model": "Xception frame classifier (DeepfakeBench release v1.0.1)",
    "Training data": "FaceForensics++ (c23), trained by the DeepfakeBench authors, not by VERIQ",
    "Licence": "CC BY-NC 4.0, non-commercial use only",
    "Source": "https://github.com/SCLBD/DeepfakeBench",
    "Face detector": "OpenCV YuNet, MIT licence (no landmark alignment)",
}

LIMITATIONS = [
    "Model scores are not calibrated probabilities. A score of 0.8 does not mean an 80% chance of manipulation.",
    "No accuracy, precision, recall, F1 or ROC-AUC has been measured for VERIQ. No Celeb-DF v2 evaluation has been run.",
    "Temporal analysis and fusion are hand-written rules, not trained or validated models.",
    "Face crops are not landmark-aligned as in DeepfakeBench preprocessing, which may change scores.",
    "Only the largest face in each frame is analysed. Audio is not analysed.",
    "Timestamps assume a constant frame rate.",
    "Compression, blur, motion, lighting and scene cuts can change scores.",
    "A 'no strong signal' result does not show that a video is authentic.",
    "This is a hackathon prototype, not a certified forensic tool.",
]
