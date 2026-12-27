"""Frame-level deepfake scoring with the pretrained Xception model."""
import cv2
import numpy as np
import torch

from veriq.xception import Xception


def load_model(weights_path, device=None):
    """Load the pretrained detector. Uses the GPU if there is one, else CPU."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
    model = Xception()
    model.load_state_dict(state, strict=True)  # fails loudly if anything is missing
    return model.to(device).eval(), device


def to_tensor(face_bgr):
    """OpenCV BGR crop -> normalised RGB tensor, as used in DeepfakeBench."""
    face = cv2.resize(face_bgr, (256, 256))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)
    face = (face / 255.0 - 0.5) / 0.5
    return torch.from_numpy(face).permute(2, 0, 1)


@torch.inference_mode()
def predict(model, device, faces_bgr, batch_size=16):
    """Return the model's 'fake' probability (0 to 1) for each face crop."""
    scores = []
    for start in range(0, len(faces_bgr), batch_size):
        batch = torch.stack([to_tensor(f) for f in faces_bgr[start:start + batch_size]])
        probs = torch.softmax(model(batch.to(device)), dim=1)[:, 1]  # class 1 = fake
        scores += probs.cpu().tolist()
    return scores


@torch.inference_mode()
def predict_with_features(model, device, faces_bgr, batch_size=8):
    """Like predict(), but also returns the 2048-number feature vector per face."""
    scores, features = [], []
    for start in range(0, len(faces_bgr), batch_size):
        batch = torch.stack([to_tensor(f) for f in faces_bgr[start:start + batch_size]])
        feats = model.features(batch.to(device))
        scores += torch.softmax(model.last_linear(feats), dim=1)[:, 1].cpu().tolist()
        features += list(feats.cpu().numpy())
    return scores, features
