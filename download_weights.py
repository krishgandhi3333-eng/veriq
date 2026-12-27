"""Download the official DeepfakeBench Xception weights (about 88 MB) once."""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth"
SHA256 = "dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47"
PATH = Path(__file__).parent / "weights" / "xception_best.pth"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if PATH.exists() and sha256(PATH) == SHA256:
        print(f"Already downloaded: {PATH}")
        return
    PATH.parent.mkdir(exist_ok=True)
    print("Downloading...")
    urllib.request.urlretrieve(URL, PATH)
    if sha256(PATH) != SHA256:
        PATH.unlink()
        raise SystemExit("Download is corrupted or the file has changed. Please try again.")
    print(f"Saved and verified: {PATH}")


if __name__ == "__main__":
    main()
