"""Shared, bounded image-scoring pipeline for the API, UI and evaluation CLI."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
from threading import Lock, BoundedSemaphore
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = frozenset({"JPEG", "PNG", "WEBP"})

class InvalidImage(ValueError):
    pass

class ModelUnavailable(RuntimeError):
    pass

class ModelBusy(RuntimeError):
    pass

def decode_image(data):
    """Decode a bounded single-frame image as RGB; do not trust file names/MIME."""
    if not isinstance(data, bytes) or not data:
        raise InvalidImage("Provide a non-empty JPEG, PNG or WebP image.")
    if len(data) > MAX_BYTES:
        raise InvalidImage("Image exceeds the 10 MiB limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in FORMATS:
                    raise InvalidImage("Only JPEG, PNG and WebP are supported.")
                if im.width * im.height > MAX_PIXELS:
                    raise InvalidImage("Image exceeds the 25 megapixel limit.")
                if getattr(im, "n_frames", 1) != 1:
                    raise InvalidImage("Animated images are not supported.")
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                # Exif orientation is honored; resize policy is kept consistent
                # across every inference interface. RGB prevents alpha surprises.
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                return rgb.resize((224, 224), Image.Resampling.NEAREST)
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImage("Malformed, truncated or oversized image.") from exc

def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def read_manifest(root=ROOT):
    manifest = json.loads((Path(root) / "model_manifest.json").read_text(encoding="utf-8"))
    if set(manifest["artifacts"]) != {"scaler.joblib", "svm_model.joblib"}:
        raise ModelUnavailable("Unexpected model artifact set.")
    if (manifest["feature_dimensions"] != 512 or manifest["input_size"] != [224, 224]
            or not math.isfinite(float(manifest["threshold"]))):
        raise ModelUnavailable("Unsupported model metadata.")
    return manifest

class Detector:
    def __init__(self, root=ROOT, loader=None):
        self.root = Path(root)
        self.manifest = read_manifest(self.root)
        self._loader = loader or self._load
        self._models = None
        self._load_lock = Lock()
        self._slots = BoundedSemaphore(1)

    @property
    def ready(self):
        return self._models is not None

    def metadata(self):
        return {k: self.manifest[k] for k in (
            "model_id", "model_version", "feature_extractor", "feature_dimensions",
            "threshold", "score_direction", "limitations")}
    
    def _load(self):
        import joblib
        import sklearn
        from tensorflow.keras.applications import VGG16
        if sklearn.__version__ != self.manifest["scikit_learn_version"]:
            raise ModelUnavailable("Installed scikit-learn version does not match the model manifest.")
        for name, expected in self.manifest["artifacts"].items():
            if sha256_file(self.root / name) != expected:
                raise ModelUnavailable("Model artifact checksum mismatch.")
        scaler = joblib.load(self.root / "scaler.joblib")
        svm = joblib.load(self.root / "svm_model.joblib")
        if (scaler.n_features_in_ != self.manifest["feature_dimensions"] or
                svm.n_features_in_ != self.manifest["feature_dimensions"]):
            raise ModelUnavailable("Model feature dimensions do not match the manifest.")
        return VGG16(weights="imagenet", include_top=False, pooling="avg"), scaler, svm

    def warmup(self):
        if not self.ready:
            with self._load_lock:
                if not self.ready:
                    try:
                        self._models = self._loader()
                    except Exception as exc:
                        raise ModelUnavailable("Model initialization failed.") from exc
        return self._models

    def predict(self, data):
        if not self._slots.acquire(blocking=False):
            raise ModelBusy("Inference capacity is busy.")
        try:
            img = decode_image(data)
            import numpy as np
            from tensorflow.keras.applications.vgg16 import preprocess_input
            model, scaler, svm = self.warmup()
            features = model.predict(preprocess_input(np.asarray(img, dtype=np.float32)[None, ...]), verbose=0)
            score = float(svm.decision_function(scaler.transform(features))[0])
            if not math.isfinite(score):
                raise ModelUnavailable("Model returned invalid score.")
            return score
        except (InvalidImage, ModelBusy, ModelUnavailable):
            raise
        except Exception as exc:
            raise ModelUnavailable("Model inference failed.") from exc
        finally:
            self._slots.release()

DEFAULT = Detector(os.environ.get('MODEL_DIR', ROOT))

def predict(data):
    """Compatibility wrapper for Streamlit and local callers."""
    return DEFAULT.predict(data)
