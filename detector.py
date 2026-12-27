"""Shared anomaly-scoring pipeline, loaded only when needed."""
from pathlib import Path
from io import BytesIO
from functools import lru_cache
from threading import Lock
import math
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT=Path(__file__).resolve().parent
MAX_BYTES=10*1024*1024

class InvalidImage(ValueError):
    pass

def decode_image(data):
    if not data or len(data)>MAX_BYTES:
        raise InvalidImage("Provide an image up to 10 MiB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG","PNG","WEBP"} or image.width*image.height > 25_000_000:
                raise InvalidImage("Use a JPEG, PNG or WebP image under 25 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB").resize((224,224))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid or unreadable image.") from exc

@lru_cache(maxsize=1)
def load_models():
    import joblib
    from tensorflow.keras.applications import VGG16
    return (VGG16(weights="imagenet",include_top=False,pooling="avg"),
            joblib.load(ROOT/"scaler.joblib"),joblib.load(ROOT/"svm_model.joblib"))

_lock=Lock()
def predict(data):
    img=decode_image(data)
    import numpy as np
    from tensorflow.keras.applications.vgg16 import preprocess_input
    with _lock:
        model,scaler,svm=load_models()
        features=model.predict(preprocess_input(np.asarray(img,dtype=np.float32)[None,...]),verbose=0)
        score=float(svm.decision_function(scaler.transform(features))[0])
    if not math.isfinite(score):
        raise RuntimeError("Invalid model score")
    return score
