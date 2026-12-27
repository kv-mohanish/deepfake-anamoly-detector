"""Train a candidate using only an explicitly supplied authorized reference directory."""
import argparse
import json
from pathlib import Path
import re
from detector import decode_image, sha256_file, MAX_BYTES

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--version",required=True)
    parser.add_argument("--max-images",type=int,default=2000)
    parser.add_argument("--nu",type=float,default=0.3)
    args=parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,80}",args.version):
        parser.error("Use a simple model version identifier.")
    if not 0 < args.nu <= 1 or args.max_images < 10:
        parser.error("Require 0 < nu <= 1 and at least ten images.")
    if args.output.exists():
        parser.error("Output directory must not already exist.")
    if not args.reference_dir.is_dir():
        parser.error("Reference directory does not exist.")
    import numpy as np
    import sklearn
    import joblib
    from tensorflow.keras.applications import VGG16
    from tensorflow.keras.applications.vgg16 import preprocess_input
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM
    images=sorted(p for p in args.reference_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png",".jpg",".jpeg",".webp"})[:args.max_images]
    if len(images)<10:
        parser.error("At least ten reference images are required.")
    extractor=VGG16(weights="imagenet",include_top=False,pooling="avg")
    features=[]
    seen=set()
    for path in images:
        if path.stat().st_size>MAX_BYTES:
            parser.error(f"Oversized training image: {path.name}")
        digest=sha256_file(path)
        if digest in seen:
            parser.error(f"Duplicate image: {path.name}")
        seen.add(digest)
        data=np.asarray(decode_image(path.read_bytes()),dtype=np.float32)[None,...]
        features.append(extractor.predict(preprocess_input(data),verbose=0)[0])
    scaler=StandardScaler()
    matrix=scaler.fit_transform(np.asarray(features))
    svm=OneClassSVM(kernel="rbf",gamma="auto",nu=args.nu).fit(matrix)
    args.output.mkdir(parents=True,exist_ok=False)
    joblib.dump(scaler,args.output/"scaler.joblib")
    joblib.dump(svm,args.output/"svm_model.joblib")
    manifest={
        "model_id":"vgg16-ocsvm","model_version":args.version,
        "feature_extractor":"VGG16 ImageNet global average pooling",
        "feature_dimensions":512,"input_size":[224,224],
        "detector":"OneClassSVM (RBF)","scikit_learn_version":sklearn.__version__,
        "threshold":0.0,"score_direction":"lower_is_more_anomalous",
        "artifacts":{name:sha256_file(args.output/name) for name in ("scaler.joblib","svm_model.joblib")},
        "training_provenance":f"User-supplied directory; {len(features)} images, nu={args.nu}. Dataset provenance and split documentation required separately.",
        "limitations":"Unvalidated anomaly model; no calibrated deepfake probability."
    }
    (args.output/"model_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"Saved candidate model to {args.output}; benchmark and review before replacing trusted deployment artifacts.")

if __name__=="__main__":
    main()
