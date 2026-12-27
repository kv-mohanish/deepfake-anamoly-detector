"""Evaluate anomaly scores using labelled test and separate calibration splits."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter
from detector import DEFAULT, MAX_BYTES, sha256_file

def read_cases(manifest):
    base = manifest.resolve().parent
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if not {"path", "label", "split"} <= set(rows.fieldnames or []):
            raise ValueError("CSV must contain path,label,split.")
        cases, seen = [], set()
        for line, row in enumerate(rows, start=2):
            path = (base / row["path"]).resolve()
            if not path.is_relative_to(base) or not path.is_file():
                raise ValueError(f"Line {line}: missing file or path outside manifest directory.")
            if row["label"] not in {"0", "1"} or row["split"] not in {"calibration", "test"}:
                raise ValueError(f"Line {line}: invalid label or split.")
            if not 0 < path.stat().st_size <= MAX_BYTES:
                raise ValueError(f"Line {line}: invalid file size.")
            digest = sha256_file(path)
            if digest in seen:
                raise ValueError(f"Line {line}: duplicate image content.")
            seen.add(digest)
            cases.append((row["path"], path, int(row["label"]), row["split"]))
    if not any(case[3] == "test" for case in cases):
        raise ValueError("At least one test row is required.")
    return cases

def percentile(values, p):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

def select_threshold(calibration, target_fpr):
    """Pick a negative-score boundary respecting empirical calibration FPR."""
    negatives = sorted(r["score"] for r in calibration if r["label"] == 0)
    if not negatives or not 0 <= target_fpr < 1:
        raise ValueError("Calibration requires negative samples and FPR in [0,1).")
    return negatives[math.floor(len(negatives) * target_fpr)]

def summarize(records, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = [r["label"] for r in records]
    scores = [-r["score"] for r in records]
    outcomes = [int(r["score"] < threshold) for r in records]
    tp = sum(a == 1 and b == 1 for a, b in zip(labels, outcomes))
    tn = sum(a == 0 and b == 0 for a, b in zip(labels, outcomes))
    fp = sum(a == 0 and b == 1 for a, b in zip(labels, outcomes))
    fn = sum(a == 1 and b == 0 for a, b in zip(labels, outcomes))
    def ratio(a, b):
        return a / b if b else None
    precision, recall, specificity = ratio(tp,tp+fp), ratio(tp,tp+fn), ratio(tn,tn+fp)
    times = [r["latency_ms"] for r in records]
    both_classes = len(set(labels)) == 2
    return {
        "samples":len(records), "positive":sum(labels), "negative":len(labels)-sum(labels),
        "threshold":threshold,"confusion_matrix":{"tp":tp,"tn":tn,"fp":fp,"fn":fn},
        "precision":precision,"recall":recall,"specificity":specificity,
        "false_positive_rate":ratio(fp,fp+tn),"f1":ratio(2*tp,2*tp+fp+fn),
        "balanced_accuracy":(recall+specificity)/2 if both_classes else None,
        "roc_auc":float(roc_auc_score(labels,scores)) if both_classes else None,
        "average_precision":float(average_precision_score(labels,scores)) if both_classes else None,
        "latency_ms":{"p50":percentile(times,.5),"p95":percentile(times,.95)}
    }

def run_evaluation(cases, scorer, threshold, target_fpr=None):
    records = []
    for name,path,label,split in cases:
        data=path.read_bytes()
        start=perf_counter()
        score=float(scorer(data))
        elapsed=(perf_counter()-start)*1000
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite score for {name}.")
        records.append({"path":name,"label":label,"split":split,"score":score,"latency_ms":elapsed})
    calibration=[r for r in records if r["split"]=="calibration"]
    test=[r for r in records if r["split"]=="test"]
    if target_fpr is not None:
        threshold=select_threshold(calibration,target_fpr)
    return {
        "threshold_source":"calibration_negatives" if target_fpr is not None else "specified",
        "target_fpr":target_fpr,"calibration":summarize(calibration,threshold) if calibration else None,
        "test":summarize(test,threshold),"predictions":records,
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--dataset-kind",choices=["synthetic-qa","labelled-benchmark"],required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--threshold",type=float)
    group.add_argument("--calibrate-target-fpr",type=float)
    args=parser.parse_args()
    try:
        if args.threshold is not None and not math.isfinite(args.threshold):
            raise ValueError("Threshold must be finite.")
        if args.calibrate_target_fpr is not None and not 0 <= args.calibrate_target_fpr < 1:
            raise ValueError("Target FPR must be in [0,1).")
        cases=read_cases(args.manifest)
        DEFAULT.warmup()
        threshold=args.threshold if args.threshold is not None else DEFAULT.manifest["threshold"]
        report=run_evaluation(cases,DEFAULT.predict,threshold,args.calibrate_target_fpr)
        report["dataset_kind"]=args.dataset_kind
        report["model"]=DEFAULT.metadata()
        report["warning"]=("Synthetic QA only: these metrics do not measure deepfake detection accuracy."
            if args.dataset_kind=="synthetic-qa" else
            "Metrics depend on supplied labels and sampling. Audit provenance, identity leakage, demographic coverage and external validity.")
        encoded=json.dumps(report,indent=2,allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            temporary=args.output.with_suffix(args.output.suffix+".tmp")
            temporary.write_text(encoded+"\n",encoding="utf-8")
            temporary.replace(args.output)
        else:
            print(encoded)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2,f"Evaluation failed: {exc}\n")

if __name__=="__main__":
    main()
