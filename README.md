# Verity · Visual Anomaly Lab

[![Quality checks](https://github.com/kv-mohanish/deepfake-anamoly-detector/actions/workflows/quality.yml/badge.svg?branch=broddy%2Fquality-20261227)](https://github.com/kv-mohanish/deepfake-anamoly-detector/actions/workflows/quality.yml)

A maintainable computer-vision ML engineering project for statistical image anomaly scoring. VGG16 extracts 512-dimensional image embeddings, StandardScaler normalizes them, and an existing One-Class SVM estimates proximity to its training distribution. The original model artifacts are preserved.

**Research prototype, not a validated deepfake classifier.** A positive decision score does not prove authenticity, and a negative score does not prove manipulation. This model has no independently verified deepfake accuracy or calibrated probability. Do not make consequential decisions about people from its output.

## Quick start

Python 3.11, with internet access on the first run to fetch standard ImageNet VGG16 weights.

```sh
python -m venv .venv
# Activate: source .venv/bin/activate (Windows: .venv\Scripts\activate)
python -m pip install -r requirements.txt
python backend_server.py
# Open http://127.0.0.1:5000
```

The responsive web lab supports image input and JSON export; alternatively use `streamlit run streamlit_app_styled.py` for uploads or camera. Both run the same scorer; neither generates random demo scores. No external inference service or database is required.

## Architecture

```mermaid
flowchart LR
    A[Web / Streamlit] --> B[Upload validation]
    B --> C[RGB 224 x 224]
    C --> D[VGG16 global pooling]
    D --> E[512D StandardScaler]
    E --> F[One-Class SVM]
    F --> G[Versioned score and verdict]
    H[Artifact checksums + model manifest] --> D
    H --> E
    H --> F
    I[Labelled manifest] --> B
    G --> J[Offline evaluation]
```

- **Serving:** Flask app factory, versioned JSON API, same-origin browser assets, no uploaded image retention by this application. Gunicorn WSGI production-style server.
- **Model:** checksummed frozen artifacts, explicit sklearn 1.7.2 pin (the original serialization version), lazy singleton, bounded concurrent inference. Model version, threshold and limitations are included in results. Trusted artifact directories only.
- **Safety:** byte and pixel limits, image decode and content validation, malformed/animated image rejection, structured errors and request IDs, no user filename/content logging, security headers.
- **Evaluation:** reproducible synthetic fixtures + external labelled manifests, held-out test and optional calibration-negative split; confusion matrix, precision/recall/F1, specificity/FPR, balanced accuracy, ROC-AUC, average precision and p50/p95 inference latency. Synthetic data is QA only, never reported as deepfake accuracy.
- **Delivery:** automated offline unit/API/Streamlit/browser smoke checks, real model inference and evaluation, Docker-based packaging.

## API

See [OpenAPI specification](openapi.yaml) for contracts. All endpoints are same origin.

| Method | Endpoint | Meaning |
|---|---|---|
| GET | /health/live | HTTP process is alive; does not load model |
| GET | /health/ready | Initialize/check model and artifacts; 503 on failure |
| GET | /v1/model | Model ID, version, score direction and limitations |
| POST | /v1/predict | Multipart form with exactly one image |
| POST | /predict | Compatibility route, same response |

```sh
curl -F "image=@sample.png" http://127.0.0.1:5000/v1/predict
```

Illustrative response (not an observed score):

```json
{"score":-0.123,"is_anomaly":true,"verdict":"anomaly","threshold":0.0,
 "model_version":"legacy-1.0","request_id":"example",
 "disclaimer":"Research anomaly detection only; no independently validated deepfake accuracy or calibrated probability."}
```

A score below threshold is anomalous. Images must be single-frame JPEG/PNG/WebP, <=10 MiB and <=25 megapixels. Errors contain an error string, code, request ID, and HTTP status: 400 invalid multipart; 413 limits; 415 wrong media type; 422 invalid image; 503 model unavailable or busy (retry indicator for busy).

## Model evaluation and calibration

```sh
python generate_fixtures.py --output fixtures
python evaluate.py fixtures/manifest.csv --dataset-kind synthetic-qa --output reports/synthetic.json
python evaluate.py fixtures/manifest.csv --dataset-kind synthetic-qa --calibrate-target-fpr 0.05 --output reports/calibration.json
```

Synthetic geometric shapes and perturbed shapes form reproducible fixtures; they are not human faces and have no authenticity meaning. Reports label this limitation. For a real, properly licensed benchmark, prepare CSV with columns `path,label,split` (relative image path, 0 reference/negative or 1 anomaly/positive, calibration or test). Duplicate file content is rejected. Choose a labelled benchmark sampled independently of training, split by identity/source/video before evaluating, and hold out entirely different generators/datasets where possible. Do not upload or commit benchmark data unless authorized.

`--calibrate-target-fpr` selects a threshold using calibration negatives only (empirical false-positive bound on that split, not a guarantee of future performance); reports then compute test metrics independently. No thresholds are silently written back to the model. Use sufficiently large and representative calibration data and audit subgroup errors; the toy dataset is far too small for real calibration. Undefined metrics are null. ROC-AUC and average precision use negated decision scores so higher values denote anomalies.

## Train a candidate (optional)

The checked-in legacy artifact provenance is incomplete; the historical script used CelebA, but its exact training samples/split are unknown. This training CLI uses a directory of only authorized reference-distribution images, not a managed dataset download:

```sh
python train_model.py path/to/reference-images --output candidate-models/v2 --version v2
# Set MODEL_DIR=candidate-models/v2 in your shell to evaluate or run the candidate.
```

It uses the same preprocessing as inference, writes a new versioned/checksummed model directory, and refuses to overwrite an existing directory. Never load joblib models from unknown or untrusted sources; hash verification only establishes consistency with the trusted manifest. Replacement deployment requires held-out benchmark evaluation and human review. See [model card](MODEL_CARD.md).

## Deployment

```sh
docker build -t verity-anomaly .
docker run --rm -p 127.0.0.1:8000:8000 verity-anomaly
curl http://127.0.0.1:8000/health/ready
```

The image runs a non-root process with lean CPU-only API dependencies, separate from Streamlit and its Arrow dependency; standard VGG16 weights are downloaded at build time. Use /health/live as a liveness probe and /health/ready as readiness (first warmup may take time). One worker, two threads, and bounded inference keep memory predictable; scale only after load tests. Behind a TLS reverse proxy, add access controls, per-user rate limiting, body/request timeouts, metrics and tracing, vulnerability scans and privacy/retention policy. Do not expose the unauthenticated research service publicly without those controls. The Docker healthcheck verifies the process, not model accuracy.

## Verification

```sh
python -m unittest -v
node --check web/app.js
```

CI tests the API, validation, Streamlit startup, evaluation formulas and actual scoring on generated images. The production inference pathway is exercised without user photos. Synthetic test success proves integration, not detection accuracy. External benchmark validation, load/security testing and production governance remain necessary.
