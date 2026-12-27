# AI-Powered Image Anomaly Detector

A research prototype that uses ImageNet VGG16 embeddings, StandardScaler and One-Class SVM to score whether an image differs from the learned training distribution. It cannot establish whether an image is a deepfake or authentic. A negative score denotes an outlier; positive scores do not prove authenticity. The score is not calibrated probability.

## Run locally
Use Python 3.11 with a virtual environment and `pip install -r requirements.txt`.
```sh
python backend_server.py
# Open http://127.0.0.1:5000 in a browser
# Or:
streamlit run streamlit_app_styled.py
```
The included joblib artifacts must be trusted; never unpickle models from untrusted sources. VGG16 downloads its ImageNet weights on the first inference if not already cached. Artifact compatibility depends on the original training environment; if incompatible, retrain using `python train_model.py` after preparing CelebA per TensorFlow Datasets instructions (and its dataset license). The server starts without downloading a model, with /health confirming HTTP availability only. Inference errors are explicitly reported; neither camera nor uploaded photos bypass the model. Images are processed locally and not logged to an external database.

## API
```sh
curl -F "image=@sample.jpg" http://127.0.0.1:5000/predict
```
Accepts JPEG, PNG and WebP ≤10 MiB and 25 megapixels. Returns JSON with numerical `score` and boolean `is_anomaly` based on score < 0. The Flask frontend and Streamlit use the same preprocessing/inference pipeline.

## Tests
`python -m unittest -v test_detector` exercises image validation; `python -m py_compile detector.py backend_server.py streamlit_app_styled.py train_model.py` checks syntax. Full model scoring needs TensorFlow and trained artifacts, and was not verified by the offline unit tests. Actual deepfake evaluation requires a representative labelled benchmark; do not infer accuracy from this prototype.
