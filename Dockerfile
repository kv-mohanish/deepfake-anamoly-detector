FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 KERAS_HOME=/opt/keras TF_CPP_MIN_LOG_LEVEL=2 CUDA_VISIBLE_DEVICES=-1
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --create-home app && mkdir -p /opt/keras && chown -R app:app /opt/keras
COPY requirements-api.txt requirements-core.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY backend_server.py detector.py model_manifest.json scaler.joblib svm_model.joblib index.html ./
COPY web ./web
USER app
# Download standard ImageNet weights at build time, not on deployment requests.
RUN python -c "from tensorflow.keras.applications import VGG16; VGG16(weights='imagenet',include_top=False,pooling='avg')"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=8s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live',timeout=5)"
CMD ["gunicorn","--bind","0.0.0.0:8000","--workers","1","--threads","2","--timeout","120","--access-logfile","-","backend_server:app"]
