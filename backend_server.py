"""Flask app factory and WSGI entry point."""
import logging
import math
import os
from time import perf_counter
from uuid import uuid4
from flask import Flask, g, jsonify, request, send_file
from detector import ROOT, MAX_BYTES, DEFAULT, InvalidImage, ModelBusy, ModelUnavailable

def create_app(predictor=None, detector=DEFAULT):
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES + 64 * 1024,
                      MAX_FORM_MEMORY_SIZE=256 * 1024, MAX_FORM_PARTS=3)
    score_image = predictor or detector.predict
    metadata = detector.metadata()
    threshold = float(metadata["threshold"])

    @app.before_request
    def request_context():
        g.request_id = uuid4().hex
        g.started = perf_counter()

    @app.after_request
    def headers(response):
        response.headers["X-Request-ID"] = g.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        response.headers["Cache-Control"] = "no-store"
        app.logger.info("request_id=%s method=%s route=%s status=%d duration_ms=%.2f",
                        g.request_id, request.method, request.url_rule.rule if request.url_rule else "unmatched",
                        response.status_code, (perf_counter() - g.started) * 1000)
        return response

    def error(code, message, status):
        return jsonify(error=message, code=code, request_id=g.request_id), status

    @app.get("/")
    def home():
        return send_file(ROOT / "index.html")

    @app.get("/assets/app.js")
    def script():
        return send_file(ROOT / "web" / "app.js", mimetype="text/javascript")

    @app.get("/assets/style.css")
    def stylesheet():
        return send_file(ROOT / "web" / "style.css", mimetype="text/css")

    @app.get("/health")
    @app.get("/health/live")
    def live():
        return jsonify(status="running")

    @app.get("/health/ready")
    def ready():
        try:
            detector.warmup()
            return jsonify(status="ready", model_version=metadata["model_version"])
        except ModelUnavailable:
            app.logger.exception("model readiness failed request_id=%s", g.request_id)
            return error("MODEL_UNAVAILABLE", "Model is not ready.", 503)

    @app.get("/v1/model")
    def model():
        return jsonify(metadata)

    @app.errorhandler(413)
    def too_large(_):
        return error("PAYLOAD_TOO_LARGE", "Image or form exceeds upload limits.", 413)

    @app.post("/predict")
    @app.post("/v1/predict")
    def handle_prediction():
        if request.mimetype != "multipart/form-data":
            return error("UNSUPPORTED_MEDIA_TYPE", "Use multipart/form-data with one image field.", 415)
        files = request.files.getlist("image")
        if len(files) != 1 or not files[0].filename or len(request.files) != 1 or request.form:
            return error("INVALID_REQUEST", "Provide exactly one image file and no additional fields.", 400)
        image_data = files[0].read(MAX_BYTES + 1)
        if len(image_data) > MAX_BYTES:
            return error("PAYLOAD_TOO_LARGE", "Image exceeds the 10 MiB limit.", 413)
        try:
            score = float(score_image(image_data))
            if not math.isfinite(score):
                raise ModelUnavailable("Nonfinite score")
            anomaly = score < threshold
            return jsonify(score=score, is_anomaly=anomaly,
                           verdict="anomaly" if anomaly else "in_distribution",
                           threshold=threshold, model_version=metadata["model_version"],
                           request_id=g.request_id, disclaimer=metadata["limitations"])
        except InvalidImage as exc:
            return error("INVALID_IMAGE", str(exc), 422)
        except ModelBusy:
            response, status = error("MODEL_BUSY", "Inference is busy. Retry shortly.", 503)
            response.headers["Retry-After"] = "2"
            return response, status
        except Exception:
            app.logger.exception("inference failed request_id=%s", g.request_id)
            return error("MODEL_UNAVAILABLE", "Model inference is temporarily unavailable.", 503)

    return app

app = create_app()
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")))
