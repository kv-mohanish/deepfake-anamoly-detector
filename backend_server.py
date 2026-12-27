from flask import Flask, request, jsonify, send_file
from detector import ROOT, MAX_BYTES, InvalidImage, predict

def create_app(predictor=predict):
    app=Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"]=MAX_BYTES+64*1024

    @app.get("/")
    def home():
        return send_file(ROOT/"index.html")

    @app.get("/health")
    def health():
        return jsonify(status="running", inference="loaded on demand")

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Image too large."),413

    @app.post("/predict")
    def handle_prediction():
        file=request.files.get("image")
        if not file or not file.filename:
            return jsonify(error="No image file provided."),400
        try:
            score=predictor(file.read(MAX_BYTES+1))
            return jsonify(score=score, is_anomaly=score<0)
        except InvalidImage as exc:
            return jsonify(error=str(exc)),400
        except Exception:
            app.logger.exception("Model inference failed")
            return jsonify(error="Inference unavailable. Check model files, dependencies and VGG16 weights."),503
    return app

app=create_app()
if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000)
