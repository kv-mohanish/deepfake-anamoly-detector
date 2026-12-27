import io
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from detector import DEFAULT, Detector, InvalidImage, ModelUnavailable, ModelBusy, decode_image, sha256_file
from backend_server import create_app
from evaluate import read_cases, run_evaluation, select_threshold
from generate_fixtures import generate

def png():
    data=io.BytesIO()
    Image.new("RGB",(50,40)).save(data,format="PNG")
    return data.getvalue()

class ImageTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(decode_image(png()).size,(224,224))
    def test_invalid(self):
        for data in (b"not an image",b"",png()[:30]):
            with self.subTest(data=data[:16]), self.assertRaises(InvalidImage):
                decode_image(data)
    def test_wrong_format(self):
        data=io.BytesIO()
        Image.new("RGB",(30,30)).save(data,format="GIF")
        with self.assertRaises(InvalidImage):
            decode_image(data.getvalue())
    def test_large(self):
        with self.assertRaises(InvalidImage):
            decode_image(b"x"*(10*1024*1024+1))
    def test_manifest_hashes(self):
        for name,digest in DEFAULT.manifest["artifacts"].items():
            self.assertEqual(sha256_file(DEFAULT.root/name),digest)
    def test_model_init_error(self):
        def fail(): raise RuntimeError("internal")
        detector=Detector(loader=fail)
        with self.assertRaises(ModelUnavailable):
            detector.warmup()
        self.assertFalse(detector.ready)

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.detector=Detector(loader=lambda:("model","scaler","svm"))
        self.client=create_app(lambda data:-.5,detector=self.detector).test_client()
    def post(self, client=None, data=None):
        return (client or self.client).post("/v1/predict",data={"image":(io.BytesIO(png() if data is None else data),"sample.png")})
    def test_home_and_assets(self):
        for path in ("/","/assets/app.js","/assets/style.css","/v1/model"):
            with self.subTest(path=path):
                response=self.client.get(path)
                self.assertEqual(response.status_code,200)
                response.close()
    def test_model_and_health(self):
        self.assertEqual(self.client.get("/health/live").json["status"],"running")
        self.assertFalse(self.detector.ready)
        self.assertEqual(self.client.get("/health/ready").json["status"],"ready")
        self.assertTrue(self.detector.ready)
        self.assertEqual(self.client.get("/v1/model").json["feature_dimensions"],512)
    def test_prediction_contract(self):
        result=self.post()
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json["score"],-.5)
        self.assertTrue(result.json["is_anomaly"])
        self.assertEqual(result.json["verdict"],"anomaly")
        self.assertEqual(result.json["threshold"],0.0)
        self.assertEqual(result.json["request_id"],result.headers["X-Request-ID"])
        self.assertEqual(result.headers["Cache-Control"],"no-store")
        self.assertIn("Content-Security-Policy",result.headers)
    def test_exact_threshold(self):
        result=self.post(create_app(lambda data:0.0,detector=self.detector).test_client())
        self.assertFalse(result.json["is_anomaly"])
    def test_request_validation(self):
        self.assertEqual(self.client.post("/v1/predict",json={}).status_code,415)
        self.assertEqual(self.client.post("/v1/predict",data={},content_type="multipart/form-data").status_code,400)
        self.assertEqual(self.client.post("/v1/predict",data={"image":(io.BytesIO(png()),"a.png"),"extra":"value"}).status_code,400)
        response=self.post(data=b"x"*(10*1024*1024+1))
        self.assertEqual(response.status_code,413)
    def test_malformed(self):
        client=create_app(detector=self.detector).test_client()
        self.assertEqual(self.post(client,b"bad image").status_code,422)
    def test_busy_and_failure(self):
        for exception,code in ((ModelBusy("busy"),"MODEL_BUSY"),(ModelUnavailable("secret internals"),"MODEL_UNAVAILABLE")):
            def fail(data): raise exception
            client=create_app(fail,detector=self.detector).test_client()
            result=self.post(client)
            self.assertEqual(result.status_code,503)
            self.assertEqual(result.json["code"],code)
            self.assertNotIn("secret internals",result.json["error"])
    def test_nonfinite(self):
        result=self.post(create_app(lambda data:float("nan"),detector=self.detector).test_client())
        self.assertEqual(result.status_code,503)

class EvaluationTests(unittest.TestCase):
    def test_selection_uses_calibration_negatives(self):
        rows=[{"label":0,"score":s} for s in (-3,-1,0,1)]
        rows.append({"label":1,"score":-100})
        self.assertEqual(select_threshold(rows,.25),-1)
    def test_synthetic_fixture_flow(self):
        with tempfile.TemporaryDirectory() as temp:
            cases=read_cases(generate(Path(temp)))
            self.assertEqual(len(cases),12)
            report=run_evaluation(cases,lambda data:0.2,0.0)
            self.assertEqual(report["test"]["samples"],6)
            self.assertEqual(report["test"]["confusion_matrix"],{"tp":0,"tn":3,"fp":0,"fn":3})
            self.assertEqual(report["test"]["roc_auc"],.5)
            self.assertIsNone(report["test"]["precision"])
            self.assertEqual(len(report["predictions"]),12)
            self.assertTrue(json.dumps(report,allow_nan=False))
    def test_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"a.png").write_bytes(png())
            (root/"b.png").write_bytes(png())
            manifest=root/"manifest.csv"
            manifest.write_text("path,label,split\na.png,0,calibration\nb.png,1,test\n")
            with self.assertRaisesRegex(ValueError,"duplicate"):
                read_cases(manifest)

if __name__=="__main__":
    unittest.main()
