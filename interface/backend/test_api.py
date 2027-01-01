"""API tests on a real slice of the annotated dataset.

Run from interface/backend:  .venv\\Scripts\\python -m unittest test_api -v
Tests that need the trained model are skipped when training/results/final_model/best.pt is missing.
"""
import base64
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

import main
from inference import load_segmenter

BACKEND_DIR = Path(__file__).resolve().parent
SLICE = BACKEND_DIR.parents[1] / "annotation" / "annotated_dataset" / "images" / "ACR5_3" / "ACR5_3_W2_8.jpg"
HAS_MODEL = main.MODEL_PATH.is_file()


def png_bytes(image):
    return cv2.imencode(".png", image)[1].tobytes()


def decode_mask(response_json):
    data = np.frombuffer(base64.b64decode(response_json["mask_png"]), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def reference_mask(model, image, height, width, threshold):
    """The training preprocessing written out step by step, independently of inference.py."""
    x = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - x.mean()) / (x.std() + 1e-6)
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.from_numpy(x)[None, None]))[0, 0].numpy()
    prob = cv2.resize(prob, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return prob >= threshold


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)
        cls.client.__enter__()                  # runs the start-up code (model loading)
        cls.slice = cv2.imread(str(SLICE), cv2.IMREAD_GRAYSCALE)

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def segment(self, content, name="slice.png", mime="image/png"):
        return self.client.post("/api/segment", files={"file": (name, content, mime)})

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})

    @unittest.skipUnless(HAS_MODEL, "no trained model installed")
    def test_model_status(self):
        status = self.client.get("/api/model").json()
        self.assertTrue(status["ready"])
        self.assertEqual(status["details"]["input_size"], [320, 224])
        self.assertEqual(status["details"]["normalization"], "zscore")
        self.assertEqual(status["details"]["threshold"], 0.5)

    @unittest.skipUnless(HAS_MODEL, "no trained model installed")
    def test_mask_has_image_size_and_binary_values(self):
        response = self.segment(png_bytes(self.slice))
        self.assertEqual(response.status_code, 200)
        body = response.json()
        mask = decode_mask(body)
        self.assertEqual(mask.shape, self.slice.shape)
        self.assertEqual((body["height"], body["width"]), self.slice.shape)
        self.assertTrue(set(np.unique(mask).tolist()) <= {0, 255})
        self.assertEqual(body["area_px"], int((mask > 0).sum()))

    @unittest.skipUnless(HAS_MODEL, "no trained model installed")
    def test_mask_matches_reference_preprocessing(self):
        segmenter = main.state["segmenter"]
        s = segmenter.settings
        for size in [(311, 227), (622, 454), (257, 201)]:
            image = cv2.resize(self.slice, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
            api_mask = decode_mask(self.segment(png_bytes(image)).json()) > 0
            expected = reference_mask(segmenter.model, image, s.height, s.width, s.threshold)
            self.assertEqual(api_mask.shape, image.shape)
            self.assertEqual(int((api_mask != expected).sum()), 0, f"size {size}")

    @unittest.skipUnless(HAS_MODEL, "no trained model installed")
    def test_colour_png_is_read_as_grayscale(self):
        gray = decode_mask(self.segment(png_bytes(self.slice)).json())
        colour = decode_mask(self.segment(png_bytes(cv2.cvtColor(self.slice, cv2.COLOR_GRAY2BGR))).json())
        self.assertTrue(np.array_equal(gray, colour))

    def test_rejects_invalid_uploads(self):
        cases = [
            (b"not an image", "notes.txt", "text/plain", 415),
            (b"", "empty.png", "image/png", 415),
            (b"BM" + bytes(100), "image.bmp", "image/bmp", 415),
            (png_bytes(self.slice)[:60], "truncated.png", "image/png", 400),
            (png_bytes(np.zeros((8, 8), np.uint8)), "tiny.png", "image/png", 400),
        ]
        if HAS_MODEL:
            cases.append((b"\x89PNG\r\n\x1a\n" + bytes(main.MAX_UPLOAD_BYTES), "huge.png", "image/png", 413))
        for content, name, mime, expected in cases:
            with self.subTest(name=name):
                response = self.segment(content, name, mime)
                if main.state["segmenter"] is None:
                    self.assertEqual(response.status_code, 503)
                else:
                    self.assertEqual(response.status_code, expected)
                    self.assertIsInstance(response.json()["detail"], str)

    def test_missing_file_field(self):
        self.assertEqual(self.client.post("/api/segment").status_code, 422)

    def test_no_model_gives_503(self):
        saved = dict(main.state)
        main.state.update(segmenter=None, message="No trained model is installed yet.")
        try:
            self.assertFalse(self.client.get("/api/model").json()["ready"])
            response = self.segment(png_bytes(self.slice))
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["detail"], "No trained model is installed yet.")
        finally:
            main.state.update(saved)

    def test_training_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            torch.save({"model": {}, "optimizer": {}, "state": {}}, path)
            with self.assertRaises(ValueError):
                load_segmenter(path)


if __name__ == "__main__":
    sys.exit(unittest.main())
