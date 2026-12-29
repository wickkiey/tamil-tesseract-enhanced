import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import fitz
from PIL import Image
from streamlit.testing.v1 import AppTest


class LabelPdfTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        models = {name: root / f"{name}.traineddata" for name in ("tesseract", "finetuned")}
        for model in models.values():
            model.write_bytes(b"model")
        config = root / "config.json"
        config.write_text(json.dumps({
            "tesseract_models": {name: str(path) for name, path in models.items()},
            "default_tesseract_model": "finetuned",
            "output_dir": str(root),
        }), encoding="utf-8")
        document = fitz.open()
        document.new_page()
        upload = io.BytesIO(document.tobytes())
        document.close()
        upload.name = "book.pdf"
        env_patch = patch.dict(os.environ, {"LABELING_CONFIG": str(config)})
        upload_patch = patch("streamlit.file_uploader", return_value=upload)
        env_patch.start()
        upload_patch.start()
        self.addCleanup(env_patch.stop)
        self.addCleanup(upload_patch.stop)

        self.app = AppTest.from_file(str(Path(__file__).resolve().parent.parent /
                                         "data_generation" / "label_pdf.py"), default_timeout=20).run()
        self.app.session_state["processed"] = {
            0: {"version": 1, "lines": [Image.new("L", (100, 30), 255)]}
        }
        self.app.run()
        self.assertFalse(self.app.exception)

    def click(self, label):
        next(button for button in self.app.button if button.label == label).click().run()

    def test_both_models_populate_text_and_confidence(self):
        def run_tesseract(args, **kwargs):
            output = ("text\tconf\nword\t95\n" if args[-1].endswith("line_tsv")
                      else args[args.index("-l") + 1] + "\n")
            return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")

        with patch("subprocess.run", side_effect=run_tesseract):
            for label, expected in (("Tesseract (finetuned)", "finetuned"), ("Tesseract", "tesseract")):
                with self.subTest(label=label):
                    self.click(label)
                    self.assertFalse(self.app.exception)
                    self.assertEqual(self.app.text_input[0].value, expected)
                    self.assertIn(f"{label} word confidence:", [caption.value for caption in self.app.caption])

    def test_ocr_failures_are_reported(self):
        with patch("subprocess.run", return_value=subprocess.CompletedProcess(
                [], 1, stdout="", stderr="bad model")):
            self.click("Tesseract")
            self.assertIn("bad model", self.app.error[0].value)
        with patch("subprocess.run", return_value=subprocess.CompletedProcess(
                [], 0, stdout="", stderr="")):
            self.click("Tesseract")
            self.assertIn("returned empty text", self.app.error[0].value)


if __name__ == "__main__":
    unittest.main()
