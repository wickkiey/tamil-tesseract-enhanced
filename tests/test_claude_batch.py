import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf
from PIL import Image
import requests

from data_generation.split_dataset import discover
from llm_data_generation.claude_batch import (
    batch_status, download_results, import_results, prepare_images, submit_batch,
)
from llm_data_generation.generate import Line


class ClaudeBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdfs = self.root / "pdfs"
        self.pdfs.mkdir()
        self.run = self.root / "run"
        self.output = self.root / "dataset"
        document = pymupdf.open()
        page = document.new_page(width=200, height=100)
        page.insert_text((10, 30), "First line", fontsize=18)
        page.insert_text((10, 70), "Second line", fontsize=18)
        document.save(self.pdfs / "book.pdf")
        document.close()
        self.assertEqual(prepare_images(self.pdfs, self.run, dpi=72), 2)

    def submit(self):
        response = Mock()
        response.json.return_value = {"id": "msgbatch_test"}
        with patch("llm_data_generation.claude_batch.requests.post", return_value=response) as post:
            self.assertEqual(submit_batch(self.run, "secret", "claude-test"), "msgbatch_test")
        request = json.loads(post.call_args.kwargs["data"])
        self.assertEqual(len(request["requests"]), 2)
        self.assertEqual(request["requests"][0]["params"]["messages"][0]["content"][0]["type"], "image")
        return request

    def write_results(self, results):
        (self.run / "results.jsonl").write_text(
            "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results),
            encoding="utf-8",
        )

    @staticmethod
    def success(identifier, text, stop="end_turn"):
        return {"custom_id": identifier, "result": {"type": "succeeded", "message": {
            "stop_reason": stop, "content": [{"type": "text", "text": text}],
        }}}

    def test_submit_download_import_and_resume(self):
        self.submit()
        with self.assertRaises(FileExistsError):
            submit_batch(self.run, "secret", "claude-test")
        results = [self.success("line_000001", "second"), self.success("line_000000", "first")]
        status_response = Mock()
        status_response.json.return_value = {"processing_status": "ended"}
        download_response = Mock()
        download_response.__enter__ = Mock(return_value=download_response)
        download_response.__exit__ = Mock(return_value=False)
        download_response.iter_content.return_value = [
            ("\n".join(json.dumps(result) for result in results) + "\n").encode()
        ]
        with patch("llm_data_generation.claude_batch.requests.get",
                   side_effect=[status_response, status_response, download_response]):
            self.assertEqual(batch_status(self.run, "secret")["processing_status"], "ended")
            download_results(self.run, "secret")
        self.assertEqual(import_results(self.run, self.output), (2, []))
        self.assertEqual(len(discover(self.output, include=("llm",))), 2)
        self.assertEqual(import_results(self.run, self.output), (0, []))
        next(self.output.glob("*.gt.txt")).write_text("edited\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            import_results(self.run, self.output)

    def test_errors_and_incomplete_results(self):
        self.submit()
        self.write_results([self.success("line_000000", "first")])
        with self.assertRaisesRegex(ValueError, "Missing result IDs"):
            import_results(self.run, self.output)
        self.assertFalse(self.output.exists())
        self.write_results([self.success("line_000000", "first"),
                            self.success("line_000001", "cut off", stop="max_tokens")])
        saved, errors = import_results(self.run, self.output)
        self.assertEqual(saved, 1)
        self.assertIn("max_tokens", errors[0])

    def test_api_failures_and_unfinished_batches(self):
        self.submit()
        pending = Mock()
        pending.json.return_value = {"processing_status": "in_progress"}
        with patch("llm_data_generation.claude_batch.requests.get", return_value=pending):
            with self.assertRaisesRegex(ValueError, "not finished"):
                download_results(self.run, "secret")
        self.write_results([
            self.success("line_000000", "first"),
            {"custom_id": "line_000001", "result": {"type": "errored", "error": {"message": "invalid"}}},
        ])
        saved, errors = import_results(self.run, self.output)
        self.assertEqual(saved, 1)
        self.assertIn("invalid", errors[0])

    def test_interrupted_submission_cannot_resubmit(self):
        with patch("llm_data_generation.claude_batch.requests.post",
                   side_effect=requests.exceptions.Timeout):
            with self.assertRaises(requests.exceptions.Timeout):
                submit_batch(self.run, "secret", "claude-test")
        with self.assertRaises(FileExistsError):
            submit_batch(self.run, "secret", "claude-test")
        with self.assertRaisesRegex(ValueError, "check the Claude Console"):
            batch_status(self.run, "secret")

    def test_changed_images_are_rejected(self):
        self.submit()
        self.write_results([self.success("line_000000", "first"), self.success("line_000001", "second")])
        next((self.run / "images").glob("*.png")).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image changed"):
            import_results(self.run, self.output)

    def test_five_image_test_then_remaining_full_batch(self):
        lines = [Line(f"llm_book_p001_l{i:03d}", Image.new("L", (20, 10), i)) for i in range(1, 8)]
        test_run = self.root / "test-run"
        with patch("llm_data_generation.claude_batch.pdf_lines", return_value=iter(lines)):
            self.assertEqual(prepare_images(self.pdfs, test_run, max_images=5, output=self.output), 5)
        response = Mock()
        response.json.return_value = {"id": "msgbatch_test"}
        with patch("llm_data_generation.claude_batch.requests.post", return_value=response) as post:
            submit_batch(test_run, "secret", "claude-test")
        requests_sent = json.loads(post.call_args.kwargs["data"])["requests"]
        self.assertEqual(len(requests_sent), 5)
        (test_run / "results.jsonl").write_text(
            "".join(json.dumps(self.success(item["custom_id"], "text")) + "\n" for item in requests_sent),
            encoding="utf-8",
        )
        self.assertEqual(import_results(test_run, self.output), (5, []))
        full_run = self.root / "full-run"
        with patch("llm_data_generation.claude_batch.pdf_lines", return_value=iter(lines)):
            self.assertEqual(prepare_images(self.pdfs, full_run, output=self.output), 2)
        remaining = {path.stem for path in (full_run / "images").glob("*.png")}
        self.assertEqual(remaining, {line.stem for line in lines[5:]})

    def test_limit_validation_and_incomplete_pairs(self):
        for invalid in (0, -1, 1.5, True):
            with self.subTest(max_images=invalid):
                with self.assertRaisesRegex(ValueError, "max_images"):
                    prepare_images(self.pdfs, self.root / "invalid", max_images=invalid)
        line = Line("llm_book_p001_l001", Image.new("L", (20, 10)))
        self.output.mkdir()
        (self.output / f"{line.stem}.gt.txt").write_text("existing", encoding="utf-8")
        with patch("llm_data_generation.claude_batch.pdf_lines", return_value=iter([line])):
            with self.assertRaisesRegex(FileExistsError, "Incomplete pair"):
                prepare_images(self.pdfs, self.root / "incomplete", output=self.output)


if __name__ == "__main__":
    unittest.main()
