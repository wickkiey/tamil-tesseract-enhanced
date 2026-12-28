import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf
from openpyxl import load_workbook
from PIL import Image
import requests

from data_generation.split_dataset import discover
from llm_data_generation.claude_batch import (
    available_run_dir, batch_status, claude_image, download_results, existing_batch_lines, import_results, prepare_images,
    prepare_random_groups, submit_batch, submit_merged_batch, import_merged_results,
    merged_batch_status, download_merged_results, merge_line_images, parse_merged_response, random_page_groups,
    otsu_line_crops, tesseract_has_text, tesseract_line_confidence, token_usage,
)
from llm_data_generation.generate import Line
from llm_data_generation.review import pending_items, review_batch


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

    def test_import_does_not_restore_reviewed_or_rejected_lines(self):
        self.submit()
        self.write_results([self.success("line_000000", "first"),
                            self.success("line_000001", "second")])
        self.assertEqual(import_results(self.run, self.output), (2, []))
        items = pending_items(self.output)
        review_batch(self.output, self.root / "labelled", self.root / "rejected", items,
                     {item.stem: "corrected" for item in items}, {items[1].stem})
        self.assertEqual(import_results(self.run, self.output), (0, []))
        self.assertEqual(pending_items(self.output), [])

    def test_batch_generation_deduplicates_approved_lines(self):
        self.output.mkdir()
        stem = "llm_book-deadbeef0001-300dpi_p013_ocr_c003"
        Image.new("L", (20, 10), 255).save(self.output / f"{stem}.png")
        (self.output / f"{stem}.gt.txt").write_text("text\n", encoding="utf-8")
        item = pending_items(self.output)[0]
        review_batch(self.output, self.root / "labelled", self.root / "rejected",
                     [item], {stem: "corrected"}, set())
        self.assertEqual(existing_batch_lines(self.root / "new", self.output)[("deadbeef0001", 13)], {(300, 3)})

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

    def test_existing_run_gets_new_directory_without_changing_original(self):
        original_images = {path.name: path.read_bytes() for path in (self.run / "images").glob("*.png")}
        new_run = available_run_dir(self.run)
        self.assertNotEqual(new_run, self.run)
        self.assertEqual(new_run.parent, self.run.parent)
        self.assertEqual(prepare_images(self.pdfs, new_run, dpi=72, max_images=1), 1)
        self.assertEqual({path.name: path.read_bytes() for path in (self.run / "images").glob("*.png")},
                         original_images)
        another_run = available_run_dir(self.run)
        self.assertNotEqual(new_run, another_run)

    def test_sent_image_is_resized_and_padded_without_changing_training_crop(self):
        image_path = sorted((self.run / "images").glob("*.png"))[0]
        Image.new("L", (400, 40), 0).save(image_path)
        original = image_path.read_bytes()
        preview = claude_image(image_path, max_dimension=200, padding=10)
        self.assertEqual(preview.size, (200, 38))
        self.assertEqual(preview.getpixel((0, 0)), 255)
        self.assertEqual(preview.getpixel((10, 10)), 0)
        response = Mock()
        response.json.return_value = {"id": "msgbatch_test"}
        with patch("llm_data_generation.claude_batch.requests.post", return_value=response) as post:
            submit_batch(self.run, "secret", "claude-test", image_max_dimension=200, image_padding=10)
        request = json.loads(post.call_args.kwargs["data"])
        encoded = request["requests"][0]["params"]["messages"][0]["content"][0]["source"]["data"]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
            self.assertEqual(sent.size, preview.size)
            self.assertEqual(sent.tobytes(), preview.tobytes())
        self.assertEqual(image_path.read_bytes(), original)
        self.write_results([self.success("line_000000", "first"), self.success("line_000001", "second")])
        self.assertEqual(import_results(self.run, self.output), (2, []))
        self.assertEqual((self.output / image_path.name).read_bytes(), original)

    def test_small_images_are_not_enlarged_and_invalid_options_are_rejected(self):
        path = sorted((self.run / "images").glob("*.png"))[0]
        Image.new("L", (30, 10), 0).save(path)
        self.assertEqual(claude_image(path, 200, 10).size, (50, 30))
        for maximum, padding in [(20, 10), (200, -1), (200, 1.5), (True, 0)]:
            with self.subTest(maximum=maximum, padding=padding):
                with self.assertRaises(ValueError):
                    claude_image(path, maximum, padding)

    def test_height_limit_preserves_aspect_ratio_and_padding(self):
        path = sorted((self.run / "images").glob("*.png"))[0]
        Image.new("L", (400, 200), 0).save(path)
        self.assertEqual(claude_image(path, 300, 10, max_height=100).size, (180, 100))
        self.assertEqual(claude_image(path, 100, 0, max_height=150).size, (100, 50))
        self.assertEqual(claude_image(path, None, 0, max_height=100).size, (200, 100))
        self.assertEqual(claude_image(path, 500, 0, max_height=300).size, (400, 200))
        for value in (0, -1, True, 1.5):
            with self.subTest(max_height=value), self.assertRaises(ValueError):
                claude_image(path, 300, 0, max_height=value)

    def test_usage_includes_invalid_responses_and_reports_missing_usage(self):
        first = self.success("line_000000", "first")
        first["result"]["message"]["usage"] = {"input_tokens": 120, "output_tokens": 30}
        second = self.success("line_000001", "unfinished", stop="max_tokens")
        second["result"]["message"]["usage"] = {"input_tokens": 20, "output_tokens": 50}
        self.write_results([first, second, {"custom_id": "extra", "result": {"type": "errored"}}])
        self.assertEqual(token_usage(self.run / "results.jsonl"), (140, 80, 2, 1))

    def test_submit_notebook_polls_until_batch_ends(self):
        notebook_path = Path(__file__).resolve().parents[1] / "llm_data_generation" / "02_submit_claude_batch.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        cell = next(cell for cell in notebook["cells"] if cell.get("id") == "5b429ac7")
        status = Mock(side_effect=[
            {"processing_status": "in_progress", "request_counts": {}},
            {"processing_status": "canceling", "request_counts": {}},
            {"processing_status": "ended", "request_counts": {}},
        ])
        environment = Mock()
        environment.environ = {"ANTHROPIC_API_KEY": "test-key"}
        namespace = {"os": environment, "merged_batch_status": status,
                     "RUN_DIR": self.run, "WORKSPACE_ID": None}
        with patch("time.sleep") as sleep:
            exec(compile("".join(cell["source"]), str(notebook_path), "exec"), namespace)
        self.assertEqual(status.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        sleep.assert_called_with(10)

    def test_batch_notebooks_pass_configured_image_options(self):
        from llm_data_generation import batch_config

        notebooks = Path(__file__).resolve().parents[1] / "llm_data_generation"
        generation = json.loads((notebooks / "01_generate_claude_batch.ipynb").read_text(encoding="utf-8"))
        submit = json.loads((notebooks / "02_submit_claude_batch.ipynb").read_text(encoding="utf-8"))
        generate_cells = {cell["id"]: "".join(cell["source"]) for cell in generation["cells"]}
        submit_cells = {cell["id"]: "".join(cell["source"]) for cell in submit["cells"]}

        generation_namespace = {}
        exec(generate_cells["fd41d49f"], generation_namespace)
        prepare = Mock(return_value={"groups": []})
        generation_namespace["prepare_random_groups"] = prepare
        exec(generate_cells["73828975"], generation_namespace)
        self.assertEqual(prepare.call_args.kwargs["line_gap"], batch_config.LINE_GAP_PIXELS)
        self.assertEqual(prepare.call_args.kwargs["max_line_height"], batch_config.MAX_LINE_HEIGHT)
        self.assertEqual(prepare.call_args.kwargs["report_image_max_dimension"], batch_config.IMAGE_MAX_DIMENSION)
        self.assertEqual(prepare.call_args.kwargs["report_image_max_height"], batch_config.IMAGE_MAX_HEIGHT)
        self.assertEqual(prepare.call_args.kwargs["report_prompt_tokens"], batch_config.REPORT_PROMPT_TOKENS)
        self.assertEqual(prepare.call_args.kwargs["report_output_tokens"], batch_config.REPORT_OUTPUT_TOKENS)

        (self.run / "merged_batch.json").write_text(json.dumps({"groups": []}), encoding="utf-8")
        submit_namespace = {}
        with patch("pathlib.Path.read_text", return_value=json.dumps({"groups": []})):
            exec(submit_cells["f2bb49b7"], submit_namespace)
        submit_batch_mock = Mock(return_value="msgbatch_test")
        submit_namespace["submit_merged_batch"] = submit_batch_mock
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
            exec(submit_cells["9f0799f7"], submit_namespace)
        self.assertEqual(submit_batch_mock.call_args.kwargs["image_max_dimension"], batch_config.IMAGE_MAX_DIMENSION)
        self.assertEqual(submit_batch_mock.call_args.kwargs["image_max_height"], batch_config.IMAGE_MAX_HEIGHT)

    def test_realtime_notebook_omits_temperature_unless_requested(self):
        path = Path(__file__).resolve().parents[1] / "llm_data_generation" / "exp_claude_realtime.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = {cell["id"]: compile("".join(cell["source"]), str(path), "exec")
                 for cell in notebook["cells"] if cell["cell_type"] == "code"}
        response = Mock()
        response.json.return_value = {
            "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": "test transcription"}],
        }
        image_path = self.root / "experiment.png"
        image = Image.new("L", (4000, 1000), 185)
        image.paste(0, (1000, 100, 2000, 500))
        image.save(image_path)
        original = image_path.read_bytes()
        namespace = {}
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}), \
             patch("dotenv.load_dotenv"), patch("IPython.display.display"), \
             patch("llm_data_generation.claude_batch.requests.post", return_value=response) as post:
            exec(cells["experiment-config"], namespace)
            namespace["IMAGE_PATH"] = image_path
            namespace["PROMPT"] = "Transcribe the image"
            exec(cells["experiment-preview"], namespace)
            preview = namespace["image"].copy()
            exec(cells["experiment-request"], namespace)
            self.assertEqual(post.call_args.args[0], "https://api.anthropic.com/v1/messages")
            payload = post.call_args.kwargs["json"]
            self.assertNotIn("temperature", payload)
            image_data = payload["messages"][0]["content"][0]["source"]["data"]
            with Image.open(io.BytesIO(base64.b64decode(image_data))) as sent:
                self.assertEqual(sent.size, (3136, 784))
                self.assertEqual(sent.tobytes(), preview.tobytes())
                self.assertEqual(sent.getpixel((100, 100)), 255)
                self.assertEqual(sent.getpixel((1000, 200)), 0)
            namespace["IMAGE_MAX_DIMENSION"] = 1568
            namespace["CLEAN_BACKGROUND"] = False
            namespace["TEMPERATURE"] = 0
            exec(cells["experiment-request"], namespace)
            self.assertEqual(post.call_args.kwargs["json"]["temperature"], 0)
            image_data = post.call_args.kwargs["json"]["messages"][0]["content"][0]["source"]["data"]
            with Image.open(io.BytesIO(base64.b64decode(image_data))) as sent:
                self.assertEqual(sent.size, (1568, 392))
                self.assertEqual(sent.getpixel((100, 100)), 185)
            response.raise_for_status.side_effect = requests.HTTPError("invalid request")
            with self.assertRaises(requests.HTTPError):
                exec(cells["experiment-request"], namespace)
        self.assertEqual(image_path.read_bytes(), original)

    def test_merge_and_parse_ten_line_response(self):
        lines = [Line(f"llm_line_{index}", Image.new("L", (100, 20), 255)) for index in range(1, 11)]
        merged = merge_line_images(lines, padding=4)
        self.assertGreater(merged.height, 200)
        payload = json.dumps({"lines": [{"id": index, "text": f"line {index}"} for index in range(1, 11)]})
        parsed = parse_merged_response(payload)
        self.assertEqual(len(parsed), 10)
        self.assertEqual(parsed[10], "line 10")
        with self.assertRaisesRegex(ValueError, "Missing transcription for line 2"):
            parse_merged_response(json.dumps({"lines": [{"id": 1, "text": "one"}]}))

    def test_merge_limits_line_height_without_upscaling_or_changing_crops(self):
        tall = Image.new("L", (120, 100), 0)
        short = Image.new("L", (120, 20), 0)
        merged = merge_line_images([Line("tall", tall), Line("short", short)],
                                   padding=8, max_line_height=50)
        label_width = merged.width - 120
        rows = []
        for y in range(merged.height):
            xs = [x for x in range(label_width, merged.width) if merged.getpixel((x, y)) == 0]
            if xs:
                rows.append((y, len(xs)))
        self.assertEqual(len([row for row in rows if row[1] == 60]), 50)
        self.assertEqual(len([row for row in rows if row[1] == 120]), 20)
        self.assertEqual(tall.size, (120, 100))
        self.assertEqual(short.size, (120, 20))
        for value in (0, -1, True, 1.5):
            with self.subTest(max_line_height=value), self.assertRaises(ValueError):
                merge_line_images([Line("tall", tall)], max_line_height=value)

    def test_five_line_group_generation_submission_and_import(self):
        document = pymupdf.open()
        for _ in range(10):
            document.new_page(width=200, height=100)
        document.save(self.pdfs / "ten-pages.pdf")
        document.close()
        crops = [Image.new("L", (100, 20), index) for index in range(5)]
        run_dir = self.root / "five-line-run"
        with patch("llm_data_generation.claude_batch.extract_lines", return_value=crops), \
             patch("llm_data_generation.claude_batch.tesseract_line_confidence", return_value=80.0):
            manifest = prepare_random_groups(
                self.pdfs, run_dir, dpi=72, group_count=1, lines_per_group=5, seed=42,
                line_gap=20, max_line_height=10,
                report_image_max_dimension=500, report_image_max_height=70,
                report_prompt_tokens=100, report_output_tokens=200,
            )
        self.assertEqual(manifest["lines_per_group"], 5)
        self.assertEqual(manifest["line_gap"], 20)
        self.assertEqual(manifest["max_line_height"], 10)
        self.assertEqual(len(manifest["groups"][0]["lines"]), 5)
        self.assertTrue(manifest["groups"][0]["stem"].endswith("_5lines"))
        with Image.open(run_dir / manifest["groups"][0]["lines"][0]["path"]) as crop:
            self.assertEqual(crop.size, (100, 20))
        with Image.open(run_dir / manifest["groups"][0]["main_image"]) as merged:
            self.assertEqual(merged.height, 5 * 40 + 4 * 20)
            original_merged = merged.size
        report = load_workbook(run_dir / "batch_report.xlsx", data_only=True)
        sheet = report.active
        self.assertEqual(sheet["A2"].value, "group_000001")
        self.assertEqual(sheet["B2"].value, str((run_dir / manifest["groups"][0]["main_image"]).resolve()))
        self.assertEqual((sheet["C2"].value, sheet["D2"].value), original_merged)
        self.assertEqual(sheet["F2"].value, 70)
        self.assertEqual(sheet["I2"].value, ((sheet["G2"].value + 27) // 28)
                         * ((sheet["H2"].value + 27) // 28))
        self.assertEqual(sheet["J2"].value, sheet["I2"].value + 100)
        summary = {sheet.cell(row, 1).value: sheet.cell(row, 2).value
                   for row in range(4, sheet.max_row + 1)}
        self.assertAlmostEqual(summary["Sample total batch cost (USD)"],
                               (sheet["J2"].value * 0.05 + 200 * 0.25) / 1_000_000)
        report.close()
        with self.assertRaisesRegex(ValueError, "line gap"):
            prepare_random_groups(self.pdfs, run_dir, dpi=72, group_count=1, lines_per_group=5)
        with self.assertRaisesRegex(ValueError, "max_line_height"):
            prepare_random_groups(self.pdfs, run_dir, dpi=72, group_count=1,
                                  lines_per_group=5, line_gap=20)

        response = Mock()
        response.json.return_value = {"id": "msgbatch_five"}
        with patch("llm_data_generation.claude_batch.requests.post", return_value=response) as post:
            with self.assertRaisesRegex(ValueError, "image_max_height"):
                submit_merged_batch(run_dir, "secret", "claude-test", image_max_height=0)
            post.assert_not_called()
            submit_merged_batch(
                run_dir, "secret", "claude-test", image_max_dimension=500, image_max_height=70,
            )
        submitted = json.loads(post.call_args.kwargs["data"])["requests"][0]["params"]
        self.assertIn("exactly 5 Tamil text lines", submitted["messages"][0]["content"][1]["text"])
        self.assertEqual(submitted["tool_choice"], {"type": "tool", "name": "record_transcription"})
        encoded = submitted["messages"][0]["content"][0]["source"]["data"]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
            self.assertEqual(sent.height, 70)
            self.assertLessEqual(sent.width, 500)
            self.assertAlmostEqual(sent.width / sent.height, original_merged[0] / original_merged[1], delta=0.01)
            self.assertEqual((sheet["E2"].value, sheet["F2"].value), sent.size)
        saved_manifest = json.loads((run_dir / "merged_batch.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_manifest["image_preprocessing"],
                         {"max_dimension": 500, "max_height": 70, "padding": 0})
        from llm_data_generation.claude_batch_report import write_batch_report
        report_path = write_batch_report(run_dir, saved_manifest, 400, 40, 100_001, 200)
        report = load_workbook(report_path, data_only=True)
        sheet = report.active
        self.assertEqual(sheet["F2"].value, 70)
        summary = {sheet.cell(row, 1).value: sheet.cell(row, 2).value
                   for row in range(4, sheet.max_row + 1)}
        self.assertAlmostEqual(summary["Sample total batch cost (USD)"],
                               (sheet["J2"].value * 0.25 + 200 * 1.25) / 1_000_000)
        report.close()

        result = {
            "custom_id": "group_000001",
            "result": {"type": "succeeded", "message": {
                "stop_reason": "tool_use",
                "content": [{
                    "type": "tool_use", "id": "toolu_five", "name": "record_transcription",
                    "input": {"lines": [
                        {"id": index, "text": f"line {index}"} for index in range(1, 6)
                    ]},
                }],
            }},
        }
        (run_dir / "merged_results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        saved, errors = import_merged_results(run_dir, self.output)
        self.assertEqual((saved, errors), (5, []))
        first = pending_items(self.output)[0]
        review_batch(self.output, self.root / "labelled", self.root / "rejected",
                     [first], {first.stem: "corrected"}, set())
        self.assertEqual(import_merged_results(run_dir, self.output), (0, []))
        self.assertEqual(len(pending_items(self.output)), 4)

    def test_haiku_report_accounts_for_server_resize(self):
        from llm_data_generation.claude_batch_report import _haiku_image_size, _visual_tokens

        self.assertEqual(_haiku_image_size(1920, 1080), (1920, 1080))
        self.assertEqual(_haiku_image_size(3840, 2160), (2576, 1449))
        self.assertEqual(_haiku_image_size(2160, 3840), (1449, 2576))
        self.assertEqual(_visual_tokens(2576, 1449), 4784)

    def test_random_groups_replace_crops_below_confidence_threshold(self):
        document = pymupdf.open()
        for _ in range(10):
            document.new_page(width=200, height=100)
        document.save(self.pdfs / "long.pdf")
        document.close()
        crops = [Image.new("L", (20, 10), index) for index in range(11)]
        with patch("llm_data_generation.claude_batch.extract_lines", return_value=crops), \
             patch("llm_data_generation.claude_batch.tesseract_line_confidence",
                   side_effect=[39.9] + [40.0] * 10) as ocr:
            groups = list(random_page_groups(self.pdfs, dpi=72, group_count=1, seed=42))
        self.assertEqual(ocr.call_count, 11)
        self.assertEqual(groups[0].page_number, 10)
        self.assertEqual([line.image.getpixel((0, 0)) for line in groups[0].lines], list(range(1, 11)))
        self.assertTrue(groups[0].lines[0].stem.endswith("_ocr_c002"))

    def test_otsu_line_crops_binarizes_and_discards_duplicate_boxes(self):
        image = Image.new("L", (100, 60), 180)
        for x in range(10, 70):
            for y in range(10, 20):
                image.putpixel((x, y), 30)
        tsv = ("level\tleft\ttop\twidth\theight\n"
               "4\t10\t10\t60\t10\n"
               "4\t11\t10\t59\t10\n"
               "4\t10\t35\t60\t10\n")
        response = Mock(returncode=0, stdout=tsv.encode(), stderr=b"")
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response) as run:
            crops = otsu_line_crops(image, 300)
        self.assertEqual(len(crops), 2)
        with Image.open(io.BytesIO(run.call_args.kwargs["input"])) as processed:
            self.assertEqual({value for _, value in processed.getcolors()}, {0, 255})
        self.assertEqual({value for _, value in crops[0].getcolors()}, {0, 255})
        response.stdout = b"invalid\n"
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response):
            with self.assertRaisesRegex(ValueError, "invalid TSV"):
                otsu_line_crops(image, 300)

    def test_black_and_white_fallback_saves_and_excludes_page(self):
        document = pymupdf.open()
        for _ in range(10):
            document.new_page(width=200, height=100)
        document.save(self.pdfs / "long.pdf")
        document.close()
        original = [Image.new("L", (20, 10), 120)]
        binary = [Image.new("L", (20, 10), 0 if i % 2 else 255) for i in range(10)]
        runs = self.root / "fallback-runs"
        with patch("llm_data_generation.claude_batch.extract_lines", return_value=original), \
             patch("llm_data_generation.claude_batch.otsu_line_crops", return_value=binary) as fallback, \
             patch("llm_data_generation.claude_batch.tesseract_line_confidence", return_value=80.0):
            manifest = prepare_random_groups(self.pdfs, runs / "first", dpi=72, group_count=1)
            self.assertEqual(fallback.call_count, 1)
            with self.assertRaisesRegex(ValueError, "Could only find 0 new groups"):
                prepare_random_groups(self.pdfs, runs / "second", dpi=72, group_count=1)
            self.assertEqual(fallback.call_count, 1)
        lines = manifest["groups"][0]["lines"]
        self.assertEqual(len(lines), 10)
        self.assertTrue(all("_ocr_bw_c" in line["stem"] for line in lines))
        with Image.open(runs / "first" / lines[0]["path"]) as saved:
            self.assertEqual(saved.getpixel((0, 0)), 255)

    def test_otsu_line_crops_separates_overlapping_line_boxes(self):
        image = Image.new("L", (100, 60), 255)
        tsv = ("level\tleft\ttop\twidth\theight\n"
               "4\t10\t10\t60\t20\n"
               "4\t10\t25\t60\t20\n")
        response = Mock(returncode=0, stdout=tsv.encode(), stderr=b"")
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response):
            crops = otsu_line_crops(image, 300)
        self.assertEqual([crop.height for crop in crops], [21, 22])

    def test_fallback_after_seven_rejections_retains_originals_if_retry_fails(self):
        document = pymupdf.open()
        for _ in range(10):
            document.new_page(width=200, height=100)
        document.save(self.pdfs / "long.pdf")
        document.close()
        crops = [Image.new("L", (20, 10), index) for index in range(17)]
        with patch("llm_data_generation.claude_batch.extract_lines", return_value=crops), \
             patch("llm_data_generation.claude_batch.otsu_line_crops", return_value=[]) as fallback, \
             patch("llm_data_generation.claude_batch.tesseract_line_confidence",
                   side_effect=[39.0] * 7 + [80.0] * 10):
            groups = list(random_page_groups(self.pdfs, dpi=72, group_count=1))
        fallback.assert_called_once()
        self.assertEqual([line.image.getpixel((0, 0)) for line in groups[0].lines], list(range(7, 17)))
        self.assertTrue(groups[0].lines[0].stem.endswith("_ocr_c008"))

    def test_new_batches_and_dataset_exclude_existing_original_crops(self):
        document = pymupdf.open()
        for _ in range(10):
            document.new_page(width=200, height=100)
        document.save(self.pdfs / "long.pdf")
        document.close()
        (self.pdfs / "renamed.pdf").write_bytes((self.pdfs / "long.pdf").read_bytes())
        crops = [Image.new("L", (20, 10), index) for index in range(22)]
        runs = self.root / "runs"
        with patch("llm_data_generation.claude_batch.extract_lines", return_value=crops), \
             patch("llm_data_generation.claude_batch.tesseract_line_confidence", return_value=80.0):
            first = prepare_random_groups(self.pdfs, runs / "first", dpi=72, group_count=1, seed=42)
            Path(first["groups"][0]["source_pdf"]).unlink()
            second = prepare_random_groups(self.pdfs, runs / "second", dpi=72, group_count=1, seed=42)
            self.assertNotEqual(first["groups"][0]["source_pdf"], second["groups"][0]["source_pdf"])
            first_stems = [line["stem"] for line in first["groups"][0]["lines"]]
            second_stems = [line["stem"] for line in second["groups"][0]["lines"]]
            self.assertEqual([stem.rsplit("_", 1)[-1] for stem in first_stems],
                             [f"c{index:03d}" for index in range(1, 11)])
            self.assertEqual([stem.rsplit("_", 1)[-1] for stem in second_stems],
                             [f"c{index:03d}" for index in range(11, 21)])

            self.output.mkdir()
            (self.output / f"{first_stems[0]}.gt.txt").write_text("existing\n", encoding="utf-8")
            dataset_only = prepare_random_groups(
                self.pdfs, self.root / "other-runs" / "third", dpi=72, group_count=1,
                seed=42, output=self.output,
            )
            two_groups = prepare_random_groups(
                self.pdfs, self.root / "isolated" / "batch", dpi=72, group_count=2, seed=42,
            )
        dataset_stems = [line["stem"] for line in dataset_only["groups"][0]["lines"]]
        self.assertEqual([stem.rsplit("_", 1)[-1] for stem in dataset_stems],
                         [f"c{index:03d}" for index in range(2, 12)])
        group_lines = [{line["stem"] for line in group["lines"]} for group in two_groups["groups"]]
        self.assertEqual([len(lines) for lines in group_lines], [10, 10])
        self.assertTrue(group_lines[0].isdisjoint(group_lines[1]))

    def test_legacy_and_other_dpi_records_conservatively_exclude_the_page(self):
        document = pymupdf.open()
        for _ in range(11):
            document.new_page(width=200, height=100)
        pdf = self.pdfs / "long.pdf"
        document.save(pdf)
        document.close()
        pdf_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()[:12]
        crops = [Image.new("L", (20, 10), index) for index in range(10)]
        for suffix, old_dpi in [("ocr_g001_l001", 72), ("ocr_c001", 144)]:
            with self.subTest(suffix=suffix):
                root = self.root / suffix
                old_run = root / "old"
                old_run.mkdir(parents=True)
                stem = f"llm_long-{pdf_hash}-{old_dpi}dpi_p010_{suffix}"
                (old_run / "merged_batch.json").write_text(
                    json.dumps({"groups": [{"lines": [{"stem": stem}]}]}), encoding="utf-8"
                )
                with patch("llm_data_generation.claude_batch.extract_lines", return_value=crops), \
                     patch("llm_data_generation.claude_batch.tesseract_line_confidence", return_value=80.0):
                    manifest = prepare_random_groups(self.pdfs, root / "new", dpi=72, group_count=1, seed=42)
                self.assertEqual(manifest["groups"][0]["page_number"], 11)

    def test_duplicate_check_rejects_unidentifiable_or_incomplete_batches(self):
        runs = self.root / "runs"
        old_run = runs / "old"
        (old_run / "groups").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "no manifest"):
            prepare_random_groups(self.pdfs, runs / "new", group_count=1)
        (old_run / "merged_batch.json").write_text(
            json.dumps({"groups": [{"lines": [{"stem": "llm_unknown_p010_l001"}]}]}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Cannot identify PDF and page"):
            prepare_random_groups(self.pdfs, runs / "new", group_count=1)

    def test_not_enough_new_groups_leaves_run_available_for_retry(self):
        document = pymupdf.open()
        for _ in range(10):
            document.new_page(width=200, height=100)
        document.save(self.pdfs / "long.pdf")
        document.close()
        crops = [Image.new("L", (20, 10), index) for index in range(10)]
        run = self.root / "runs" / "new"
        with patch("llm_data_generation.claude_batch.extract_lines", return_value=crops), \
             patch("llm_data_generation.claude_batch.tesseract_line_confidence", return_value=80.0):
            with self.assertRaisesRegex(ValueError, "Could only find 1 new groups"):
                prepare_random_groups(self.pdfs, run, dpi=72, group_count=2, seed=42)
            self.assertEqual(list(run.iterdir()), [])
            manifest = prepare_random_groups(self.pdfs, run, dpi=72, group_count=1, seed=42)
        self.assertEqual(len(manifest["groups"]), 1)

    def test_tesseract_text_check_surfaces_errors(self):
        image = Image.new("L", (40, 20), 255)
        empty = Mock(returncode=0, stdout=b" \n", stderr=b"")
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=empty) as run:
            self.assertFalse(tesseract_has_text(image))
        self.assertEqual(run.call_args.args[0][-2:], ["--psm", "3"])
        failed = Mock(returncode=1, stdout=b"", stderr=b"Tamil model missing")
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "Tamil model missing"):
                tesseract_has_text(image)

    def test_tesseract_line_confidence_returns_weighted_tsv_score(self):
        image = Image.new("L", (40, 20), 255)
        header = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\t"
            "width\theight\tconf\ttext\n"
        )
        response = Mock(
            returncode=0,
            stdout=(header + "5\t1\t1\t1\t1\t1\t0\t0\t30\t20\t39.5\tTamil\n").encode(),
            stderr=b"",
        )
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response) as run:
            self.assertEqual(tesseract_line_confidence(image), 39.5)
        self.assertEqual(run.call_args.args[0][-3:], ["--psm", "3", "tsv"])

        response.stdout = (
            header
            + "5\t1\t1\t1\t1\t1\t0\t0\t30\t20\t80\tword one\n"
            + "5\t1\t1\t1\t2\t2\t0\t20\t30\t20\t80\tword two\n"
        ).encode()
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response):
            self.assertIsNone(tesseract_line_confidence(image))

        response.stdout = b"not tsv"
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response):
            with self.assertRaisesRegex(ValueError, "invalid TSV"):
                tesseract_line_confidence(image)

        response.returncode = 1
        response.stderr = b"Tamil model missing"
        with patch("llm_data_generation.claude_batch.subprocess.run", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "Tamil model missing"):
                tesseract_line_confidence(image)

    def test_submit_and_import_merged_group(self):
        lines = [Line(f"llm_book_p010_g001_l{index:03d}", Image.new("L", (4000, 100), 255))
                 for index in range(1, 11)]
        group_dir = self.run / "groups" / "llm_book_p010_g001_10lines"
        group_dir.mkdir(parents=True)
        line_dir = group_dir / "lines"
        line_dir.mkdir()
        line_items = []
        for index, line in enumerate(lines, 1):
            line_path = line_dir / f"{index:02d}_{line.stem}.png"
            line.image.save(line_path)
            line_items.append({
                "id": index,
                "stem": line.stem,
                "path": str(line_path.relative_to(self.run)),
                "sha256": hashlib.sha256(line_path.read_bytes()).hexdigest(),
            })
        merged = merge_line_images(lines)
        merged_path = group_dir / "llm_book_p010_g001_10lines.png"
        merged.save(merged_path)
        original_merged = merged_path.read_bytes()
        original_lines = [(self.run / item["path"]).read_bytes() for item in line_items]
        manifest = {
            "dpi": 300,
            "lines_per_group": 10,
            "numbered_lines": True,
            "seed": 42,
            "groups": [{
                "stem": "llm_book_p010_g001_10lines",
                "source_pdf": "book.pdf",
                "page_number": 10,
                "main_image": str(merged_path.relative_to(self.run)),
                "main_sha256": hashlib.sha256(merged_path.read_bytes()).hexdigest(),
                "lines": line_items,
            }],
        }
        (self.run / "merged_batch.json").write_text(json.dumps(manifest), encoding="utf-8")

        response = Mock()
        response.json.return_value = {"id": "msgbatch_test"}
        with patch("llm_data_generation.claude_batch.requests.post", return_value=response) as post:
            self.assertEqual(submit_merged_batch(self.run, "secret", "claude-test"), "msgbatch_test")
        submitted = json.loads(post.call_args.kwargs["data"])
        self.assertEqual(len(submitted["requests"]), 1)
        params = submitted["requests"][0]["params"]
        self.assertEqual(params["tools"][0]["name"], "record_transcription")
        self.assertEqual(params["tool_choice"], {"type": "tool", "name": "record_transcription"})
        encoded = params["messages"][0]["content"][0]["source"]["data"]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
            self.assertEqual(sent.width, 1568)
            self.assertAlmostEqual(sent.height / sent.width, merged.height / merged.width, delta=0.001)
        self.assertEqual(merged_path.read_bytes(), original_merged)
        self.assertIn("number on the left", params["messages"][0]["content"][1]["text"])
        self.assertEqual(json.loads((self.run / "merged_batch.json").read_text(encoding="utf-8"))["image_preprocessing"],
                         {"max_dimension": 1568, "padding": 0})

        payload = {"lines": [{"id": index, "text": f"line {index}"} for index in range(1, 11)]}
        (self.run / "merged_results.jsonl").write_text(
            json.dumps({"custom_id": "group_000001", "result": {"type": "succeeded", "message": {
                "stop_reason": "tool_use", "content": [{
                    "type": "tool_use", "id": "toolu_test",
                    "name": "record_transcription", "input": payload,
                }],
            }}}) + "\n",
            encoding="utf-8",
        )
        self.assertEqual(import_merged_results(self.run, self.output), (10, []))
        self.assertEqual(len(discover(self.output, include=("llm",))), 10)
        for item, original in zip(line_items, original_lines):
            self.assertEqual((self.output / f"{item['stem']}.png").read_bytes(), original)

        entries = [{"id": index, "text": f"line {index}"} for index in range(1, 11)]
        entries[1]["text"] = ""
        result = self.success("group_000001", json.dumps({"lines": entries}))
        (self.run / "merged_results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        partial_output = self.root / "partial"
        saved, errors = import_merged_results(self.run, partial_output)
        self.assertEqual(saved, 9)
        self.assertEqual(len(errors), 1)
        self.assertIn("line 2", errors[0])
        self.assertFalse((partial_output / f"{line_items[1]['stem']}.png").exists())
        self.assertEqual(len(discover(partial_output, include=("llm",))), 9)

        entries.pop(2)
        entries[2]["text"] = "\u0000"
        result = self.success("group_000001", json.dumps({"lines": entries}))
        (self.run / "merged_results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        saved, errors = import_merged_results(self.run, self.root / "partial-invalid")
        self.assertEqual(saved, 7)
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("line 3" in error for error in errors))
        self.assertTrue(any("line 4" in error for error in errors))

        entries.append({"id": 1, "text": "duplicate"})
        result = self.success("group_000001", json.dumps({"lines": entries}))
        (self.run / "merged_results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        saved, errors = import_merged_results(self.run, self.root / "duplicate-id")
        self.assertEqual(saved, 0)
        self.assertIn("duplicate", errors[0])

        entries = [{"id": index, "text": "" if index == 2 else f"line {index}"}
                   for index in range(1, 11)]
        result = self.success("group_000001", json.dumps({"lines": entries}))
        (self.run / "merged_results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        manifest_path = self.run / "merged_batch.json"
        submitted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        submitted_manifest.pop("numbered_lines")
        manifest_path.write_text(json.dumps(submitted_manifest), encoding="utf-8")
        saved, errors = import_merged_results(self.run, self.root / "legacy")
        self.assertEqual(saved, 0)
        self.assertIn("line 2", errors[0])

        entries[1]["text"] = "line 2"
        result = self.success("group_000001", json.dumps({"lines": entries}))
        (self.run / "merged_results.jsonl").write_text(json.dumps(result) + "\n", encoding="utf-8")
        submitted_manifest["groups"].append(submitted_manifest["groups"][0])
        manifest_path.write_text(json.dumps(submitted_manifest), encoding="utf-8")
        saved, errors = import_merged_results(self.run, self.root / "missing-group")
        self.assertEqual(saved, 10)
        self.assertEqual(errors, ["group_000002: missing batch result"])

        failure = {"custom_id": "group_000002", "result": {"type": "errored", "error": {"message": "failed"}}}
        (self.run / "merged_results.jsonl").write_text(
            json.dumps(result) + "\n" + json.dumps(failure) + "\n", encoding="utf-8"
        )
        saved, errors = import_merged_results(self.run, self.root / "failed-group")
        self.assertEqual(saved, 10)
        self.assertEqual(len(errors), 1)
        self.assertIn("group_000002", errors[0])


if __name__ == "__main__":
    unittest.main()
