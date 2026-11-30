import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pymupdf
from PIL import Image

from data_generation import split_dataset
from llm_data_generation.generate import Line, generate_dataset, pdf_lines, transcribe


def response(text, *, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def responding_client():
    client = Mock()

    def create(**kwargs):
        content = kwargs["messages"][0]["content"]
        ids = [block["text"].removeprefix("Image ID: ") for block in content[1:]
               if block["type"] == "text"]
        return response(json.dumps({"lines": [{"id": name, "text": f"word {i}"} for i, name in enumerate(ids)]}))

    client.chat.completions.create.side_effect = create
    return client


class LlmGenerationTests(unittest.TestCase):
    def test_batch_request_maps_out_of_order_ids_and_reports_usage(self):
        lines = [Line("llm_book_p001_l001", Image.new("L", (20, 10))),
                 Line("llm_book_p001_l002", Image.new("L", (20, 10)))]
        client = Mock()
        client.chat.completions.create.return_value = response(json.dumps({"lines": [
            {"id": lines[1].stem, "text": "second"},
            {"id": lines[0].stem, "text": "first"},
        ]}))
        with patch("builtins.print") as log:
            result = transcribe(client, "vision", lines)
        self.assertEqual(result, {lines[0].stem: "first", lines[1].stem: "second"})
        content = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(sum(block["type"] == "image_url" for block in content), 2)
        log.assert_any_call("Input tokens: 10; output tokens: 5")

    def test_bad_batches_are_rejected(self):
        lines = [Line("llm_book_p001_l001", Image.new("L", (20, 10))),
                 Line("llm_book_p001_l002", Image.new("L", (20, 10)))]
        cases = [
            ("not json", "stop"),
            (json.dumps({"lines": [{"id": lines[0].stem, "text": "one"}]}), "stop"),
            (json.dumps({"lines": [{"id": lines[0].stem, "text": "one"},
                                   {"id": lines[0].stem, "text": "two"}]}), "stop"),
            (json.dumps({"lines": [{"id": lines[0].stem, "text": ""},
                                   {"id": lines[1].stem, "text": "two"}]}), "stop"),
            ("{}", "length"),
        ]
        client = Mock()
        for raw, reason in cases:
            with self.subTest(raw=raw, reason=reason):
                client.chat.completions.create.return_value = response(raw, finish_reason=reason)
                with self.assertRaises(ValueError):
                    transcribe(client, "vision", lines)

    def test_pdf_to_dataset_batches_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_folder = root / "pdfs"
            pdf_folder.mkdir()
            document = pymupdf.open()
            for _ in range(2):
                page = document.new_page(width=200, height=100)
                page.insert_text((10, 30), "First line", fontsize=18)
                page.insert_text((10, 70), "Second line", fontsize=18)
            document.save(pdf_folder / "book.pdf")
            document.close()
            lines = list(pdf_lines(pdf_folder, dpi=72))
            self.assertEqual(len(lines), 4)
            output = root / "llm_dataset"
            client = responding_client()
            generate_dataset(client, "vision", pdf_folder, output, batch_size=3, dpi=72)
            self.assertEqual(client.chat.completions.create.call_count, 2)
            self.assertEqual(len(list(output.glob("llm_*.gt.txt"))), 4)
            discovered = split_dataset.discover(output, include=("llm",))
            self.assertEqual(len(discovered), 4)
            assignments = split_dataset.assign_splits(discovered, 0.1, 0.1, 42)
            self.assertEqual(assignments[lines[0].stem], assignments[lines[1].stem])
            generate_dataset(client, "vision", pdf_folder, output, batch_size=3, dpi=72)
            self.assertEqual(client.chat.completions.create.call_count, 2)
            (output / f"{lines[0].stem}.gt.txt").unlink()
            with self.assertRaisesRegex(FileExistsError, "Incomplete pair"):
                generate_dataset(client, "vision", pdf_folder, output, batch_size=3, dpi=72)

    def test_invalid_response_saves_no_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = Mock()
            client.chat.completions.create.return_value = response("{}")
            lines = [Line("llm_book_p001_l001", Image.new("L", (20, 10)))]
            with patch("llm_data_generation.generate.pdf_lines", return_value=iter(lines)):
                with self.assertRaises(ValueError):
                    generate_dataset(client, "vision", root, root / "output")
            self.assertFalse((root / "output").exists())

    def test_start_page_applies_to_every_pdf_and_preserves_page_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_folder = root / "pdfs"
            pdf_folder.mkdir()
            for name in ("first.pdf", "second.pdf"):
                document = pymupdf.open()
                for page_number in range(1, 4):
                    page = document.new_page(width=200, height=100)
                    page.insert_text((10, 30), f"Page {page_number}", fontsize=18)
                document.save(pdf_folder / name)
                document.close()
            lines = list(pdf_lines(pdf_folder, dpi=72, start_page=2))
            self.assertEqual(len(lines), 4)
            self.assertTrue(all("_p002_" in line.stem or "_p003_" in line.stem for line in lines))
            output = root / "output"
            generate_dataset(responding_client(), "vision", pdf_folder, output, dpi=72, start_page=2)
            self.assertEqual(len(list(output.glob("*_p002_*.gt.txt"))), 2)
            self.assertEqual(len(list(output.glob("*_p003_*.gt.txt"))), 2)
            self.assertFalse(list(output.glob("*_p001_*.gt.txt")))
            for invalid in (0, -1, 1.5):
                with self.subTest(start_page=invalid):
                    with self.assertRaisesRegex(ValueError, "start_page"):
                        list(pdf_lines(pdf_folder, start_page=invalid))
            with patch("builtins.print") as log:
                self.assertEqual(list(pdf_lines(pdf_folder, start_page=4)), [])
                self.assertEqual(sum("out of range" in str(call) for call in log.call_args_list), 2)

    def test_llm_pairs_split_by_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "llm_dataset"
            data.mkdir()
            for page in range(1, 31):
                for line in (1, 2):
                    stem = f"llm_book_p{page:03d}_l{line:03d}"
                    Image.new("L", (20, 10), page).save(data / f"{stem}.png")
                    (data / f"{stem}.gt.txt").write_text(f"page {page} line {line}\n", encoding="utf-8")
            samples = split_dataset.split_dataset(data, root / "split", include=("llm",))
            self.assertEqual(len(samples), 60)
            self.assertEqual(split_dataset.discover(data), [])
            self.assertEqual({sample.kind for sample in samples}, {"real"})
            by_id = {sample.sample_id: sample.split for sample in samples}
            for page in range(1, 31):
                self.assertEqual(by_id[f"llm_book_p{page:03d}_l001"], by_id[f"llm_book_p{page:03d}_l002"])
            self.assertEqual(split_dataset.load_manifest(root / "split"), samples)


if __name__ == "__main__":
    unittest.main()
