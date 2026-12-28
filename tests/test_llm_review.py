from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from data_generation.common import Config
from data_generation.split_dataset import Sample, save_manifest
from llm_data_generation import review
from train import training


def make_pair(folder: Path, index: int, text: str = "மாலை") -> str:
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"llm_book_p001_l{index:03d}"
    Image.new("L", (20, 10), index).save(folder / f"{stem}.png")
    (folder / f"{stem}.gt.txt").write_text(text + "\n", encoding="utf-8")
    return stem


class ReviewTests(unittest.TestCase):
    def test_approval_and_rejection_persist_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, labelled, rejected = root / "llm", root / "labelled", root / "rejected"
            first = make_pair(pending, 1)
            second = make_pair(pending, 2)
            third = make_pair(pending, 3)
            items = review.pending_items(pending)
            result = review.review_batch(pending, labelled, rejected, items[:2],
                                         {first: "காலை", second: ""}, {second})
            self.assertEqual(result, (1, 1))
            self.assertEqual((labelled / "l_book_p001_l001.gt.txt").read_text(encoding="utf-8"), "காலை\n")
            self.assertTrue((labelled / "l_book_p001_l001.png").is_file())
            self.assertEqual((rejected / f"{second}.gt.txt").read_text(encoding="utf-8"), "மாலை\n")
            self.assertFalse((pending / f"{first}.png").exists())
            self.assertEqual([item.stem for item in review.pending_items(pending)], [third])
            self.assertEqual(review.review_counts(pending), (1, 1))
            self.assertEqual(review.review_page_counts(pending, review.pending_items(pending)),
                             {"book_p001": {"pending": 1, "approved": 1, "rejected": 1}})
            self.assertEqual(review.read_review_record(pending, first)["action"], "approved")

    def test_batch_preflight_rejects_stale_or_conflicting_input_without_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, labelled, rejected = root / "llm", root / "labelled", root / "rejected"
            first, second = make_pair(pending, 1), make_pair(pending, 2)
            items = review.pending_items(pending)
            (pending / f"{second}.gt.txt").write_text("changed\n", encoding="utf-8")
            edits = {first: "one", second: "two"}
            with self.assertRaisesRegex(ValueError, "changed"):
                review.review_batch(pending, labelled, rejected, items, edits, set())
            self.assertTrue((pending / f"{first}.png").is_file())
            self.assertFalse(labelled.exists())
            items = review.pending_items(pending)
            labelled.mkdir()
            (labelled / "l_book_p001_l002.tif").write_bytes(b"existing")
            with self.assertRaisesRegex(FileExistsError, "destination"):
                review.review_batch(pending, labelled, rejected, items, edits, set())
            self.assertTrue((pending / f"{first}.png").is_file())
            self.assertFalse((labelled / "l_book_p001_l001.png").exists())

    def test_write_failure_keeps_original_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, labelled, rejected = root / "llm", root / "labelled", root / "rejected"
            stem = make_pair(pending, 1)
            item = review.pending_items(pending)[0]
            original_open = Path.open

            def failing_open(path, *args, **kwargs):
                if path == labelled / "l_book_p001_l001.gt.txt":
                    raise OSError("disk error")
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", failing_open):
                with self.assertRaisesRegex(OSError, "disk error"):
                    review.review_batch(pending, labelled, rejected, [item], {stem: "corrected"}, set())
            self.assertTrue(item.image.is_file())
            self.assertTrue(item.text.is_file())
            self.assertFalse((labelled / "l_book_p001_l001.png").exists())
            self.assertIsNone(review.read_review_record(pending, stem))

    def test_default_split_excludes_unreviewed_and_old_splits_cannot_train(self):
        self.assertEqual(Config.load().get("split", "include"), ["synthetic", "labelled"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stem = make_pair(root, 1)
            image, gt = root / f"{stem}.png", root / f"{stem}.gt.txt"
            from data_generation.common import digest
            sample = Sample(stem, image.name, gt.name, "train", "page", "real", "real", "real",
                            digest("மாலை".encode()), digest(image.read_bytes()))
            save_manifest(root, [sample])
            with self.assertRaisesRegex(ValueError, "unreviewed llm_"):
                training.train(root, root / "model", root / "base", "model", 1, 0.001)
            self.assertFalse((root / "model").exists())

    def test_app_approves_ten_and_loads_next_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, labelled, rejected = root / "llm", root / "labelled", root / "rejected"
            stems = [make_pair(pending, index) for index in range(1, 12)]
            script = Path(__file__).resolve().parents[1] / "llm_data_generation" / "review_app.py"
            with patch.object(review, "review_paths", return_value=(pending, labelled, rejected)):
                app = AppTest.from_file(str(script)).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.text_area), 10)
                app.text_area(key=f"text_{stems[0]}").set_value("காலை")
                app.checkbox(key=f"delete_{stems[1]}").check()
                app.button(key="FormSubmitter:review_batch-Approve batch and load next").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.text_area), 1)
                self.assertEqual(app.text_area[0].key, f"text_{stems[10]}")
            self.assertEqual(review.review_counts(pending), (9, 1))
            self.assertEqual((labelled / "l_book_p001_l001.gt.txt").read_text(encoding="utf-8"), "காலை\n")

    def test_reload_discards_unsaved_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending, labelled, rejected = root / "llm", root / "labelled", root / "rejected"
            stem = make_pair(pending, 1)
            script = Path(__file__).resolve().parents[1] / "llm_data_generation" / "review_app.py"
            with patch.object(review, "review_paths", return_value=(pending, labelled, rejected)):
                app = AppTest.from_file(str(script)).run()
                app.text_area(key=f"text_{stem}").set_value("unsaved")
                next(button for button in app.button if button.label == "Reload batch (discard unsaved edits)").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.text_area[0].value, "மாலை")
                self.assertEqual(len(review.pending_items(pending)), 1)


if __name__ == "__main__":
    unittest.main()
