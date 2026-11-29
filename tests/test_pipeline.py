from collections import Counter
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from data_generation import split_dataset as dataset, synthetic
from data_generation.common import PACKAGE_DIR
from train import common, evaluation, training

PROFILES = PACKAGE_DIR / "profiles.json"


def write_line(folder: Path, stem: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (80, 50), 255)
    for x, value in enumerate(common.digest(stem.encode())[:16].encode()):
        image.putpixel((x, 0), value)
    image.save(folder / f"{stem}.png")
    (folder / f"{stem}.gt.txt").write_text(text + "\n", encoding="utf-8")
    return folder / f"{stem}.gt.txt"


class MetricsTests(unittest.TestCase):
    def test_perfect_tamil(self):
        result = evaluation.metric_summary([("மாலை ணா றா", "மாலை ணா றா")])
        self.assertEqual(result["cer"], 0)
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["grapheme_accuracy"], 1)
        self.assertEqual(result["target_accuracy"]["nedil"]["reference"], 2)

    def test_missing_vowel_mark(self):
        result = evaluation.metric_summary([("ணா", "ண")])
        self.assertEqual(result["cer"], 0.5)
        self.assertEqual(result["grapheme_error_rate"], 1)
        self.assertEqual(result["target_accuracy"]["nedil"]["accuracy"], 0)

    def test_insertions_are_not_hidden(self):
        result = evaluation.metric_summary([("அ", "அ ஆ இ")])
        self.assertGreater(result["cer"], 1)
        self.assertEqual(result["character_accuracy"], 0)

    def test_empty_prediction_is_failure(self):
        result = evaluation.metric_summary([("மாலை", "")])
        self.assertEqual(result["cer"], 1)
        self.assertEqual(result["wer"], 1)

    def test_alignment_counts_insert_delete_substitute(self):
        self.assertEqual(evaluation.alignment(list("abc"), list("adc"))[0], 1)
        self.assertEqual(evaluation.alignment([], list("abc"))[0], 3)
        self.assertEqual(evaluation.alignment(list("abc"), [])[0], 3)

    def test_normalization_and_controls(self):
        self.assertEqual(common.normalized(" கொ \n"), "கொ")
        self.assertEqual(common.normalized("கொ"), "கொ")
        self.assertEqual(common.normalized("கொ\u200c"), "கொ")
        for text in ("", "a\nb", "a\tb", "a\u200bb"):
            with self.assertRaises(ValueError):
                common.normalized(text)

    def test_line_boxes(self):
        box = training.line_box("ணா றா", 300, 80)
        self.assertTrue(box.endswith("\t 0 0 300 80 0\n"))
        self.assertIn("ண 0 0 300 80 0\n", box)
        self.assertIn("ா 0 0 300 80 0\n", box)

    def test_starter_diagnostics_cover_old_new_mapping_examples(self):
        mappings = "ணா றா னா ணை லை ளை னை ணொ றொ னொ ணோ றோ னோ".split()
        starter = synthetic.starter_corpus()
        self.assertTrue(set(common.DIAGNOSTICS).issubset(starter))
        for text, split in zip(common.DIAGNOSTICS, common.SPLITS):
            with self.subTest(split=split):
                self.assertTrue(set(mappings).issubset(text.rstrip(".").split()))

    def test_tool_stderr_does_not_become_prediction(self):
        with patch("train.common.subprocess.run", return_value=subprocess.CompletedProcess(
                ["ocr"], 0, stdout="மாலை\n", stderr="warning\n")):
            self.assertEqual(common.run_tool(["ocr"]), "மாலை\n")

    def test_tool_failure_is_explicit(self):
        with patch("train.common.subprocess.run", return_value=subprocess.CompletedProcess(
                ["ocr"], 1, stdout="", stderr="bad model")):
            with self.assertRaisesRegex(RuntimeError, "bad model"):
                common.run_tool(["ocr"])


class DatasetTests(unittest.TestCase):
    def sample(self, root, identifier, text, split, source):
        image = root / (identifier + ".png")
        gt = root / (identifier + ".gt.txt")
        pixels = Image.new("L", (80, 50), 255)
        pixels.putpixel((10, 10), sum(identifier.encode()) % 255)
        pixels.save(image)
        gt.write_text(text + "\n", encoding="utf-8")
        return dataset.Sample(identifier, image.name, gt.name, split, source, "real", "real", "real",
                          common.digest(text.encode()), common.digest(image.read_bytes()))

    def test_text_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = self.sample(root, "a", "மாலை", "train", "book1")
            b = self.sample(root, "b", "மாலை", "test", "book2")
            dataset.save_manifest(root, [a, b])
            with self.assertRaisesRegex(ValueError, "leakage"):
                dataset.load_manifest(root)

    def test_changed_gt_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = self.sample(root, "a", "மாலை", "train", "book1")
            dataset.save_manifest(root, [a])
            (root / a.gt).write_text("காலை", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Transcription changed"):
                dataset.load_manifest(root)

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = self.sample(root, "a", "மாலை", "train", "book1")
            dataset.save_manifest(root, [replace(a, image="..\\outside.png")])
            with self.assertRaisesRegex(ValueError, "out-of-dataset"):
                dataset.load_manifest(root)

    def test_source_leakage_rejected_even_with_different_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = self.sample(root, "a", "மாலை", "train", "book1")
            b = self.sample(root, "b", "காலை", "test", "book1")
            dataset.save_manifest(root, [a, b])
            with self.assertRaisesRegex(ValueError, "leakage"):
                dataset.load_manifest(root)

    def test_identical_image_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = self.sample(root, "a", "மாலை", "train", "book1")
            b = self.sample(root, "b", "காலை", "test", "book2")
            (root / b.image).write_bytes((root / a.image).read_bytes())
            b = replace(b, image_sha256=a.image_sha256)
            dataset.save_manifest(root, [a, b])
            with self.assertRaisesRegex(ValueError, "leakage"):
                dataset.load_manifest(root)


class SplitDatasetTests(unittest.TestCase):
    @staticmethod
    def synthetic_stem(text: str, profile: str, variant: int) -> str:
        return f"s_{common.digest(text.encode())[:16]}_{profile}_{variant}"

    def make_data(self, root: Path, count: int = 40) -> Path:
        data = root / "data"
        for i in range(count):
            text = f"மாலை {i}"
            for profile in ("modern_sans", "korkai_historical"):
                write_line(data, self.synthetic_stem(text, profile, 0), text)
        for page in range(1, 11):
            for line in (1, 2):
                write_line(data, dataset.label_stem("book1", page, line), f"காலை {page} {line}")
        return data

    def test_text_and_page_groups_share_a_split_and_growth_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self.make_data(Path(directory))
            lines = dataset.discover(data, profiles_path=PROFILES)
            first = dataset.assign_splits(lines, 0.1, 0.1, 42)
            self.assertEqual(first, dataset.assign_splits(list(reversed(lines)), 0.1, 0.1, 42))
            for i in range(40):
                text = f"மாலை {i}"
                self.assertEqual(first[self.synthetic_stem(text, "modern_sans", 0)],
                                 first[self.synthetic_stem(text, "korkai_historical", 0)])
            for page in range(1, 11):
                self.assertEqual(first[dataset.label_stem("book1", page, 1)],
                                 first[dataset.label_stem("book1", page, 2)])
            write_line(data, dataset.label_stem("book2", 1, 1), "புதிய வரி")
            grown = dataset.assign_splits(dataset.discover(data), 0.1, 0.1, 42)
            self.assertEqual({k: v for k, v in grown.items() if k in first}, first)

    def test_shared_text_links_synthetic_and_labelled_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self.make_data(Path(directory))
            write_line(data, dataset.label_stem("book9", 1, 1), "மாலை 3")
            assignments = dataset.assign_splits(dataset.discover(data), 0.1, 0.1, 42)
            self.assertEqual(assignments[dataset.label_stem("book9", 1, 1)],
                             assignments[self.synthetic_stem("மாலை 3", "modern_sans", 0)])

    def test_diagnostics_pinned_to_each_split(self):
        with tempfile.TemporaryDirectory() as directory:
            data = self.make_data(Path(directory))
            for i, text in enumerate(common.DIAGNOSTICS):
                write_line(data, self.synthetic_stem(text, "modern_sans", 0), text)
            assignments = dataset.assign_splits(dataset.discover(data), 0.1, 0.1, 7)
            for text, split in zip(common.DIAGNOSTICS, common.SPLITS):
                self.assertEqual(assignments[self.synthetic_stem(text, "modern_sans", 0)], split)

    def test_split_dataset_writes_training_format(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            write_line(data, "unprefixed", "தனி வரி")
            output = root / "dataset"
            samples = dataset.split_dataset(data, output, profiles_path=PROFILES)
            self.assertEqual(samples, dataset.load_manifest(output))
            self.assertEqual(len(samples), 100)
            self.assertEqual({s.kind for s in samples}, {"synthetic", "real"})
            self.assertEqual({s.split for s in samples}, set(common.SPLITS))
            historical = next(s for s in samples if s.profile == "korkai_historical")
            self.assertEqual(historical.category, "historical")
            self.assertFalse(any(s.sample_id == "unprefixed" for s in samples))
            self.assertEqual(Counter(s.kind for s in dataset.split_dataset(
                data, root / "only", include=("labelled",), val_ratio=0.3, test_ratio=0.3)), {"real": 20})
            with self.assertRaisesRegex(ValueError, "nonempty"):
                dataset.split_dataset(data, output)
            self.assertEqual(len(dataset.split_dataset(data, output, overwrite=True)), 100)

    def test_import_labels_prefixes_and_protects_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            incoming = root / "incoming"
            write_line(incoming, "p001_l001", " மாலை ")
            data = root / "data"
            self.assertEqual(dataset.import_labels(incoming, data, "book2"), 1)
            self.assertEqual((data / "l_book2_p001_l001.gt.txt").read_text(encoding="utf-8"), "மாலை\n")
            self.assertTrue((data / "l_book2_p001_l001.png").is_file())
            self.assertEqual(dataset.parse_label_stem("l_book2_p001_l001"), ("book2", "book2_p001"))
            with self.assertRaisesRegex(ValueError, "already exists"):
                dataset.import_labels(incoming, data, "book2")
            with self.assertRaisesRegex(ValueError, "Invalid source"):
                dataset.import_labels(incoming, data, "bad_source")


@unittest.skipUnless((common.ROOT / "assets" / "fonts" / "Korkai-Regular.ttf").is_file(),
                     "Run setup to enable real font tests")
class ShapingTests(unittest.TestCase):
    def test_historical_features_really_change_nedil_and_ai(self):
        profiles = synthetic.load_profiles(PROFILES)
        old = next(p for p in profiles if p.name == "korkai_historical")
        modern = next(p for p in profiles if p.name == "korkai_modern")
        for text in ("ணா", "றா", "னா", "லை", "ளை", "ணை", "னை"):
            with self.subTest(text=text):
                self.assertGreater(synthetic.pixel_changes(synthetic.render(text, old), synthetic.render(text, modern)), 0)

    def test_false_historical_profile_rejected(self):
        profile = synthetic.Profile("false_history", common.ROOT / "assets/fonts/NotoSerifTamil.ttf", ("ss01",), "historical")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "absent from GSUB"):
                synthetic.verify_profiles([profile], Path(directory), ["மாலை"])

    def test_generation_is_repeatable_and_keeps_labelled_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "a", root / "b"
            label = write_line(first, dataset.label_stem("book1", 1, 1), "மாலை")
            for out in (first, second):
                self.assertEqual(synthetic.generate(out, None, PROFILES, 10, 2, 42), 120)
            names = sorted(p.name for p in synthetic.synthetic_files(first))
            self.assertEqual(names, sorted(p.name for p in synthetic.synthetic_files(second)))
            self.assertTrue(all(n.startswith("s_") for n in names))
            for name in names:
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            self.assertTrue((first / "meta" / "synthetic.json").is_file())
            with self.assertRaisesRegex(ValueError, "overwrite"):
                synthetic.generate(first, None, PROFILES, 10, 1, 42)
            self.assertEqual(synthetic.generate(first, None, PROFILES, 10, 1, 42, overwrite=True), 60)
            self.assertEqual(len(list(first.glob("s_*.gt.txt"))), 60)
            self.assertTrue(label.is_file())


class EvaluateSavesAccuracyTests(unittest.TestCase):
    def test_accuracy_written_to_release_folder(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            helper = DatasetTests()
            sample = helper.sample(data, "a", "மாலை ணா", "test", "book1")
            dataset.save_manifest(data, [sample])
            base, model = root / "base.traineddata", root / "new.traineddata"
            base.write_bytes(b"base")
            model.write_bytes(b"model")
            with patch("train.evaluation.tool", return_value="tesseract"), \
                    patch("train.evaluation.run_tool", return_value="மாலை ணா\n"):
                evaluation.evaluate(data, base, model, root / "out", release_dir=root / "models" / "v9")
            saved = json.loads((root / "models" / "v9" / "accuracy.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["split"], "test")
            self.assertEqual(saved["models"]["finetuned"]["character_accuracy"], 1)
            self.assertTrue((root / "models" / "v9" / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
