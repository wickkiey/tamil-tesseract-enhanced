from collections import Counter
from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from data_generation import cli as data_cli, split_dataset as dataset, synthetic
from data_generation.common import Config, PACKAGE_DIR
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


class CheckpointPruneTests(unittest.TestCase):
    def test_keeps_best_five_renamed_by_rank_and_deletes_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            ranked = []
            for rank in range(7):
                path = output / f"m_{rank}.checkpoint"
                path.write_text(str(rank))
                ranked.append((float(rank), path))
            kept = training.keep_best_checkpoints(ranked, output, "m")
            self.assertEqual([score for score, _ in kept], [0.0, 1.0, 2.0, 3.0, 4.0])
            self.assertEqual((output / "m_checkpoint").read_text(), "0")
            self.assertEqual([p.name for _, p in kept],
                             ["m_checkpoint", "m_1", "m_2", "m_3", "m_4"])
            self.assertEqual(sorted(p.name for p in output.iterdir()),
                             sorted(p.name for _, p in kept))


class CharsetCleaningTests(unittest.TestCase):
    def test_normalizes_punctuation_skips_unsupported_and_preserves_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = DatasetTests()
            normalized_sample = helper.sample(root, "a", "அ—ஆ", "train", "page1")
            skipped_sample = helper.sample(root, "b", "அௌ", "train", "page2")
            test_sample = helper.sample(root, "c", "ஆ—அ", "test", "page3")
            supported = set("அஆ- ")
            labels, changes = training.prepare_labels(root, [normalized_sample, skipped_sample, test_sample], supported)
            self.assertEqual(labels, {"a": "அ-ஆ"})
            self.assertEqual(changes, [
                {"sample_id": "a", "split": "train", "action": "normalized", "replacements": {"—": "-"}},
                {"sample_id": "b", "split": "train", "action": "skipped", "unsupported": ["ௌ"]},
            ])
            self.assertEqual((root / normalized_sample.gt).read_text(encoding="utf-8"), "அ—ஆ\n")
            self.assertEqual((root / test_sample.gt).read_text(encoding="utf-8"), "ஆ—அ\n")

    def test_skips_when_replacement_is_not_in_charset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = DatasetTests().sample(root, "a", "அ—ஆ", "val", "page1")
            labels, changes = training.prepare_labels(root, [sample], set("அஆ "))
            self.assertEqual(labels, {})
            self.assertEqual(changes[0]["unsupported"], ["—"])

    def test_rejects_leakage_created_by_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = DatasetTests()
            train_sample = helper.sample(root, "a", "அ—ஆ", "train", "page1")
            test_sample = helper.sample(root, "b", "அ-ஆ", "test", "page2")
            with self.assertRaisesRegex(ValueError, "text leakage"):
                training.prepare_labels(root, [train_sample, test_sample], set("அஆ- "))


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

    def split_config(self, root: Path, data: Path, llm: Path) -> Config:
        return Config({
            "paths": {"data_dir": str(data), "llm_data_dir": str(llm), "profiles": str(PROFILES)},
            "split": {"output": str(root / "dataset"), "val_ratio": 0.1, "test_ratio": 0.15,
                      "seed": 42, "include": ["synthetic", "labelled", "llm"]},
        }, root / "config.toml")

    def test_split_reads_separated_sources_without_modifying_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            synthetic_dir = data / "synthetic"
            labelled_dir = data / "labelled"
            synthetic_dir.mkdir()
            labelled_dir.mkdir()
            for path in data.iterdir():
                if path.is_file():
                    path.rename((synthetic_dir if path.name.startswith("s_") else labelled_dir) / path.name)
            llm = data / "llm"
            write_line(llm, "llm_book1_p001_l099", "மாலை 3")
            cfg = self.split_config(root, data, llm)
            output, samples = data_cli.split_with_config(cfg, output=root / "combined")
            self.assertEqual(len(samples), 101)
            by_id = {sample.sample_id: sample for sample in samples}
            self.assertEqual(by_id["llm_book1_p001_l099"].split,
                             by_id[dataset.label_stem("book1", 1, 1)].split)
            self.assertTrue((llm / "llm_book1_p001_l099.gt.txt").is_file())
            metadata = json.loads((output / "split.json").read_text(encoding="utf-8"))
            self.assertEqual({kind: sum(counts.values()) for kind, counts in metadata["by_kind"].items()},
                             {"synthetic": 80, "labelled": 20, "llm": 1})

    def test_approved_llm_pair_joins_labelled_split(self):
        from llm_data_generation import review

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            llm = data / "llm"
            stem = "llm_book1_p001_l099"
            write_line(llm, stem, "original")
            write_line(llm, "llm_book1_p002_l099", "unreviewed")
            item = next(item for item in review.pending_items(llm) if item.stem == stem)
            review.review_batch(llm, data / "labelled", data / "rejected", [item],
                                {stem: "corrected"}, set())
            cfg = self.split_config(root, data, llm)
            cfg.data["split"]["include"] = ["synthetic", "labelled"]
            _, samples = data_cli.split_with_config(cfg, output=root / "reviewed")
            by_id = {sample.sample_id: sample for sample in samples}
            self.assertIn("l_book1_p001_l099", by_id)
            self.assertNotIn("llm_book1_p002_l099", by_id)
            self.assertEqual(by_id["l_book1_p001_l099"].split,
                             by_id[dataset.label_stem("book1", 1, 1)].split)

    def test_synthetic_default_and_explicit_output_folders(self):
        cfg = Config.load()
        with patch.object(data_cli, "generate") as generate:
            self.assertEqual(data_cli.main(["synthetic"]), 0)
            self.assertEqual(generate.call_args.args[0], cfg.path("paths", "data_dir") / "synthetic")
            self.assertEqual(data_cli.main(["synthetic", "--data", "custom"]), 0)
            self.assertEqual(generate.call_args.args[0], cfg.path("paths", "data_dir", "custom"))

    def test_cli_combines_llm_folder_with_primary_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            llm = root / "claude"
            for page in range(1, 11):
                write_line(llm, f"llm_book1_p{page:03d}_l099",
                           "மாலை 3" if page == 1 else f"LLM page {page}")
            duplicate = "llm_book2_p001_l001"
            write_line(data, duplicate, "duplicate")
            write_line(llm, duplicate, "duplicate")
            cfg = self.split_config(root, data, llm)
            with patch.object(data_cli.Config, "load", return_value=cfg):
                self.assertEqual(data_cli.main(["split", "--output", str(root / "combined"),
                                                "--test-ratio", "0.15"]), 0)
            output = root / "combined"
            samples = dataset.load_manifest(output)
            self.assertEqual(len(samples), 111)
            by_id = {sample.sample_id: sample for sample in samples}
            self.assertEqual(by_id["llm_book1_p001_l099"].kind, "real")
            self.assertEqual(by_id["llm_book1_p001_l099"].split,
                             by_id[self.synthetic_stem("மாலை 3", "modern_sans", 0)].split)
            self.assertEqual(by_id["llm_book1_p001_l099"].split,
                             by_id[dataset.label_stem("book1", 1, 1)].split)
            metadata = json.loads((output / "split.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(metadata["by_kind"]["llm"].values()), 11)
            self.assertEqual(metadata["llm_data_dir"], str(llm.resolve()))

    def test_llm_conflicts_are_rejected_before_output_is_modified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            llm = root / "claude"
            stem = "llm_book1_p001_l001"
            write_line(data, stem, "original")
            write_line(llm, stem, "different")
            output = root / "dataset"
            output.mkdir()
            (output / "manifest.json").write_text("existing", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                dataset.split_dataset(data, output, include=("synthetic", "labelled", "llm"),
                                      overwrite=True, llm_data_dir=llm)
            self.assertEqual((output / "manifest.json").read_text(encoding="utf-8"), "existing")

    def test_llm_folder_overrides_and_missing_folder_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            llm = root / "missing"
            cfg = self.split_config(root, data, llm)
            warning = io.StringIO()
            with redirect_stderr(warning):
                _, samples = data_cli.split_with_config(cfg, output=root / "default")
            self.assertEqual(len(samples), 100)
            self.assertIn("LLM data folder not found", warning.getvalue())
            with self.assertRaises(FileNotFoundError):
                data_cli.split_with_config(cfg, output=root / "explicit", llm_data=llm)
            with self.assertRaisesRegex(ValueError, "requires llm"):
                data_cli.split_with_config(cfg, output=root / "excluded", include=["synthetic"],
                                           llm_data=llm)
            _, samples = data_cli.split_with_config(cfg, output=root / "override", data=data)
            self.assertEqual(len(samples), 100)

    def test_output_must_not_contain_input_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = self.make_data(root)
            with self.assertRaisesRegex(ValueError, "cannot contain an input folder"):
                dataset.split_dataset(data, root)
            self.assertTrue(data.is_dir())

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
