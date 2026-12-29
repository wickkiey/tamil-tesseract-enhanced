import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from train import improve
from train.common import Config, write_json


class ImprovementHelpersTests(unittest.TestCase):
    def test_label_pairs_and_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "l_a.gt.txt").write_text("மாலை\n", encoding="utf-8")
            (root / "l_a.png").write_bytes(b"image")
            (root / "s_x.gt.txt").write_text("ணா\n", encoding="utf-8")
            (root / "s_x.png").write_bytes(b"synthetic")
            pairs = improve.label_pairs(root)
            self.assertEqual(list(pairs), ["l_a"])
            self.assertFalse(improve.changed_labels(pairs, {"l_a": pairs["l_a"].fingerprint}))
            (root / "l_a.gt.txt").write_text("காலை\n", encoding="utf-8")
            edited = improve.label_pairs(root)
            self.assertEqual(improve.changed_labels(edited, {"l_a": pairs["l_a"].fingerprint}), {"l_a"})
            (root / "l_b.gt.txt").write_text("ணா\n", encoding="utf-8")
            (root / "l_b.png").write_bytes(b"image")
            added = improve.label_pairs(root)
            self.assertEqual(improve.changed_labels(added, {"l_a": edited["l_a"].fingerprint}), {"l_b"})

    def test_next_iteration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(improve.next_iteration(root), 1)
            (root / "iter-003").mkdir()
            (root / "iter-001").mkdir()
            (root / "notes.txt").write_text("x")
            self.assertEqual(improve.next_iteration(root), 4)

    def test_comparison(self):
        report = {"models": {
            "baseline": {"overall": {"cer": 0.2, "character_accuracy": 0.8}},
            "finetuned": {"overall": {"cer": 0.1, "character_accuracy": 0.9}},
        }}
        result = improve.comparison(report, 0.0)
        self.assertAlmostEqual(result["delta"], 0.1)
        self.assertTrue(result["improved"])
        self.assertFalse(improve.comparison(report, 0.2)["improved"])
        missing = {"models": {"baseline": {"overall": {}}, "finetuned": {"overall": {}}}}
        self.assertIsNone(improve.comparison(missing, 0.0)["improved"])


class ImproveLoopTests(unittest.TestCase):
    def test_default_watches_labelled_folder_and_uses_all_configured_sources(self):
        cfg = Config.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            labelled = data / "labelled"
            labelled.mkdir(parents=True)
            (labelled / "l_book1_p001_l001.gt.txt").write_text("மாலை\n", encoding="utf-8")
            (labelled / "l_book1_p001_l001.png").write_bytes(b"image")
            data_cfg = improve.DataConfig({"paths": {"data_dir": str(data)}}, root / "config.toml")
            args = argparse.Namespace(data=None, output=root / "improve", base=None,
                                      model_name="test", iterations=10, learning_rate=0.0001,
                                      split="test", margin=0.0, max_iterations=1,
                                      wait_seconds=0, timeout=0, once=True)
            with patch.object(improve.DataConfig, "load", return_value=data_cfg), \
                    patch.object(improve, "split_with_config", side_effect=RuntimeError("stop")) as split:
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    improve.improve(cfg, args)
            self.assertIsNone(split.call_args.kwargs["data"])

    def test_prints_and_records_accuracy_comparison(self):
        cfg = Config.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "l_book1_p001_l001.gt.txt").write_text("மாலை\n", encoding="utf-8")
            (data / "l_book1_p001_l001.png").write_bytes(b"image")
            args = argparse.Namespace(data=data, output=root / "improve", base=None,
                                      model_name="test", iterations=10, learning_rate=0.0001,
                                      split="test", margin=0.0, max_iterations=2,
                                      wait_seconds=0, timeout=0, once=False)

            def fake_split(data_cfg, output, data):
                output.mkdir(parents=True)
                return output, []

            def fake_train(dataset, output, base, name, iterations, learning_rate, **kwargs):
                output.mkdir(parents=True)
                model = output / (name + ".traineddata")
                model.write_bytes(b"model")
                return model

            def fake_evaluate(dataset, base, model, output, split, psm):
                write_json(output / "metrics.json", {"models": {
                    "baseline": {"overall": {"cer": 0.2, "wer": 0.3, "character_accuracy": 0.8,
                                             "grapheme_accuracy": 0.7, "exact_line_accuracy": 0.5}},
                    "finetuned": {"overall": {"cer": 0.1, "wer": 0.2, "character_accuracy": 0.9,
                                              "grapheme_accuracy": 0.8, "exact_line_accuracy": 0.6}},
                }})

            with patch.object(improve, "split_with_config", side_effect=fake_split) as split, \
                    patch.object(improve, "train", side_effect=fake_train), \
                    patch.object(improve, "evaluate", side_effect=fake_evaluate):
                improve.improve(cfg, args)
            split.assert_called_once()
            self.assertEqual(split.call_args.kwargs["data"], data)
            history = (root / "improve" / "accuracy_history.json").read_text(encoding="utf-8")
            self.assertIn('"improved": true', history)
            self.assertIn("test_iter001.traineddata", history)
            self.assertIn("l_book1_p001_l001", history)
            self.assertTrue((root / "improve" / "iter-001" / "evaluation" / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
