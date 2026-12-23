"""Regression tests for training and the data consumed by the browser."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

import train


class AttentionTests(unittest.TestCase):
    def test_marker_occurs_exactly_once_on_positive_rows(self):
        tokens, labels = train.dataset(120, 1).tensors
        self.assertTrue(torch.all(tokens[:, 0] == 0))
        self.assertTrue(torch.all(tokens[:, 1:] > 0))
        torch.testing.assert_close((tokens == 9).sum(dim=1), labels)
        self.assertEqual(labels.bincount().tolist(), [60, 60])

    def test_attention_returns_probabilities_without_changing_predictions(self):
        tokens, _ = train.dataset(4, 2).tensors
        model = train.Encoder().eval()
        logits, weights = model(tokens, return_attention=True)
        self.assertEqual(logits.shape, (4, 2))
        self.assertEqual(weights.shape, (4, 4, 9, 9))
        self.assertTrue(torch.all(weights >= 0))
        torch.testing.assert_close(weights.sum(-1), torch.ones(4, 4, 9))
        torch.testing.assert_close(logits, model(tokens))

    def test_odd_width_has_one_extra_sine_column(self):
        model = train.Encoder(d_model=15, heads=3)
        torch.testing.assert_close(model.position[0, 0::2], torch.zeros(8))
        torch.testing.assert_close(model.position[0, 1::2], torch.ones(7))
        output = model(torch.tensor([[0, 1, 9]]))
        self.assertEqual(output.shape, (1, 2))

    def check_report(self, report):
        self.assertTrue(0 <= report["accuracy"] <= 1)
        self.assertTrue(report["loss"])
        self.assertTrue(
            all(math.isfinite(loss) and loss >= 0 for loss in report["loss"])
        )
        self.assertTrue(report["examples"])
        for example in report["examples"]:
            self.assertEqual(example["tokens"][0], 0)
            self.assertEqual(example["target"], example["tokens"].count(9))
            weights = torch.tensor(example["attention"])
            self.assertEqual(weights.shape, (4, 9, 9))
            torch.testing.assert_close(weights.sum(-1), torch.ones(4, 9))
            probabilities = torch.tensor(example["probabilities"])
            self.assertEqual(probabilities.shape, (2,))
            self.assertTrue(torch.all(probabilities >= 0))
            torch.testing.assert_close(
                probabilities.sum(-1), torch.ones_like(probabilities[..., 0])
            )
            self.assertEqual(probabilities.argmax(-1).tolist(), example["prediction"])

    def test_demo_data_is_consistent(self):
        path = Path(__file__).with_name("results.json")
        self.check_report(json.loads(path.read_text(encoding="utf-8")))

    def test_train_and_export_to_custom_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            train.main(["--epochs", "2", "--output", str(path)])
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(report["loss"]), 2)
        self.assertLess(report["loss"][-1], report["loss"][0])
        self.check_report(report)

    def test_invalid_epoch_count_preserves_prior_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            path.write_text("{}", encoding="utf-8")
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                train.main(["--epochs", "0", "--output", str(path)])
            self.assertEqual(path.read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()
