import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from neural_network.archery_ml.refinement.point_refiner import (
    PointRefiner, extract_patch, refine, evaluate_point_refiner,
)


class PointRefinerTest(unittest.TestCase):
    def test_patch_roundtrip_near_image_edge(self):
        image = Image.new("RGB", (800, 400), "white")
        patch, transform = extract_patch(image, (0.01, 0.02), size=96)
        self.assertEqual((96, 96), patch.size)
        self.assertAlmostEqual(.01, transform.to_fraction(47.5, 47.5, 96)[0], places=2)
        self.assertAlmostEqual(.02, transform.to_fraction(47.5, 47.5, 96)[1], places=2)

    def test_synthetic_metrics_reject_worse_localization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (512, 512), "white").save(path)
            class CenterModel(torch.nn.Module):
                def forward(self, pixels):
                    result = torch.full((len(pixels), 1, 24, 24), -20.)
                    result[:, :, 12, 12] = 20.
                    return result
            dataset = type("ExampleSet", (), {"examples": [(path, (.5, .5), (.5, .5))]})()
            config = {"size": 96, "span_fraction": .12,
                      "max_displacement_fraction": .035, "min_confidence": .7}
            metrics = evaluate_point_refiner(CenterModel(), dataset, config)
            self.assertEqual("FAIL", metrics["synthetic_gate"])
            self.assertEqual(1, metrics["samples"])
            self.assertEqual(1., metrics["worsened_rate_on_accepted"])

    def test_synthetic_gate_uses_matched_and_full_populations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("RGB", (512, 512), "white").save(path)
            dataset = type("ExampleSet", (), {"examples": [
                (path, (.5, .5), (.5 + error, .5))
                for error in (.001, .02, .03)
            ]})()
            config = {"size": 96, "span_fraction": .12,
                      "max_displacement_fraction": .035, "min_confidence": .7}

            def evaluate(errors):
                outcomes = [{"abstained": error is None,
                             "position": None if error is None else [.5 + error, .5]}
                            for error in errors]
                with patch("neural_network.archery_ml.refinement.point_refiner.refine",
                           side_effect=outcomes):
                    return evaluate_point_refiner(PointRefiner(), dataset, config)

            biased = evaluate([.002, None, None])
            self.assertEqual("FAIL", biased["synthetic_gate"])
            self.assertEqual(1, biased["accepted"])
            self.assertAlmostEqual(2/3, biased["abstention_rate"])
            self.assertAlmostEqual(.001, biased["accepted_baseline_median_fraction"])
            self.assertAlmostEqual(.002, biased["corrected_median_fraction"])
            self.assertAlmostEqual(.02, biased["baseline_median_fraction"])
            self.assertAlmostEqual(.02, biased["effective_median_fraction"])
            self.assertEqual(0, biased["catastrophic_corrections"])

            # Improvement only on the easiest point is not full-set improvement.
            self.assertEqual("FAIL", evaluate([.0005, None, None])["synthetic_gate"])
            improved = evaluate([.0005, .01, None])
            self.assertEqual("PASS", improved["synthetic_gate"])
            self.assertAlmostEqual(.01, improved["effective_median_fraction"])
            self.assertEqual("FAIL", evaluate([None, None, None])["synthetic_gate"])

    def test_model_shape_and_abstention(self):
        torch.manual_seed(0)
        model = PointRefiner().eval()
        self.assertEqual((1, 1, 24, 24), tuple(model(torch.zeros(1, 3, 96, 96)).shape))
        result = refine(model, Image.new("RGB", (512, 512), "black"), (0.5, 0.5),
            size=96, span_fraction=.12, max_displacement_fraction=.035,
            min_confidence=.99)
        self.assertTrue(result["abstained"])
        self.assertIsNone(result["position"])


if __name__ == "__main__":
    unittest.main()
