import tempfile
import unittest
from pathlib import Path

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
