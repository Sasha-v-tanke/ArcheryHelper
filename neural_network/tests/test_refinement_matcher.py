import unittest

from neural_network.archery_ml.postprocess import ImpactPrediction
from neural_network.archery_ml.refinement.matcher import MatchThresholds, propose


class MatcherTest(unittest.TestCase):
    def setUp(self):
        self.thresholds = MatchThresholds(0.2, 0.03, 0.15, 0.2, 0.01)

    def run_match(self, truths, predictions):
        return propose(sample_id="photo", face_index=0, annotations=truths,
            predictions=predictions, thresholds=self.thresholds,
            model_sha256="model", annotation_revision="labels", geometry_revision="geometry")

    def test_matching_is_one_to_one_and_unmatched_is_only_a_review_hint(self):
        found = self.run_match([(0, 0), (0.4, 0)], [
            ImpactPrediction(0.04, 0, 0.9), ImpactPrediction(0.05, 0, 0.8),
            ImpactPrediction(0.85, 0, 0.9)])
        self.assertEqual(2, sum(p.kind == "ADD_IMPACT" for p in found))
        self.assertEqual(1, sum(p.kind == "REVIEW_EXTRA_IMPACT" for p in found))
        self.assertTrue(all(p.status == "PENDING" for p in found))
        repeated = self.run_match([(0, 0), (0.4, 0)], [
            ImpactPrediction(0.04, 0, 0.9), ImpactPrediction(0.05, 0, 0.8),
            ImpactPrediction(0.85, 0, 0.9)])
        self.assertEqual([p.proposal_id for p in found],
                         [p.proposal_id for p in repeated])

    def test_cross_face_prediction_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_match([], [ImpactPrediction(0, 0, 0.9, face_index=1)])

    def test_no_prediction_never_deletes_truth(self):
        found = self.run_match([(0, 0)], [])
        self.assertEqual(["REVIEW_EXTRA_IMPACT"], [p.kind for p in found])


if __name__ == "__main__":
    unittest.main()
