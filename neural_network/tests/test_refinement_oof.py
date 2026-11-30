import unittest
from pathlib import Path

from neural_network.archery_ml.contracts import DatasetSample, ImagePointAnnotation
from neural_network.archery_ml.refinement.oof import plan_folds


class OutOfFoldTest(unittest.TestCase):
    def test_each_holdout_group_is_unseen_by_training_and_selection(self):
        samples = [DatasetSample(str(i), Path(f"{i}.png"), None, source_id="source",
            group_id=f"group-{i}", split="train",
            raw_annotations=(ImagePointAnnotation(.5, .5),)) for i in range(6)]
        folds = plan_folds(samples, 3, 42)
        all_held = set()
        for fold in folds:
            held = set(fold["holdout_groups"])
            self.assertTrue(held)
            self.assertFalse(held & set(fold["train_groups"]))
            self.assertFalse(held & set(fold["val_groups"]))
            self.assertFalse(set(fold["train_groups"]) & set(fold["val_groups"]))
            all_held.update(held)
        self.assertEqual({f"source:group-{i}" for i in range(6)}, all_held)
        self.assertEqual(folds, plan_folds(samples, 3, 42))

    def test_too_few_groups_block_cross_validation(self):
        samples = [DatasetSample(str(i), Path(f"{i}.png"), None,
            source_id="source", group_id=f"group-{i}", split="train",
            raw_annotations=(ImagePointAnnotation(.5, .5),)) for i in range(2)]
        with self.assertRaisesRegex(ValueError, "INSUFFICIENT_DATA"):
            plan_folds(samples, 3, 42)


if __name__ == "__main__":
    unittest.main()
