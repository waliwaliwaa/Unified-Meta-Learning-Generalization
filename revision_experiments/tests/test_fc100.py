from __future__ import annotations

import unittest

import torch

from meta_bounds.fc100 import FC100Store


class FC100StoreTest(unittest.TestCase):
    def test_standard_60_20_20_split_is_validated(self):
        store = FC100Store(
            images=torch.empty(
                100, 600, 3, 32, 32, dtype=torch.uint8, device="meta"
            ),
            class_ids=tuple(f"class-{index}" for index in range(100)),
            superclass_ids=tuple(f"coarse-{index // 5}" for index in range(100)),
            train_indices=tuple(range(60)),
            validation_indices=tuple(range(60, 80)),
            test_indices=tuple(range(80, 100)),
        )
        store.validate()
        split = store.task_split()
        self.assertFalse(set(split.train) & set(split.test))


if __name__ == "__main__":
    unittest.main()
