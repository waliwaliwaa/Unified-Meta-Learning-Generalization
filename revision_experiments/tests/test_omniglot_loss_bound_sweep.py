from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


EXPERIMENTS = Path(__file__).parents[1] / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))
SCRIPT = EXPERIMENTS / "omniglot_loss_bound_sweep.py"
SPEC = importlib.util.spec_from_file_location(
    "omniglot_loss_bound_sweep", SCRIPT
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
build_nested_supersample = MODULE.build_nested_supersample
selected_episode_specs = MODULE.selected_episode_specs


class NestedSupersampleTest(unittest.TestCase):
    def _build(self, n_tasks: int, query_shot: int):
        return build_nested_supersample(
            n_tasks=n_tasks,
            max_n_tasks=8,
            ways=5,
            support_shot=1,
            query_shot=query_shot,
            max_query_shot=4,
            n_classes=100,
            examples_per_class=20,
            seed=2026,
        )

    def test_grid_points_are_nested_and_task_classes_are_disjoint(self):
        small = self._build(4, 2)
        large = self._build(8, 4)
        self.assertTrue(
            torch.equal(small["classes"], large["classes"][:4])
        )
        self.assertTrue(
            torch.equal(
                small["query_pairs"],
                large["query_pairs"][:4, :, :, :2],
            )
        )
        self.assertEqual(
            torch.unique(large["classes"]).numel(),
            large["classes"].numel(),
        )

    def test_selected_specs_follow_membership_bits(self):
        sample = self._build(4, 2)
        specs = selected_episode_specs(
            sample, support_shot=1, query_shot=2
        )
        self.assertEqual(len(specs), 4)
        for task_index, spec in enumerate(specs):
            branch = int(sample["task_membership"][task_index])
            self.assertTrue(
                torch.equal(
                    spec.class_indices,
                    sample["classes"][task_index, branch],
                )
            )
            self.assertEqual(tuple(spec.image_indices.shape), (5, 3))
            for row in spec.image_indices:
                self.assertEqual(len(set(row.tolist())), 3)

    def test_fc100_policy_is_nested_and_disjoint_within_each_pair(self):
        kwargs = dict(
            max_n_tasks=128,
            ways=5,
            support_shot=1,
            max_query_shot=8,
            n_classes=100,
            examples_per_class=600,
            seed=2026,
            class_pool=tuple(range(60)),
            class_pairing_policy="pair_disjoint_reuse",
        )
        small = build_nested_supersample(
            n_tasks=16, query_shot=2, **kwargs
        )
        large = build_nested_supersample(
            n_tasks=128, query_shot=8, **kwargs
        )
        self.assertTrue(torch.equal(small["classes"], large["classes"][:16]))
        self.assertTrue(
            torch.equal(
                small["query_pairs"], large["query_pairs"][:16, :, :, :2]
            )
        )
        for pair in large["classes"]:
            self.assertFalse(set(pair[0].tolist()) & set(pair[1].tolist()))
        self.assertLess(
            torch.unique(large["classes"]).numel(),
            large["classes"].numel(),
        )
        self.assertTrue(
            set(torch.unique(large["classes"]).tolist()).issubset(set(range(60)))
        )


if __name__ == "__main__":
    unittest.main()
