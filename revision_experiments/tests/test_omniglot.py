from __future__ import annotations

import unittest

import torch

from meta_bounds.omniglot import (
    episode_manifest_sha256,
    materialize_episode,
    sample_episode_spec,
)


class OmniglotEpisodeTest(unittest.TestCase):
    def test_support_and_query_are_disjoint_and_shaped(self):
        generator = torch.Generator().manual_seed(17)
        spec = sample_episode_spec(
            list(range(12)),
            ways=5,
            support_shot=1,
            query_shot=4,
            generator=generator,
        )
        for row in spec.image_indices:
            self.assertEqual(len(set(row.tolist())), 5)

        images = torch.arange(12 * 20 * 28 * 28, dtype=torch.int64)
        images = images.remainder(256).to(torch.uint8).reshape(12, 20, 1, 28, 28)
        support, support_y, query, query_y = materialize_episode(
            images, spec, device=torch.device("cpu")
        )
        self.assertEqual(tuple(support.shape), (5, 1, 28, 28))
        self.assertEqual(tuple(query.shape), (20, 1, 28, 28))
        self.assertEqual(support_y.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(query_y.bincount().tolist(), [4, 4, 4, 4, 4])

    def test_manifest_is_deterministic(self):
        first = sample_episode_spec(
            list(range(10)),
            ways=5,
            support_shot=1,
            query_shot=1,
            generator=torch.Generator().manual_seed(9),
        )
        second = sample_episode_spec(
            list(range(10)),
            ways=5,
            support_shot=1,
            query_shot=1,
            generator=torch.Generator().manual_seed(9),
        )
        self.assertEqual(
            episode_manifest_sha256([first]), episode_manifest_sha256([second])
        )


if __name__ == "__main__":
    unittest.main()
