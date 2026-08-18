import json
from pathlib import Path
import tempfile
import unittest

from meta_bounds.task_splits import chen_omniglot_split, explicit_split


class TaskSplitTest(unittest.TestCase):
    def test_chen_omniglot_split_is_disjoint_and_complete(self):
        split = chen_omniglot_split([f"class-{index:04d}" for index in range(1623)])
        self.assertEqual(len(split.train), 1200)
        self.assertEqual(len(split.test), 423)
        self.assertFalse(set(split.train).intersection(split.test))

    def test_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            explicit_split(
                dataset="example",
                train=["a", "b"],
                validation=["c"],
                test=["b", "d"],
                source="unit test",
            )

    def test_manifest_hash_is_written(self):
        split = explicit_split(
            dataset="example",
            train=["a"],
            validation=["b"],
            test=["c"],
            source="unit test",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            split.write(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["manifest_sha256"], split.manifest_sha256)


if __name__ == "__main__":
    unittest.main()
