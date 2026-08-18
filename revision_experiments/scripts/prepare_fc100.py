from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from meta_bounds.fc100 import build_fc100_cache, load_fc100_cache


DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "PMLR_DATA_ROOT",
        Path(__file__).resolve().parents[2] / "data",
    )
) / "fc100"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = args.data_root / "fc100_32x32.pt"
    if cache_path.exists() and not args.force_rebuild:
        store = load_fc100_cache(cache_path)
    else:
        store = build_fc100_cache(data_root=args.data_root, cache_path=cache_path)
    split = store.task_split()
    split_path = args.data_root / "fc100_60_20_20_split.json"
    split.write(split_path)
    print(
        json.dumps(
            {
                "cache_path": str(cache_path),
                "cache_bytes": cache_path.stat().st_size,
                "classes": len(store.class_ids),
                "examples_per_class": int(store.images.shape[1]),
                "image_shape": list(store.images.shape[2:]),
                "train_classes": len(store.train_indices),
                "validation_classes": len(store.validation_indices),
                "test_classes": len(store.test_indices),
                "split_manifest": str(split_path),
                "split_sha256": split.manifest_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
