from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from meta_bounds.omniglot import build_omniglot_cache, load_omniglot_cache
from meta_bounds.task_splits import chen_omniglot_split


DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "PMLR_DATA_ROOT",
        Path(__file__).resolve().parents[2] / "data",
    )
) / "omniglot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument("--resize", type=int, default=28)
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = args.data_root / f"omniglot_{args.resize}x{args.resize}.pt"
    if cache_path.exists() and not args.force_rebuild:
        store = load_omniglot_cache(cache_path)
    else:
        store = build_omniglot_cache(
            data_root=args.data_root,
            cache_path=cache_path,
            resize=args.resize,
            download=True,
        )

    split = chen_omniglot_split(store.class_ids)
    split_path = args.data_root / "chen_1200_423_split.json"
    split.write(split_path)
    result = {
        "cache_path": str(cache_path),
        "cache_bytes": cache_path.stat().st_size,
        "classes": len(store.class_ids),
        "examples_per_class": int(store.images.shape[1]),
        "image_shape": list(store.images.shape[2:]),
        "split_manifest": str(split_path),
        "split_sha256": split.manifest_sha256,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
