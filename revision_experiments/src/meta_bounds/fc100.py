from __future__ import annotations

from dataclasses import dataclass
import io
import json
import pickle
from pathlib import Path

import torch

from .task_splits import TaskSplit, explicit_split


TRAIN_SUPERCLASSES = (
    "fish",
    "flowers",
    "food_containers",
    "fruit_and_vegetables",
    "household_electrical_devices",
    "household_furniture",
    "large_man-made_outdoor_things",
    "large_natural_outdoor_scenes",
    "reptiles",
    "trees",
    "vehicles_1",
    "vehicles_2",
)
VALIDATION_SUPERCLASSES = (
    "large_carnivores",
    "large_omnivores_and_herbivores",
    "non-insect_invertebrates",
    "small_mammals",
)
TEST_SUPERCLASSES = (
    "aquatic_mammals",
    "insects",
    "medium_mammals",
    "people",
)
SPLIT_SOURCE = (
    "Oreshkin et al. FC100 split as distributed by pytorch-meta: "
    "torchmeta/datasets/assets/cifar100/fc100/{train,val,test}.json"
)


@dataclass(frozen=True)
class FC100Store:
    images: torch.Tensor
    class_ids: tuple[str, ...]
    superclass_ids: tuple[str, ...]
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]

    def validate(self) -> None:
        if self.images.dtype != torch.uint8:
            raise ValueError("FC100 images must be uint8")
        if tuple(self.images.shape) != (100, 600, 3, 32, 32):
            raise ValueError(
                "FC100 cache must have shape [100, 600, 3, 32, 32]"
            )
        if len(self.class_ids) != 100 or len(set(self.class_ids)) != 100:
            raise ValueError("expected 100 unique CIFAR-100 fine labels")
        if len(self.superclass_ids) != 100:
            raise ValueError("expected one superclass for every fine label")
        if (len(self.train_indices), len(self.validation_indices), len(self.test_indices)) != (
            60,
            20,
            20,
        ):
            raise ValueError("FC100 requires a 60/20/20 fine-class split")
        groups = [
            set(self.train_indices),
            set(self.validation_indices),
            set(self.test_indices),
        ]
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("FC100 split indices overlap")
        if set.union(*groups) != set(range(100)):
            raise ValueError("FC100 split does not cover all fine classes")

    def task_split(self) -> TaskSplit:
        split = explicit_split(
            dataset="fc100",
            train=[self.class_ids[index] for index in self.train_indices],
            validation=[
                self.class_ids[index] for index in self.validation_indices
            ],
            test=[self.class_ids[index] for index in self.test_indices],
            source=SPLIT_SOURCE,
        )
        split.validate()
        return split


def _load_pickle(path: Path) -> dict:
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def build_fc100_cache(*, data_root: Path, cache_path: Path) -> FC100Store:
    """Build FC100 from official CIFAR-100 or its hash-pinned UofT mirror."""

    raw_root = data_root / "cifar-100-python"
    parquet_root = data_root / "huggingface"
    parquet_paths = [
        parquet_root / "train-00000-of-00001.parquet",
        parquet_root / "test-00000-of-00001.parquet",
    ]
    if all(path.is_file() for path in parquet_paths):
        store = _build_fc100_from_parquet(parquet_paths)
    else:
        store = _build_fc100_from_torchvision(data_root, raw_root)
    store.validate()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": store.images,
            "class_ids": list(store.class_ids),
            "superclass_ids": list(store.superclass_ids),
            "train_indices": list(store.train_indices),
            "validation_indices": list(store.validation_indices),
            "test_indices": list(store.test_indices),
            "source": SPLIT_SOURCE,
        },
        cache_path,
    )
    return store


def _split_indices(
    superclass_ids: tuple[str, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    def indices_for(superclasses: tuple[str, ...]) -> tuple[int, ...]:
        allowed = set(superclasses)
        return tuple(
            index
            for index, superclass in enumerate(superclass_ids)
            if superclass in allowed
        )

    return (
        indices_for(TRAIN_SUPERCLASSES),
        indices_for(VALIDATION_SUPERCLASSES),
        indices_for(TEST_SUPERCLASSES),
    )


def _make_store(
    *,
    class_images: list[torch.Tensor],
    fine_names: tuple[str, ...],
    superclass_ids: tuple[str, ...],
) -> FC100Store:
    train_indices, validation_indices, test_indices = _split_indices(
        superclass_ids
    )
    return FC100Store(
        images=torch.stack(class_images).contiguous(),
        class_ids=fine_names,
        superclass_ids=superclass_ids,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )


def _build_fc100_from_torchvision(
    data_root: Path, raw_root: Path
) -> FC100Store:
    """Read the original CIFAR-100 Python archive."""

    from torchvision.datasets import CIFAR100

    train = CIFAR100(root=str(data_root), train=True, download=True)
    test = CIFAR100(root=str(data_root), train=False, download=True)
    raw_train = _load_pickle(raw_root / "train")
    raw_test = _load_pickle(raw_root / "test")
    raw_meta = _load_pickle(raw_root / "meta")

    fine_names = tuple(str(value) for value in train.classes)
    coarse_names = tuple(str(value) for value in raw_meta["coarse_label_names"])
    fine_to_coarse: dict[int, int] = {}
    for fine, coarse in zip(
        raw_train["fine_labels"] + raw_test["fine_labels"],
        raw_train["coarse_labels"] + raw_test["coarse_labels"],
    ):
        fine = int(fine)
        coarse = int(coarse)
        previous = fine_to_coarse.setdefault(fine, coarse)
        if previous != coarse:
            raise RuntimeError("a CIFAR-100 fine class mapped to two superclasses")
    superclass_ids = tuple(coarse_names[fine_to_coarse[index]] for index in range(100))

    train_data = torch.from_numpy(train.data).permute(0, 3, 1, 2)
    test_data = torch.from_numpy(test.data).permute(0, 3, 1, 2)
    train_targets = torch.tensor(train.targets)
    test_targets = torch.tensor(test.targets)
    class_images = []
    for class_index in range(100):
        examples = torch.cat(
            [
                train_data[train_targets == class_index],
                test_data[test_targets == class_index],
            ]
        )
        if examples.shape[0] != 600:
            raise RuntimeError(
                f"CIFAR-100 class {class_index} has {examples.shape[0]} examples"
            )
        class_images.append(examples)

    return _make_store(
        class_images=class_images,
        fine_names=fine_names,
        superclass_ids=superclass_ids,
    )


def _build_fc100_from_parquet(paths: list[Path]) -> FC100Store:
    """Read the UofT Hugging Face mirror after external SHA-256 checks."""

    import numpy as np
    from PIL import Image
    import pyarrow.parquet as pq

    schema = pq.ParquetFile(paths[0]).schema_arrow
    metadata = schema.metadata or {}
    if b"huggingface" not in metadata:
        raise RuntimeError("Hugging Face feature metadata is missing")
    hf_metadata = json.loads(metadata[b"huggingface"].decode("utf-8"))
    features = hf_metadata["info"]["features"]
    fine_names = tuple(str(value) for value in features["fine_label"]["names"])
    coarse_names = tuple(
        str(value) for value in features["coarse_label"]["names"]
    )
    if len(fine_names) != 100 or len(coarse_names) != 20:
        raise RuntimeError("unexpected CIFAR-100 label metadata")

    buckets: list[list[torch.Tensor]] = [[] for _ in range(100)]
    fine_to_coarse: dict[int, int] = {}
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            batch_size=1024,
            columns=["img", "fine_label", "coarse_label"],
        ):
            payload = batch.to_pydict()
            for encoded, fine, coarse in zip(
                payload["img"],
                payload["fine_label"],
                payload["coarse_label"],
            ):
                fine = int(fine)
                coarse = int(coarse)
                previous = fine_to_coarse.setdefault(fine, coarse)
                if previous != coarse:
                    raise RuntimeError(
                        "a CIFAR-100 fine class mapped to two superclasses"
                    )
                image_bytes = encoded.get("bytes")
                if image_bytes is None:
                    raise RuntimeError("Parquet image bytes are missing")
                with Image.open(io.BytesIO(image_bytes)) as image:
                    array = np.array(image.convert("RGB"), copy=True)
                tensor = torch.from_numpy(array).permute(2, 0, 1)
                if tuple(tensor.shape) != (3, 32, 32):
                    raise RuntimeError(
                        f"unexpected CIFAR-100 image shape {tuple(tensor.shape)}"
                    )
                buckets[fine].append(tensor)

    class_images = []
    for index, examples in enumerate(buckets):
        if len(examples) != 600:
            raise RuntimeError(
                f"CIFAR-100 class {index} has {len(examples)} examples"
            )
        class_images.append(torch.stack(examples))
    superclass_ids = tuple(
        coarse_names[fine_to_coarse[index]] for index in range(100)
    )
    return _make_store(
        class_images=class_images,
        fine_names=fine_names,
        superclass_ids=superclass_ids,
    )


def load_fc100_cache(cache_path: Path) -> FC100Store:
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    store = FC100Store(
        images=payload["images"],
        class_ids=tuple(payload["class_ids"]),
        superclass_ids=tuple(payload["superclass_ids"]),
        train_indices=tuple(int(value) for value in payload["train_indices"]),
        validation_indices=tuple(
            int(value) for value in payload["validation_indices"]
        ),
        test_indices=tuple(int(value) for value in payload["test_indices"]),
    )
    store.validate()
    return store
