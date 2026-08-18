from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch


@dataclass(frozen=True)
class EpisodeSpec:
    """A fixed N-way support/query task.

    ``class_indices`` indexes the canonical 1,623 Omniglot class order.
    ``image_indices`` has shape ``[ways, support_shot + query_shot]``.
    """

    class_indices: torch.Tensor
    image_indices: torch.Tensor
    support_shot: int
    query_shot: int

    @property
    def ways(self) -> int:
        return int(self.class_indices.numel())


@dataclass(frozen=True)
class OmniglotStore:
    images: torch.Tensor
    class_ids: tuple[str, ...]
    resize: int
    source: str

    def validate(self) -> None:
        if self.images.dtype != torch.uint8:
            raise ValueError("cached Omniglot images must be uint8")
        if self.images.ndim != 5:
            raise ValueError("images must have shape [classes, examples, 1, H, W]")
        if self.images.shape[0] != 1623 or len(self.class_ids) != 1623:
            raise ValueError("expected the canonical 1,623 Omniglot classes")
        if self.images.shape[1] != 20 or self.images.shape[2] != 1:
            raise ValueError("expected 20 grayscale examples per Omniglot class")
        if len(set(self.class_ids)) != len(self.class_ids):
            raise ValueError("class identifiers are not unique")


def build_omniglot_cache(
    *,
    data_root: Path,
    cache_path: Path,
    resize: int = 28,
    download: bool = True,
) -> OmniglotStore:
    """Download official torchvision archives and create a compact tensor cache."""

    from torchvision.datasets import Omniglot
    from torchvision.transforms import Compose, PILToTensor, Resize

    transform = Compose([Resize((resize, resize)), PILToTensor()])
    datasets = [
        (
            "background",
            Omniglot(
                root=str(data_root),
                background=True,
                download=download,
                transform=transform,
            ),
        ),
        (
            "evaluation",
            Omniglot(
                root=str(data_root),
                background=False,
                download=download,
                transform=transform,
            ),
        ),
    ]

    class_ids: list[str] = []
    class_images: list[torch.Tensor] = []
    for partition, dataset in datasets:
        buckets: list[list[torch.Tensor]] = [[] for _ in dataset._characters]
        for index, (_, label) in enumerate(dataset._flat_character_images):
            image, observed_label = dataset[index]
            if int(observed_label) != int(label):
                raise RuntimeError("torchvision Omniglot label order changed")
            buckets[int(label)].append(image)
        for name, examples in zip(dataset._characters, buckets):
            if len(examples) != 20:
                raise RuntimeError(
                    f"Omniglot class {partition}/{name} has {len(examples)} examples"
                )
            class_ids.append(f"{partition}/{name}")
            class_images.append(torch.stack(examples))

    store = OmniglotStore(
        images=torch.stack(class_images).contiguous(),
        class_ids=tuple(class_ids),
        resize=int(resize),
        source="torchvision Omniglot: images_background followed by images_evaluation",
    )
    store.validate()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": store.images,
            "class_ids": list(store.class_ids),
            "resize": store.resize,
            "source": store.source,
        },
        cache_path,
    )
    return store


def load_omniglot_cache(cache_path: Path) -> OmniglotStore:
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    store = OmniglotStore(
        images=payload["images"],
        class_ids=tuple(payload["class_ids"]),
        resize=int(payload["resize"]),
        source=str(payload["source"]),
    )
    store.validate()
    return store


def sample_episode_spec(
    class_pool: Sequence[int],
    *,
    ways: int,
    support_shot: int,
    query_shot: int,
    generator: torch.Generator,
    examples_per_class: int = 20,
) -> EpisodeSpec:
    if ways > len(class_pool):
        raise ValueError("ways exceeds the number of available classes")
    total = support_shot + query_shot
    if total > examples_per_class:
        raise ValueError("support and query sets exceed examples per class")
    if ways <= 1 or support_shot <= 0 or query_shot <= 0:
        raise ValueError("ways must exceed one and shot counts must be positive")

    chosen = torch.randperm(len(class_pool), generator=generator)[:ways]
    class_indices = torch.tensor(
        [int(class_pool[int(index)]) for index in chosen], dtype=torch.long
    )
    image_indices = torch.stack(
        [
            torch.randperm(examples_per_class, generator=generator)[:total]
            for _ in range(ways)
        ]
    )
    return EpisodeSpec(
        class_indices=class_indices,
        image_indices=image_indices,
        support_shot=int(support_shot),
        query_shot=int(query_shot),
    )


def materialize_episode(
    images: torch.Tensor,
    spec: EpisodeSpec,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = images[spec.class_indices[:, None], spec.image_indices]
    # Official Omniglot PNGs use white background and black strokes. Inversion
    # matches the standard few-shot preprocessing and avoids a dominant
    # constant-white feature in the normalization-free network.
    selected = 1.0 - selected.to(device=device, dtype=torch.float32).div_(255.0)
    labels = torch.arange(spec.ways, device=device, dtype=torch.long)

    support = selected[:, : spec.support_shot].reshape(
        spec.ways * spec.support_shot, *selected.shape[2:]
    )
    query = selected[:, spec.support_shot :].reshape(
        spec.ways * spec.query_shot, *selected.shape[2:]
    )
    support_labels = labels[:, None].expand(-1, spec.support_shot).reshape(-1)
    query_labels = labels[:, None].expand(-1, spec.query_shot).reshape(-1)
    return support, support_labels, query, query_labels


def episode_manifest_sha256(specs: Sequence[EpisodeSpec]) -> str:
    payload = [
        {
            "classes": spec.class_indices.tolist(),
            "images": spec.image_indices.tolist(),
            "support_shot": spec.support_shot,
            "query_shot": spec.query_shot,
        }
        for spec in specs
    ]
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
