from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class TaskSplit:
    dataset: str
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    source: str

    def validate(self) -> None:
        groups = {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }
        for name, values in groups.items():
            if len(values) != len(set(values)):
                raise ValueError(f"{name} contains duplicate task identifiers")
        for left_name, left in groups.items():
            for right_name, right in groups.items():
                if left_name >= right_name:
                    continue
                overlap = set(left).intersection(right)
                if overlap:
                    example = sorted(overlap)[0]
                    raise ValueError(
                        f"{left_name} and {right_name} overlap; example: {example}"
                    )

    @property
    def manifest_sha256(self) -> str:
        payload = json.dumps(
            asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def write(self, path: Path) -> None:
        self.validate()
        payload = asdict(self)
        payload["manifest_sha256"] = self.manifest_sha256
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def chen_omniglot_split(class_ids: Sequence[str]) -> TaskSplit:
    """Create the 1200/423 split used by Chen et al. (2021).

    Callers must pass the canonical dataset order. The order and resulting
    manifest hash are saved with every run.
    """

    canonical = tuple(str(value) for value in class_ids)
    if len(canonical) != 1623:
        raise ValueError(f"expected 1623 Omniglot classes, received {len(canonical)}")
    split = TaskSplit(
        dataset="omniglot",
        train=canonical[:1200],
        validation=(),
        test=canonical[1200:],
        source="Chen et al. (2021), first 1200 classes vs held-out 423 classes",
    )
    split.validate()
    return split

def explicit_split(
    *,
    dataset: str,
    train: Iterable[str],
    validation: Iterable[str],
    test: Iterable[str],
    source: str,
) -> TaskSplit:
    split = TaskSplit(
        dataset=dataset,
        train=tuple(str(value) for value in train),
        validation=tuple(str(value) for value in validation),
        test=tuple(str(value) for value in test),
        source=source,
    )
    split.validate()
    return split
