from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import torch
from torch.func import functional_call

from meta_bounds.fc100 import load_fc100_cache
from meta_bounds.loss_mi import estimate_loss_bounds
from meta_bounds.omniglot import EpisodeSpec, load_omniglot_cache

from omniglot_meta_sgld import (
    OmniglotConvNet,
    adapt_parameters,
    batch_gradients,
    device_generator,
    named_parameters,
    randn_like,
    sample_batch_specs,
    seed_everything,
)


def default_cache_path(dataset: str) -> Path:
    data_root = Path(
        os.environ.get(
            "PMLR_DATA_ROOT",
            Path(__file__).resolve().parents[2] / "data",
        )
    )
    filename = (
        "omniglot_28x28.pt" if dataset == "omniglot" else "fc100_32x32.pt"
    )
    return data_root / dataset / filename


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(
        payload, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_nested_supersample(
    *,
    n_tasks: int,
    max_n_tasks: int,
    ways: int,
    support_shot: int,
    query_shot: int,
    max_query_shot: int,
    n_classes: int,
    examples_per_class: int,
    seed: int,
    class_pool: Sequence[int] = (),
    class_pairing_policy: str = "global_disjoint",
) -> dict[str, torch.Tensor]:
    """Build a nested task/sample supersample.

    The same ``seed`` and maxima produce identical prefixes for every grid
    point. ``global_disjoint`` matches the Omniglot experiment: every class is
    unique across all task pairs. ``pair_disjoint_reuse`` is the FC100 finite-
    class analogue: the two branches of each task pair have disjoint classes,
    while independently drawn task pairs may reuse classes from the same
    meta-train environment.
    """

    if n_tasks <= 0 or n_tasks > max_n_tasks:
        raise ValueError("n_tasks must lie in [1, max_n_tasks]")
    if query_shot <= 0 or query_shot > max_query_shot:
        raise ValueError("query_shot must lie in [1, max_query_shot]")
    pool = tuple(int(value) for value in class_pool) or tuple(range(n_classes))
    if len(pool) != len(set(pool)):
        raise ValueError("class_pool must contain unique class indices")
    if any(value < 0 or value >= n_classes for value in pool):
        raise ValueError("class_pool contains an out-of-range class index")
    if class_pairing_policy not in {
        "global_disjoint",
        "pair_disjoint_reuse",
    }:
        raise ValueError("unknown class_pairing_policy")
    if class_pairing_policy == "global_disjoint":
        if 2 * max_n_tasks * ways > len(pool):
            raise ValueError(
                "not enough classes for globally disjoint task pairs"
            )
    elif 2 * ways > len(pool):
        raise ValueError("not enough classes for a disjoint task pair")
    if support_shot + 2 * max_query_shot > examples_per_class:
        raise ValueError("support and paired query samples exceed class size")

    generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    pool_tensor = torch.tensor(pool, dtype=torch.long)
    if class_pairing_policy == "global_disjoint":
        order = torch.randperm(len(pool), generator=generator)
        classes = pool_tensor[order[: 2 * max_n_tasks * ways]].reshape(
            max_n_tasks, 2, ways
        )
    else:
        classes = torch.stack(
            [
                pool_tensor[
                    torch.randperm(len(pool), generator=generator)[: 2 * ways]
                ].reshape(2, ways)
                for _ in range(max_n_tasks)
            ]
        )
    support = torch.empty(
        (max_n_tasks, 2, ways, support_shot), dtype=torch.long
    )
    query_pairs = torch.empty(
        (max_n_tasks, 2, ways, max_query_shot, 2),
        dtype=torch.long,
    )
    for task_index in range(max_n_tasks):
        for branch in range(2):
            for class_position in range(ways):
                order = torch.randperm(
                    examples_per_class, generator=generator
                )
                support[task_index, branch, class_position] = order[
                    :support_shot
                ]
                query_pairs[
                    task_index, branch, class_position
                ] = order[
                    support_shot : support_shot + 2 * max_query_shot
                ].reshape(max_query_shot, 2)

    task_membership = torch.randint(
        0, 2, (max_n_tasks,), generator=generator, dtype=torch.long
    )
    sample_membership = torch.randint(
        0,
        2,
        (ways, max_query_shot),
        generator=generator,
        dtype=torch.long,
    )
    return {
        "classes": classes[:n_tasks].clone(),
        "support": support[:n_tasks].clone(),
        "query_pairs": query_pairs[
            :n_tasks, :, :, :query_shot
        ].clone(),
        "task_membership": task_membership[:n_tasks].clone(),
        "sample_membership": sample_membership[:, :query_shot].clone(),
    }


def selected_episode_specs(
    supersample: dict[str, torch.Tensor],
    *,
    support_shot: int,
    query_shot: int,
) -> list[EpisodeSpec]:
    classes = supersample["classes"]
    support = supersample["support"]
    query_pairs = supersample["query_pairs"]
    task_membership = supersample["task_membership"]
    sample_membership = supersample["sample_membership"]
    specs: list[EpisodeSpec] = []
    for task_index in range(classes.shape[0]):
        branch = int(task_membership[task_index])
        selected_query = torch.gather(
            query_pairs[task_index, branch],
            dim=-1,
            index=sample_membership[..., None],
        ).squeeze(-1)
        image_indices = torch.cat(
            [support[task_index, branch], selected_query], dim=1
        )
        specs.append(
            EpisodeSpec(
                class_indices=classes[task_index, branch],
                image_indices=image_indices,
                support_shot=support_shot,
                query_shot=query_shot,
            )
        )
    return specs


def _binary_query_errors(
    model: OmniglotConvNet,
    adapted: OrderedDict[str, torch.Tensor],
    images: torch.Tensor,
    class_indices: torch.Tensor,
    query_pairs: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    ways, query_shot, _ = query_pairs.shape
    selected = images[
        class_indices[:, None, None], query_pairs
    ]
    selected = (
        1.0
        - selected.to(device=device, dtype=torch.float32).div_(255.0)
    )
    labels = (
        torch.arange(ways, device=device, dtype=torch.long)[:, None]
        .expand(-1, query_shot)
        .reshape(-1)
    )
    outputs: list[np.ndarray] = []
    for branch in range(2):
        inputs = selected[:, :, branch].reshape(
            ways * query_shot, *selected.shape[3:]
        )
        logits = functional_call(model, adapted, (inputs,))
        errors = (logits.argmax(dim=-1) != labels).to(torch.uint8)
        outputs.append(errors.detach().cpu().numpy())
    return outputs[0], outputs[1]


def evaluate_full_loss_vector(
    model: OmniglotConvNet,
    images: torch.Tensor,
    supersample: dict[str, torch.Tensor],
    *,
    support_shot: int,
    query_shot: int,
    inner_lr: float,
    inner_steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    classes = supersample["classes"]
    support = supersample["support"]
    query_pairs = supersample["query_pairs"]
    task_membership = supersample["task_membership"]
    sample_membership = supersample["sample_membership"]
    n_tasks = int(classes.shape[0])
    m_query = int(classes.shape[2] * query_shot)
    params = named_parameters(model)
    loss = np.empty((n_tasks, 2, m_query, 2), dtype=np.uint8)
    eval_generator = device_generator(device, seed + 7001)

    for task_index in range(n_tasks):
        for task_branch in range(2):
            # The query indices are immaterial to adaptation; use branch zero
            # only to create a valid EpisodeSpec with the fixed support.
            placeholder_query = query_pairs[
                task_index, task_branch, :, :, 0
            ]
            spec = EpisodeSpec(
                class_indices=classes[task_index, task_branch],
                image_indices=torch.cat(
                    [
                        support[task_index, task_branch],
                        placeholder_query,
                    ],
                    dim=1,
                ),
                support_shot=support_shot,
                query_shot=query_shot,
            )
            adapted, _, _ = adapt_parameters(
                model,
                params,
                images,
                spec,
                inner_lr=inner_lr,
                inner_steps=inner_steps,
                inner_noise_var=0.0,
                generator=eval_generator,
                device=device,
            )
            error_zero, error_one = _binary_query_errors(
                model,
                adapted,
                images,
                classes[task_index, task_branch],
                query_pairs[task_index, task_branch],
                device=device,
            )
            loss[task_index, task_branch, :, 0] = error_zero
            loss[task_index, task_branch, :, 1] = error_one

    task_bits = np.repeat(
        task_membership.cpu().numpy(), m_query
    ).astype(np.uint8)
    sample_bits_one_task = sample_membership.cpu().numpy().reshape(-1)
    sample_bits = np.tile(sample_bits_one_task, n_tasks).astype(np.uint8)
    return {
        "loss_00": loss[:, 0, :, 0].reshape(-1),
        "loss_11": loss[:, 1, :, 1].reshape(-1),
        "loss_10": loss[:, 1, :, 0].reshape(-1),
        "loss_01": loss[:, 0, :, 1].reshape(-1),
        "task_membership": task_bits,
        "sample_membership": sample_bits,
        "task_index": np.repeat(
            np.arange(n_tasks, dtype=np.int32), m_query
        ),
        "sample_index": np.tile(
            np.arange(m_query, dtype=np.int32), n_tasks
        ),
    }


def train(
    args: argparse.Namespace,
    *,
    images: torch.Tensor,
    train_specs: Sequence[EpisodeSpec],
    device: torch.device,
) -> OmniglotConvNet:
    seed_everything(args.seed)
    model = OmniglotConvNet(
        args.ways,
        args.channels,
        input_channels=int(images.shape[2]),
    ).to(device)
    data_generator = torch.Generator(device="cpu").manual_seed(
        args.seed + 3001
    )
    noise_generator = device_generator(device, args.seed + 4001)
    outer_noise_std = math.sqrt(args.outer_noise_var)
    start = time.time()
    for step in range(1, args.steps + 1):
        batch = sample_batch_specs(
            train_specs, args.meta_batch_size, data_generator
        )
        params = named_parameters(model)
        _, outer_gradients, _, _ = batch_gradients(
            model,
            params,
            images,
            batch,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            inner_noise_var=args.inner_noise_var,
            generator=noise_generator,
            device=device,
        )
        with torch.no_grad():
            for parameter, gradient in zip(
                model.parameters(), outer_gradients
            ):
                parameter.add_(-args.outer_lr * gradient)
                parameter.add_(
                    outer_noise_std
                    * randn_like(parameter, generator=noise_generator)
                )
        if step % args.log_every == 0 or step == args.steps:
            print(
                json.dumps(
                    {
                        "step": step,
                        "steps": args.steps,
                        "elapsed_seconds": time.time() - start,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=["omniglot", "fc100"], default="omniglot"
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--protocol", choices=["fixed_updates", "fixed_passes"])
    parser.add_argument("--n-tasks", type=int, required=True)
    parser.add_argument("--max-n-tasks", type=int, default=128)
    parser.add_argument("--ways", type=int, default=5)
    parser.add_argument("--support-shot", type=int, default=1)
    parser.add_argument("--query-shot", type=int, required=True)
    parser.add_argument("--max-query-shot", type=int, default=8)
    parser.add_argument(
        "--class-pairing-policy",
        choices=["global_disjoint", "pair_disjoint_reuse"],
        default="global_disjoint",
    )
    parser.add_argument(
        "--fc100-class-pool", choices=["train", "all"], default="train"
    )
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--meta-batch-size", type=int, default=4)
    parser.add_argument("--inner-lr", type=float, default=0.4)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--outer-lr", type=float, default=0.02)
    parser.add_argument("--inner-noise-var", type=float, default=1e-6)
    parser.add_argument("--outer-noise-var", type=float, default=1e-8)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    if args.inner_noise_var <= 0 or args.outer_noise_var <= 0:
        parser.error("positive SGLD noise variances are required")
    if args.steps <= 0 or args.meta_batch_size <= 0:
        parser.error("steps and meta-batch-size must be positive")
    if args.inner_steps <= 0:
        parser.error("inner-steps must be positive")
    if args.channels % 4 != 0:
        parser.error("channels must be divisible by four")
    if not 0.0 < args.gamma < 1.0:
        parser.error("gamma must lie strictly between zero and one")
    return args


def main() -> None:
    args = parse_args()
    complete_path = args.output_dir / "COMPLETE"
    if complete_path.exists():
        print(f"already complete: {args.output_dir}", flush=True)
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError(
            f"refusing to append to incomplete output: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    if args.dataset == "omniglot":
        cache_path = args.cache_path or default_cache_path("omniglot")
        store = load_omniglot_cache(cache_path)
        episode_images = store.images
        class_pool = tuple(range(len(store.class_ids)))
    else:
        cache_path = args.cache_path or default_cache_path("fc100")
        store = load_fc100_cache(cache_path)
        # The shared episode materializer inverts Omniglot. Pre-invert FC100
        # once so materialization yields the natural RGB value x / 255.
        episode_images = 255 - store.images
        class_pool = (
            tuple(store.train_indices)
            if args.fc100_class_pool == "train"
            else tuple(range(len(store.class_ids)))
        )
    supersample = build_nested_supersample(
        n_tasks=args.n_tasks,
        max_n_tasks=args.max_n_tasks,
        ways=args.ways,
        support_shot=args.support_shot,
        query_shot=args.query_shot,
        max_query_shot=args.max_query_shot,
        n_classes=len(store.class_ids),
        examples_per_class=int(episode_images.shape[1]),
        seed=args.seed,
        class_pool=class_pool,
        class_pairing_policy=args.class_pairing_policy,
    )
    train_specs = selected_episode_specs(
        supersample,
        support_shot=args.support_shot,
        query_shot=args.query_shot,
    )

    all_classes = supersample["classes"].reshape(-1)
    all_classes_unique = int(torch.unique(all_classes).numel()) == int(
        all_classes.numel()
    )
    within_pair_overlap = 0
    for pair in supersample["classes"]:
        within_pair_overlap += len(set(pair[0].tolist()) & set(pair[1].tolist()))
    if within_pair_overlap:
        raise RuntimeError("the two branches of a task pair overlap in classes")
    if args.class_pairing_policy == "global_disjoint" and not all_classes_unique:
        raise RuntimeError("task-pair classes are not globally disjoint")
    task_bits = supersample["task_membership"]
    selected_classes = torch.cat(
        [
            supersample["classes"][i, int(task_bits[i])]
            for i in range(args.n_tasks)
        ]
    )
    complement_classes = torch.cat(
        [
            supersample["classes"][i, 1 - int(task_bits[i])]
            for i in range(args.n_tasks)
        ]
    )
    global_overlap = set(selected_classes.tolist()) & set(
        complement_classes.tolist()
    )
    if args.class_pairing_policy == "global_disjoint" and global_overlap:
        raise RuntimeError("selected and complementary task classes overlap")

    model = train(
        args,
        images=episode_images,
        train_specs=train_specs,
        device=device,
    )
    samples = evaluate_full_loss_vector(
        model,
        episode_images,
        supersample,
        support_shot=args.support_shot,
        query_shot=args.query_shot,
        inner_lr=args.inner_lr,
        inner_steps=args.inner_steps,
        seed=args.seed,
        device=device,
    )
    run_ids = np.zeros_like(samples["task_index"])
    bounds = estimate_loss_bounds(
        loss_00=samples["loss_00"],
        loss_11=samples["loss_11"],
        loss_10=samples["loss_10"],
        loss_01=samples["loss_01"],
        task_membership=samples["task_membership"],
        sample_membership=samples["sample_membership"],
        run_ids=run_ids,
        gamma=args.gamma,
    )
    np.savez_compressed(args.output_dir / "loss_samples.npz", **samples)
    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "seed": args.seed,
            "n_tasks": args.n_tasks,
            "query_shot": args.query_shot,
            "protocol": args.protocol,
            "dataset": args.dataset,
            "steps": args.steps,
        },
        args.output_dir / "final_checkpoint.pt",
    )

    manifest_payload = {
        "classes": supersample["classes"].tolist(),
        "support": supersample["support"].tolist(),
        "query_pairs": supersample["query_pairs"].tolist(),
        "task_membership": supersample["task_membership"].tolist(),
        "sample_membership": supersample["sample_membership"].tolist(),
    }
    elapsed = time.time() - start_time
    peak_memory = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )
    metadata = {
        "supersample_manifest_sha256": _sha256_json(manifest_payload),
        "selected_complement_class_overlap": len(global_overlap),
        "global_selected_complement_class_overlap": len(global_overlap),
        "within_pair_selected_complement_class_overlap": within_pair_overlap,
        "all_task_pair_classes_unique": all_classes_unique,
        "class_pairing_policy": args.class_pairing_policy,
        "class_reuse_across_pairs": not all_classes_unique,
        "class_pool": args.fc100_class_pool if args.dataset == "fc100" else "all",
        "class_pool_size": len(class_pool),
        "dataset": args.dataset,
        "selected_class_count": int(selected_classes.numel()),
        "complement_class_count": int(complement_classes.numel()),
        "m_query_examples_per_task": args.ways * args.query_shot,
        "loss": "samplewise zero-one classification error",
        "mi_estimator": (
            "unconditional exchangeable pooled discrete plug-in with "
            "support-aware first-order bias correction"
        ),
        "evaluation_adaptation": (
            "deterministic inner adaptation from the stochastic Meta-SGLD "
            "meta-parameter"
        ),
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_mib": peak_memory,
    }
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    summary = bounds.to_dict()
    summary.update(
        {
            "elapsed_seconds": elapsed,
            "peak_gpu_memory_mib": peak_memory,
            "n_tasks": args.n_tasks,
            "query_shot": args.query_shot,
            "m_query_examples_per_task": args.ways * args.query_shot,
            "nm_query": args.n_tasks * args.ways * args.query_shot,
            "seed": args.seed,
            "steps": args.steps,
            "protocol": args.protocol,
            "dataset": args.dataset,
        }
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    complete_path.write_text(
        json.dumps(
            {
                "summary_sha256": hashlib.sha256(
                    (args.output_dir / "summary.json").read_bytes()
                ).hexdigest(),
                "samples_sha256": hashlib.sha256(
                    (args.output_dir / "loss_samples.npz").read_bytes()
                ).hexdigest(),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
