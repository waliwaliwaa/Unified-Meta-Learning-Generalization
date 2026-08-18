from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from meta_bounds.fc100 import load_fc100_cache
from meta_bounds.omniglot import (
    EpisodeSpec,
    episode_manifest_sha256,
    load_omniglot_cache,
    materialize_episode,
    sample_episode_spec,
)
from meta_bounds.task_splits import chen_omniglot_split
from meta_bounds.torch_gradients import (
    concatenate_task_gradients,
    flatten_gradients,
)
from meta_bounds.trajectory import MultiStepAlternatingBoundTracker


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


# Runtime-safe aliases for the server's Python 3.8. The concrete element types
# remain documented by the function annotations below.
Params = OrderedDict
Gradients = tuple


class OmniglotConvNet(nn.Module):
    """Small normalization-free ConvNet for auditable FOMAML experiments."""

    def __init__(
        self, ways: int, channels: int, input_channels: int = 1
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = input_channels
        for _ in range(4):
            layers.extend(
                [
                    nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
                    nn.GroupNorm(4, channels),
                    nn.ReLU(inplace=False),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels, ways)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        features = torch.nn.functional.adaptive_avg_pool2d(features, 1)
        return self.classifier(features.flatten(1))


def bounded_classification_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Mean ``1 - p(correct class)``, a smooth loss in [0, 1]."""

    probabilities = torch.softmax(logits, dim=-1)
    correct = probabilities.gather(1, labels[:, None]).squeeze(1)
    return torch.mean(1.0 - correct)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator


def named_parameters(model: nn.Module) -> Params:
    return OrderedDict((name, value) for name, value in model.named_parameters())


def randn_like(
    value: torch.Tensor, *, generator: torch.Generator
) -> torch.Tensor:
    return torch.randn(
        value.shape,
        dtype=value.dtype,
        device=value.device,
        generator=generator,
    )


def adapt_parameters(
    model: nn.Module,
    params: Params,
    images: torch.Tensor,
    spec: EpisodeSpec,
    *,
    inner_lr: float,
    inner_steps: int,
    inner_noise_var: float,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[Params, tuple[Gradients, ...], float]:
    support, support_y, _, _ = materialize_episode(images, spec, device=device)
    noise_std = math.sqrt(inner_noise_var)
    adapted = params
    trajectory = []
    support_loss = None
    for _ in range(inner_steps):
        support_logits = functional_call(model, adapted, (support,))
        support_loss = bounded_classification_loss(support_logits, support_y)
        support_gradients = torch.autograd.grad(
            support_loss, tuple(adapted.values())
        )
        trajectory.append(tuple(support_gradients))
        adapted = OrderedDict(
            (
                name,
                (
                    value
                    - inner_lr * gradient
                    + noise_std * randn_like(value, generator=generator)
                )
                .detach()
                .requires_grad_(True),
            )
            for (name, value), gradient in zip(
                adapted.items(), support_gradients
            )
        )
    if support_loss is None:
        raise RuntimeError("inner_steps must be positive")
    return adapted, tuple(trajectory), float(support_loss.detach().item())


def query_metrics(
    model: nn.Module,
    params: Params,
    images: torch.Tensor,
    spec: EpisodeSpec,
    *,
    device: torch.device,
    need_gradients: bool,
) -> tuple[float, float, Gradients | None]:
    _, _, query, query_y = materialize_episode(images, spec, device=device)
    logits = functional_call(model, params, (query,))
    loss = bounded_classification_loss(logits, query_y)
    accuracy = torch.mean((logits.argmax(dim=-1) == query_y).to(torch.float32))
    gradients = (
        tuple(torch.autograd.grad(loss, tuple(params.values())))
        if need_gradients
        else None
    )
    return float(loss.detach().item()), float(accuracy.detach().item()), gradients


def task_quantities(
    model: nn.Module,
    params: Params,
    images: torch.Tensor,
    spec: EpisodeSpec,
    *,
    inner_lr: float,
    inner_steps: int,
    inner_noise_var: float,
    generator: torch.Generator,
    device: torch.device,
    need_query_gradients: bool = True,
) -> tuple[tuple[Gradients, ...], Gradients | None, float, float]:
    adapted, support_trajectory, _ = adapt_parameters(
        model,
        params,
        images,
        spec,
        inner_lr=inner_lr,
        inner_steps=inner_steps,
        inner_noise_var=inner_noise_var,
        generator=generator,
        device=device,
    )
    query_loss, query_accuracy, query_gradients = query_metrics(
        model,
        adapted,
        images,
        spec,
        device=device,
        need_gradients=need_query_gradients,
    )
    return support_trajectory, query_gradients, query_loss, query_accuracy


def mean_gradients(task_gradients: Sequence[Gradients]) -> Gradients:
    if not task_gradients:
        raise ValueError("task_gradients must be non-empty")
    return tuple(
        torch.stack([gradients[index] for gradients in task_gradients]).mean(dim=0)
        for index in range(len(task_gradients[0]))
    )


def sample_batch_specs(
    specs: Sequence[EpisodeSpec],
    batch_size: int,
    generator: torch.Generator,
) -> list[EpisodeSpec]:
    indices = torch.randint(
        low=0,
        high=len(specs),
        size=(batch_size,),
        generator=generator,
    )
    return [specs[int(index)] for index in indices]


def batch_gradients(
    model: nn.Module,
    params: Params,
    images: torch.Tensor,
    specs: Sequence[EpisodeSpec],
    *,
    inner_lr: float,
    inner_steps: int,
    inner_noise_var: float,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[list[tuple[Gradients, ...]], Gradients, float, float]:
    inner_trajectories: list[tuple[Gradients, ...]] = []
    outer_gradients: list[Gradients] = []
    losses = []
    accuracies = []
    for spec in specs:
        inner_trajectory, outer, loss, accuracy = task_quantities(
            model,
            params,
            images,
            spec,
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            inner_noise_var=inner_noise_var,
            generator=generator,
            device=device,
        )
        if outer is None:
            raise RuntimeError("query gradients unexpectedly missing")
        inner_trajectories.append(inner_trajectory)
        outer_gradients.append(outer)
        losses.append(loss)
        accuracies.append(accuracy)
    return (
        inner_trajectories,
        mean_gradients(outer_gradients),
        float(np.mean(losses)),
        float(np.mean(accuracies)),
    )


def evaluate_specs(
    model: nn.Module,
    images: torch.Tensor,
    specs: Sequence[EpisodeSpec],
    *,
    inner_lr: float,
    inner_steps: int,
    inner_noise_var: float,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[float, float]:
    losses = []
    accuracies = []
    params = named_parameters(model)
    for spec in specs:
        _, _, loss, accuracy = task_quantities(
            model,
            params,
            images,
            spec,
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            inner_noise_var=inner_noise_var,
            generator=generator,
            device=device,
            need_query_gradients=False,
        )
        losses.append(loss)
        accuracies.append(accuracy)
    return float(np.mean(losses)), float(np.mean(accuracies))


def estimate_gradient_samples(
    model: nn.Module,
    images: torch.Tensor,
    train_specs: Sequence[EpisodeSpec],
    *,
    meta_batch_size: int,
    inner_lr: float,
    inner_steps: int,
    inner_noise_var: float,
    mc_samples: int,
    data_generator: torch.Generator,
    noise_generator: torch.Generator,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    inner_draws: list[list[torch.Tensor]] = [
        [] for _ in range(inner_steps)
    ]
    outer_draws: list[torch.Tensor] = []
    params = named_parameters(model)
    for _ in range(mc_samples):
        batch = sample_batch_specs(train_specs, meta_batch_size, data_generator)
        inner_trajectories, outer, _, _ = batch_gradients(
            model,
            params,
            images,
            batch,
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            inner_noise_var=inner_noise_var,
            generator=noise_generator,
            device=device,
        )
        for inner_index in range(inner_steps):
            inner_draws[inner_index].append(
                concatenate_task_gradients(
                    [
                        trajectory[inner_index]
                        for trajectory in inner_trajectories
                    ]
                )
            )
        outer_draws.append(flatten_gradients(outer))
    return (
        [torch.stack(samples) for samples in inner_draws],
        torch.stack(outer_draws),
    )


def loss_with_params(
    model: nn.Module,
    params: Params,
    images: torch.Tensor,
    spec: EpisodeSpec,
    *,
    support: bool,
    device: torch.device,
) -> float:
    support_x, support_y, query_x, query_y = materialize_episode(
        images, spec, device=device
    )
    inputs, labels = (support_x, support_y) if support else (query_x, query_y)
    return float(
        bounded_classification_loss(
            functional_call(model, params, (inputs,)), labels
        )
        .detach()
        .item()
    )


def deterministic_adapted_query_loss(
    model: nn.Module,
    params: Params,
    images: torch.Tensor,
    spec: EpisodeSpec,
    *,
    inner_lr: float,
    inner_steps: int,
    generator: torch.Generator,
    device: torch.device,
) -> float:
    adapted, _, _ = adapt_parameters(
        model,
        params,
        images,
        spec,
        inner_lr=inner_lr,
        inner_steps=inner_steps,
        inner_noise_var=0.0,
        generator=generator,
        device=device,
    )
    return loss_with_params(
        model, adapted, images, spec, support=False, device=device
    )


def binary_selector_information_nats(accuracy: float) -> float:
    """Binary-symmetric-channel proxy from a fixed membership attack."""

    error = min(max(1.0 - float(accuracy), 0.0), 0.5)
    if error == 0.0:
        return math.log(2.0)
    entropy = -error * math.log(error) - (1.0 - error) * math.log(1.0 - error)
    return max(math.log(2.0) - entropy, 0.0)


def estimate_two_step_cmi_proxy(
    model: nn.Module,
    images: torch.Tensor,
    train_specs: Sequence[EpisodeSpec],
    *,
    inner_lr: float,
    inner_steps: int,
    outer_lr: float,
    samples: int,
    data_generator: torch.Generator,
    noise_generator: torch.Generator,
    device: torch.device,
) -> dict[str, float]:
    """Loss-membership sensitivity proxy at the base and meta levels.

    At each level, a fair bit selects one of two episodes. A single noiseless
    update is applied to the selected candidate, and a fixed attack predicts
    the selector from which candidate has lower post-update loss. The
    binary-channel information is a diagnostic proxy, not the exact two-step
    CMI upper bound, because the full training trajectory is not retrained for
    every supersample selector mask.
    """

    inner_correct = 0
    outer_correct = 0
    params = named_parameters(model)
    for _ in range(samples):
        pair = sample_batch_specs(train_specs, 2, data_generator)
        selector = int(
            torch.randint(0, 2, size=(1,), generator=data_generator).item()
        )

        adapted, _, _ = adapt_parameters(
            model,
            params,
            images,
            pair[selector],
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            inner_noise_var=0.0,
            generator=noise_generator,
            device=device,
        )
        inner_losses = [
            loss_with_params(
                model, adapted, images, candidate, support=True, device=device
            )
            for candidate in pair
        ]
        inner_correct += int(int(np.argmin(inner_losses)) == selector)

        _, selected_outer, _, _ = batch_gradients(
            model,
            params,
            images,
            [pair[selector]],
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            inner_noise_var=0.0,
            generator=noise_generator,
            device=device,
        )
        updated = OrderedDict(
            (
                name,
                (value - outer_lr * gradient).detach().requires_grad_(True),
            )
            for (name, value), gradient in zip(params.items(), selected_outer)
        )
        outer_losses = [
            deterministic_adapted_query_loss(
                model,
                updated,
                images,
                candidate,
                inner_lr=inner_lr,
                inner_steps=inner_steps,
                generator=noise_generator,
                device=device,
            )
            for candidate in pair
        ]
        outer_correct += int(int(np.argmin(outer_losses)) == selector)

    inner_accuracy = inner_correct / samples
    outer_accuracy = outer_correct / samples
    inner_mi = binary_selector_information_nats(inner_accuracy)
    outer_mi = binary_selector_information_nats(outer_accuracy)
    return {
        "inner_selector_accuracy": inner_accuracy,
        "outer_selector_accuracy": outer_accuracy,
        "inner_information_nats": inner_mi,
        "outer_information_nats": outer_mi,
        "total_information_nats": inner_mi + outer_mi,
    }


def make_episode_specs(
    pool: Sequence[int],
    count: int,
    *,
    ways: int,
    support_shot: int,
    query_shot: int,
    examples_per_class: int,
    generator: torch.Generator,
) -> list[EpisodeSpec]:
    return [
        sample_episode_spec(
            pool,
            ways=ways,
            support_shot=support_shot,
            query_shot=query_shot,
            examples_per_class=examples_per_class,
            generator=generator,
        )
        for _ in range(count)
    ]


def write_history(path: Path, records: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_history(path: Path, records: list[dict[str, float]]) -> None:
    steps = [row["step"] for row in records]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].plot(
        steps, [row["empirical_risk"] for row in records], marker="o", label="train tasks"
    )
    axes[0].plot(
        steps, [row["population_risk"] for row in records], marker="o", label="held-out tasks"
    )
    axes[0].plot(
        steps, [row["observed_gap"] for row in records], marker="o", label="observed gap"
    )
    axes[0].set(xlabel="outer update", ylabel="bounded loss", title="Meta-generalization")
    axes[0].legend()

    curves = [
        ("observed_gap", "observed gap"),
        ("covariance_bound", "covariance log-det"),
        ("chen_norm_bound", "Chen norm"),
        ("chen_incoherence_bound", "Chen incoherence"),
        ("two_step_cmi_proxy", "two-step CMI proxy"),
    ]
    for field, label in curves:
        axes[1].plot(steps, [row[field] for row in records], marker="o", label=label)
    axes[1].set(
        xlabel="outer update",
        ylabel="cumulative estimate",
        title="Five reviewer-requested trajectories",
    )
    # The Chen norm curves can be two orders of magnitude above the
    # covariance and loss/CMI curves; a log axis keeps all five visible.
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> tuple[list[dict[str, float]], dict[str, object]]:
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    data_generator = torch.Generator(device="cpu").manual_seed(args.seed + 11)
    train_noise_generator = device_generator(device, args.seed + 29)
    measure_noise_generator = device_generator(device, args.seed + 47)

    if args.dataset == "omniglot":
        cache_path = args.cache_path or default_cache_path("omniglot")
        store = load_omniglot_cache(cache_path)
        split = chen_omniglot_split(store.class_ids)
        episode_images = store.images
        train_pool = list(range(1200))
        test_pool = list(range(1200, 1623))
    else:
        cache_path = args.cache_path or default_cache_path("fc100")
        store = load_fc100_cache(cache_path)
        split = store.task_split()
        # The shared materializer inverts Omniglot's white background. Pre-
        # invert FC100 once so the two inversions cancel and yield x / 255.
        episode_images = 255 - store.images
        train_pool = list(store.train_indices)
        test_pool = list(store.test_indices)
    examples_per_class = int(episode_images.shape[1])
    train_specs = make_episode_specs(
        train_pool,
        args.n_train_episodes,
        ways=args.ways,
        support_shot=args.shot,
        query_shot=args.query_shot,
        examples_per_class=examples_per_class,
        generator=data_generator,
    )
    test_specs = make_episode_specs(
        test_pool,
        args.n_eval_episodes,
        ways=args.ways,
        support_shot=args.shot,
        query_shot=args.query_shot,
        examples_per_class=examples_per_class,
        generator=data_generator,
    )
    empirical_specs = train_specs[: min(args.n_eval_episodes, len(train_specs))]

    model = OmniglotConvNet(
        args.ways,
        args.channels,
        input_channels=int(episode_images.shape[2]),
    ).to(device)
    tracker = MultiStepAlternatingBoundTracker(
        n_tasks=len(train_specs), m_query=args.ways * args.query_shot
    )
    # The Gaussian update convention is W <- W - eta*g + N(0, sigma^2 I).
    # Chen's inverse-temperature coefficient is eta^2 / (2 sigma^2).
    inner_coefficient = args.inner_lr**2 / (2.0 * args.inner_noise_var)
    outer_coefficient = args.outer_lr**2 / (2.0 * args.outer_noise_var)
    cumulative_cmi_nats = 0.0
    records: list[dict[str, float]] = []
    start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, args.steps + 1):
        batch = sample_batch_specs(train_specs, args.meta_batch_size, data_generator)
        params = named_parameters(model)
        _, outer_gradients, _, _ = batch_gradients(
            model,
            params,
            episode_images,
            batch,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            inner_noise_var=args.inner_noise_var,
            generator=train_noise_generator,
            device=device,
        )
        outer_noise_std = math.sqrt(args.outer_noise_var)
        with torch.no_grad():
            for parameter, gradient in zip(model.parameters(), outer_gradients):
                parameter.add_(-args.outer_lr * gradient)
                parameter.add_(
                    outer_noise_std
                    * randn_like(parameter, generator=train_noise_generator)
                )

        if step % args.measure_every != 0 and step != args.steps:
            continue
        step_weight = (
            args.measure_every
            if step % args.measure_every == 0
            else step % args.measure_every
        )
        inner_samples, outer_samples = estimate_gradient_samples(
            model,
            episode_images,
            train_specs,
            meta_batch_size=args.meta_batch_size,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            inner_noise_var=args.inner_noise_var,
            mc_samples=args.mc_samples,
            data_generator=data_generator,
            noise_generator=measure_noise_generator,
            device=device,
        )
        estimate = tracker.add(
            step=step,
            inner_samples=inner_samples,
            outer_samples=outer_samples,
            inner_coefficient=inner_coefficient,
            outer_coefficient=outer_coefficient,
            step_weight=step_weight,
        )
        eval_generator = device_generator(device, args.seed + 1000 + step)
        empirical_risk, empirical_accuracy = evaluate_specs(
            model,
            episode_images,
            empirical_specs,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            inner_noise_var=args.inner_noise_var,
            generator=eval_generator,
            device=device,
        )
        population_risk, population_accuracy = evaluate_specs(
            model,
            episode_images,
            test_specs,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            inner_noise_var=args.inner_noise_var,
            generator=eval_generator,
            device=device,
        )
        cmi = estimate_two_step_cmi_proxy(
            model,
            episode_images,
            train_specs,
            inner_lr=args.inner_lr,
            inner_steps=args.inner_steps,
            outer_lr=args.outer_lr,
            samples=args.cmi_samples,
            data_generator=data_generator,
            noise_generator=measure_noise_generator,
            device=device,
        )
        cumulative_cmi_nats += step_weight * cmi["total_information_nats"]
        cmi_proxy = math.sqrt(
            2.0
            * max(cumulative_cmi_nats, 0.0)
            / (len(train_specs) * args.ways * args.query_shot)
        )
        peak_memory = (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        )
        record = {
            "step": float(step),
            "empirical_risk": empirical_risk,
            "population_risk": population_risk,
            "signed_gap": population_risk - empirical_risk,
            "observed_gap": abs(population_risk - empirical_risk),
            "empirical_accuracy": empirical_accuracy,
            "population_accuracy": population_accuracy,
            "covariance_bound": estimate.covariance_bound,
            "chen_norm_bound": estimate.gradient_second_moment_proxy,
            "chen_incoherence_bound": estimate.trace_relaxation,
            "two_step_cmi_proxy": cmi_proxy,
            "inner_selector_accuracy": cmi["inner_selector_accuracy"],
            "outer_selector_accuracy": cmi["outer_selector_accuracy"],
            "two_step_information_increment_nats": cmi[
                "total_information_nats"
            ],
            "inner_logdet": sum(value.logdet for value in estimate.inner),
            "outer_logdet": estimate.outer.logdet,
            "inner_covariance_trace": sum(
                value.covariance_trace for value in estimate.inner
            ),
            "outer_covariance_trace": estimate.outer.covariance_trace,
            "inner_second_moment": sum(
                value.second_moment for value in estimate.inner
            ),
            "outer_second_moment": estimate.outer.second_moment,
            "inner_rank": float(
                sum(value.empirical_rank for value in estimate.inner)
            ),
            "outer_rank": float(estimate.outer.empirical_rank),
            "mc_samples": float(args.mc_samples),
            "elapsed_seconds": time.time() - start_time,
            "peak_gpu_memory_mib": peak_memory,
        }
        records.append(record)
        with (args.output_dir / "trajectory.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        checkpoint_dir = args.output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "step": step,
            "model_state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "record": record,
            "seed": args.seed,
            "train_episode_manifest_sha256": episode_manifest_sha256(
                train_specs
            ),
            "test_episode_manifest_sha256": episode_manifest_sha256(test_specs),
        }
        torch.save(checkpoint, checkpoint_dir / f"step-{step:06d}.pt")
        print(json.dumps(record, sort_keys=True), flush=True)

    metadata: dict[str, object] = {
        "class_split_sha256": split.manifest_sha256,
        "train_episode_manifest_sha256": episode_manifest_sha256(train_specs),
        "test_episode_manifest_sha256": episode_manifest_sha256(test_specs),
        "model_parameter_count": sum(value.numel() for value in model.parameters()),
        "method": "first-order MAML / Meta-SGLD",
        "dataset": args.dataset,
        "cache_path": str(cache_path),
        "inner_steps": args.inner_steps,
        "loss": "mean(1 - p_correct), bounded in [0,1]",
        "covariance_label": "Theorem 19 Monte Carlo plug-in estimate",
        "chen_coefficient": "learning_rate^2 / (2 * update_noise_variance)",
        "two_step_label": (
            "loss-membership sensitivity proxy; not an exact two-step CMI bound"
        ),
    }
    return records, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=["omniglot", "fc100"], default="omniglot"
    )
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ways", type=int, default=5)
    parser.add_argument("--shot", type=int, choices=[1, 5], default=1)
    parser.add_argument("--query-shot", type=int, default=5)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--measure-every", type=int, default=10)
    parser.add_argument("--n-train-episodes", type=int, default=128)
    parser.add_argument("--n-eval-episodes", type=int, default=40)
    parser.add_argument("--meta-batch-size", type=int, default=4)
    parser.add_argument("--mc-samples", type=int, default=8)
    parser.add_argument("--cmi-samples", type=int, default=8)
    parser.add_argument("--inner-lr", type=float, default=0.2)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--outer-lr", type=float, default=0.01)
    parser.add_argument("--inner-noise-var", type=float, default=1e-5)
    parser.add_argument("--outer-noise-var", type=float, default=1e-6)
    args = parser.parse_args()
    if args.inner_noise_var <= 0 or args.outer_noise_var <= 0:
        parser.error("positive SGLD noise variances are required")
    if args.mc_samples < 2:
        parser.error("mc-samples must be at least two")
    if args.cmi_samples <= 0 or args.meta_batch_size <= 0:
        parser.error("cmi-samples and meta-batch-size must be positive")
    if args.inner_steps <= 0:
        parser.error("inner-steps must be positive")
    if args.channels % 4 != 0:
        parser.error("channels must be divisible by four for GroupNorm")
    if args.steps <= 0 or args.measure_every <= 0:
        parser.error("steps and measure-every must be positive")
    if args.n_eval_episodes > args.n_train_episodes:
        parser.error("n-eval-episodes cannot exceed n-train-episodes")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, metadata = run(args)
    write_history(args.output_dir / "history.csv", records)
    plot_history(args.output_dir / "five_trajectories.png", records)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(records[-1], indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
