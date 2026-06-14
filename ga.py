from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import threading
from typing import Iterable
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


_SEED_LOCK = threading.Lock()


@dataclass(frozen=True)
class SearchSpace:
    input_dim: int = 4
    output_dim: int = 3
    max_depth: int = 4
    hidden_width: int = 5
    grid_bits: int = 6
    depth_bits: int = 2
    spline_degree: int = 3

    @property
    def block_shapes(self) -> list[tuple[int, int]]:
        shapes = [(self.input_dim, self.hidden_width)]
        shapes.extend(
            (self.hidden_width, self.hidden_width)
            for _ in range(self.max_depth - 2)
        )
        shapes.append((self.hidden_width, self.output_dim))
        return shapes

    @property
    def topology_bits(self) -> int:
        return int(sum(rows * cols for rows, cols in self.block_shapes))

    @property
    def total_bits(self) -> int:
        return self.topology_bits + self.grid_bits + self.depth_bits


@dataclass
class Dataset:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    feature_min: torch.Tensor
    feature_max: torch.Tensor


@dataclass
class Individual:
    bits: np.ndarray

    def copy(self) -> "Individual":
        return Individual(bits=self.bits.copy())


@dataclass
class DecodedNetwork:
    depth: int
    grid: int
    width: list[int]
    masks: list[np.ndarray]


@dataclass
class Evaluation:
    loss: float
    valid: bool
    active_edges: int
    possible_edges: int
    active_params: int
    depth: int
    grid: int
    edge_curves: list[np.ndarray] | None = None


@dataclass
class GenerationSnapshot:
    generation: int
    best_loss: float
    avg_loss: float
    best_individual: Individual
    best_evaluation: Evaluation
    decoded: DecodedNetwork


def load_demo_dataset(seed: int) -> Dataset:
    """Load Iris, one of the five UCI datasets used in the paper."""
    iris = load_iris()
    x = MinMaxScaler(feature_range=(-1, 1)).fit_transform(iris.data).astype(np.float32)
    y = iris.target.astype(np.int64)

    train_x, val_x, train_y, val_y = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )

    train_x_t = torch.tensor(train_x, dtype=torch.float32)
    val_x_t = torch.tensor(val_x, dtype=torch.float32)
    return Dataset(
        train_x=train_x_t,
        train_y=torch.tensor(train_y, dtype=torch.long),
        val_x=val_x_t,
        val_y=torch.tensor(val_y, dtype=torch.long),
        feature_min=train_x_t.min(dim=0).values,
        feature_max=train_x_t.max(dim=0).values,
    )


def random_individual(space: SearchSpace, rng: np.random.Generator) -> Individual:
    return Individual(bits=rng.integers(0, 2, size=space.total_bits, dtype=np.int8))


def initialize_population(
    space: SearchSpace,
    population_size: int,
    rng: np.random.Generator,
) -> list[Individual]:
    return [random_individual(space, rng) for _ in range(population_size)]


def decode(individual: Individual, space: SearchSpace) -> DecodedNetwork:
    bits = individual.bits.astype(np.int8)
    topology = bits[: space.topology_bits]
    grid_bits = bits[space.topology_bits : space.topology_bits + space.grid_bits]
    depth_bits = bits[-space.depth_bits :]

    grid = _bits_to_int(grid_bits) + 1
    depth = min(_bits_to_int(depth_bits) + 1, space.max_depth)

    blocks = []
    offset = 0
    for rows, cols in space.block_shapes:
        size = rows * cols
        blocks.append(topology[offset : offset + size].reshape(rows, cols))
        offset += size

    if depth == 1:
        direct_bits = topology[: space.input_dim * space.output_dim]
        masks = [direct_bits.reshape(space.input_dim, space.output_dim)]
        width = [space.input_dim, space.output_dim]
    else:
        width = [space.input_dim] + [space.hidden_width] * (depth - 1) + [space.output_dim]
        masks = []
        masks.append(blocks[0])
        for block_index in range(1, depth - 1):
            masks.append(blocks[block_index])
        masks.append(blocks[-1])

    return DecodedNetwork(
        depth=depth,
        grid=grid,
        width=width,
        masks=[mask.astype(bool) for mask in masks],
    )


def is_valid_topology(decoded: DecodedNetwork) -> bool:
    reachable = np.ones(decoded.masks[0].shape[0], dtype=bool)
    for mask in decoded.masks:
        next_reachable = (mask[reachable] > 0).any(axis=0)
        if not next_reachable.any():
            return False
        reachable = next_reachable
    return bool(reachable.any())


def evaluate(
    individual: Individual,
    space: SearchSpace,
    dataset: Dataset,
    fitness_epochs: int = 20,
) -> Evaluation:
    decoded = decode(individual, space)
    active_edges = int(sum(mask.sum() for mask in decoded.masks))
    possible_edges = int(sum(mask.size for mask in decoded.masks))
    valid = is_valid_topology(decoded)

    if not valid:
        return Evaluation(
            loss=float("inf"),
            valid=False,
            active_edges=active_edges,
            possible_edges=possible_edges,
            active_params=count_decoded_active_parameters(decoded, space),
            depth=decoded.depth,
            grid=decoded.grid,
            edge_curves=None,
        )

    edge_curves = None
    active_params = count_decoded_active_parameters(decoded, space)
    valid = True
    try:
        with _SEED_LOCK:
            torch.manual_seed(_seed_from_bits(individual.bits))
            model = TinyKAN(decoded, space, dataset)
        active_params = model.count_active_parameters()
        optimizer = torch.optim.LBFGS(model.parameters(), lr=0.35, max_iter=1)
        min_loss = float("inf")

        for _ in range(fitness_epochs):
            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                logits = model(dataset.train_x)
                loss = F.cross_entropy(logits, dataset.train_y)
                loss.backward()
                return loss

            optimizer.step(closure)
            with torch.no_grad():
                val_logits = model(dataset.val_x)
                val_loss = F.cross_entropy(val_logits, dataset.val_y).item()
                min_loss = min(min_loss, val_loss)
        edge_curves = model.extract_edge_curves()
    except Exception:
        min_loss = float("inf")
        valid = False

    return Evaluation(
        loss=float(min_loss),
        valid=valid,
        active_edges=active_edges,
        possible_edges=possible_edges,
        active_params=active_params,
        depth=decoded.depth,
        grid=decoded.grid,
        edge_curves=edge_curves,
    )


def count_decoded_active_parameters(decoded: DecodedNetwork, space: SearchSpace) -> int:
    active_edges = int(sum(mask.sum() for mask in decoded.masks))
    return int(active_edges * (decoded.grid + space.spline_degree + 1))


def evaluate_population(
    population: Iterable[Individual],
    space: SearchSpace,
    dataset: Dataset,
    fitness_epochs: int,
    cache: dict[bytes, Evaluation] | None = None,
    workers: int = 1,
) -> list[Evaluation]:
    population_list = list(population)
    evaluations: list[Evaluation | None] = [None] * len(population_list)
    missing: list[tuple[int, Individual, bytes]] = []

    for index, individual in enumerate(population_list):
        key = individual.bits.tobytes()
        if cache is not None and key in cache:
            evaluations[index] = cache[key]
            continue

        missing.append((index, individual, key))

    def evaluate_missing(item: tuple[int, Individual, bytes]) -> tuple[int, bytes, Evaluation]:
        index, individual, key = item
        result = evaluate(individual, space, dataset, fitness_epochs=fitness_epochs)
        return index, key, result

    if missing:
        if workers <= 1 or len(missing) == 1:
            results = map(evaluate_missing, missing)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                results = executor.map(evaluate_missing, missing)

        for index, key, result in results:
            evaluations[index] = result
            if cache is not None:
                cache[key] = result

    return [item for item in evaluations if item is not None]


def make_offspring(
    population: list[Individual],
    space: SearchSpace,
    rng: np.random.Generator,
    crossover_rate: float,
    mutation_rate: float,
) -> list[Individual]:
    offspring: list[Individual] = []
    order = rng.permutation(len(population))

    for left in range(0, len(order), 2):
        parent_a = population[int(order[left])]
        parent_b = population[int(order[(left + 1) % len(order)])]
        child_a, child_b = crossover(parent_a, parent_b, space, rng, crossover_rate)
        mutate(child_a, rng, mutation_rate)
        mutate(child_b, rng, mutation_rate)
        offspring.append(child_a)
        if len(offspring) < len(population):
            offspring.append(child_b)

    return offspring


def select_next_population(
    parents: list[Individual],
    parent_evals: list[Evaluation],
    offspring: list[Individual],
    offspring_evals: list[Evaluation],
    population_size: int,
) -> tuple[list[Individual], list[Evaluation]]:
    combined = list(zip(parents, parent_evals)) + list(zip(offspring, offspring_evals))
    combined.sort(key=lambda item: item[1].loss)
    selected = combined[:population_size]
    return (
        [individual.copy() for individual, _ in selected],
        [evaluation for _, evaluation in selected],
    )


def crossover(
    parent_a: Individual,
    parent_b: Individual,
    space: SearchSpace,
    rng: np.random.Generator,
    crossover_rate: float,
) -> tuple[Individual, Individual]:
    child_a = parent_a.copy()
    child_b = parent_b.copy()

    if rng.random() >= crossover_rate:
        return child_a, child_b

    topology_end = space.topology_bits
    topology_swap = rng.random(topology_end) < crossover_rate
    child_a.bits[:topology_end] = np.where(
        topology_swap,
        parent_b.bits[:topology_end],
        parent_a.bits[:topology_end],
    )
    child_b.bits[:topology_end] = np.where(
        topology_swap,
        parent_a.bits[:topology_end],
        parent_b.bits[:topology_end],
    )

    tail_start = topology_end
    tail_len = space.grid_bits + space.depth_bits
    if tail_len > 1:
        point = int(rng.integers(1, tail_len))
        tail_a = parent_a.bits[tail_start:].copy()
        tail_b = parent_b.bits[tail_start:].copy()
        child_a.bits[tail_start + point :] = tail_b[point:]
        child_b.bits[tail_start + point :] = tail_a[point:]

    return child_a, child_b


def mutate(individual: Individual, rng: np.random.Generator, mutation_rate: float) -> None:
    mutation_mask = rng.random(individual.bits.shape) < mutation_rate
    individual.bits[mutation_mask] = 1 - individual.bits[mutation_mask]


class TinyKAN(nn.Module):
    """Small standalone KAN-style model for the paper-aligned demo.

    It follows the paper's fitness pipeline: decode architecture and grid, train
    with LBFGS, then use validation loss. It is intentionally lightweight and
    does not import the referenced repository.
    """

    def __init__(self, decoded: DecodedNetwork, space: SearchSpace, dataset: Dataset):
        super().__init__()
        self.layers = nn.ModuleList()
        bounds = (dataset.feature_min, dataset.feature_max)
        for layer_index, mask in enumerate(decoded.masks):
            layer_bounds = bounds if layer_index == 0 else None
            self.layers.append(
                SplineEdgeLayer(
                    in_features=mask.shape[0],
                    out_features=mask.shape[1],
                    grid=decoded.grid,
                    degree=space.spline_degree,
                    mask=torch.tensor(mask, dtype=torch.float32),
                    bounds=layer_bounds,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def extract_edge_curves(self, samples: int = 32) -> list[np.ndarray]:
        return [layer.edge_curves(samples=samples) for layer in self.layers]

    def count_active_parameters(self) -> int:
        return int(sum(layer.count_active_parameters() for layer in self.layers))


class SplineEdgeLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid: int,
        degree: int,
        mask: torch.Tensor,
        bounds: tuple[torch.Tensor, torch.Tensor] | None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid = grid
        self.degree = degree
        self.n_basis = grid + degree
        self.register_buffer("mask", mask)

        if bounds is None:
            lower = torch.full((in_features,), -2.0)
            upper = torch.full((in_features,), 2.0)
        else:
            lower, upper = bounds
        self.register_buffer("lower", lower.float())
        self.register_buffer("upper", upper.float())
        self.register_buffer(
            "centers",
            torch.linspace(0.0, float(max(1, self.grid)), self.n_basis),
        )

        scale = 0.08 / np.sqrt(max(1, in_features))
        self.coeffs = nn.Parameter(torch.randn(in_features, out_features, self.n_basis) * scale)
        self.base_weight = nn.Parameter(torch.randn(in_features, out_features) * scale)

    def count_active_parameters(self) -> int:
        active_edges = int(self.mask.sum().item())
        return int(active_edges * (self.n_basis + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        basis = self._cubic_bspline_basis(x)
        spline = torch.einsum("bin,ion->bio", basis, self.coeffs)
        base = F.silu(x).unsqueeze(-1) * self.base_weight.unsqueeze(0)
        activations = (spline + base) * self.mask.unsqueeze(0)
        return activations.sum(dim=1)

    def _cubic_bspline_basis(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x - self.lower) / (self.upper - self.lower).clamp_min(1e-6)
        x01 = x01.clamp(0.0, 1.0)
        position = x01 * max(1, self.grid)
        radius = (position.unsqueeze(-1) - self.centers.to(device=x.device, dtype=x.dtype)).abs()
        left = (2.0 / 3.0) - radius.pow(2) + 0.5 * radius.pow(3)
        right = (2.0 - radius).clamp_min(0.0).pow(3) / 6.0
        basis = torch.where(radius < 1.0, left, torch.where(radius < 2.0, right, torch.zeros_like(radius)))
        normalizer = basis.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return basis / normalizer

    def edge_curves(self, samples: int = 32) -> np.ndarray:
        curves = torch.zeros(self.in_features, self.out_features, samples)
        with torch.no_grad():
            for input_index in range(self.in_features):
                x_values = torch.linspace(
                    float(self.lower[input_index]),
                    float(self.upper[input_index]),
                    samples,
                    dtype=self.coeffs.dtype,
                    device=self.coeffs.device,
                )
                basis = self._basis_for_values(
                    x_values,
                    self.lower[input_index].to(device=self.coeffs.device, dtype=self.coeffs.dtype),
                    self.upper[input_index].to(device=self.coeffs.device, dtype=self.coeffs.dtype),
                )
                for output_index in range(self.out_features):
                    spline = basis @ self.coeffs[input_index, output_index]
                    base = F.silu(x_values) * self.base_weight[input_index, output_index]
                    curves[input_index, output_index] = (spline + base).detach().cpu()
        return curves.numpy()

    def _basis_for_values(
        self,
        values: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
    ) -> torch.Tensor:
        x01 = (values - lower) / (upper - lower).clamp_min(1e-6)
        x01 = x01.clamp(0.0, 1.0)
        position = x01 * max(1, self.grid)
        centers = self.centers.to(device=values.device, dtype=values.dtype)
        radius = (position.unsqueeze(-1) - centers).abs()
        left = (2.0 / 3.0) - radius.pow(2) + 0.5 * radius.pow(3)
        right = (2.0 - radius).clamp_min(0.0).pow(3) / 6.0
        basis = torch.where(radius < 1.0, left, torch.where(radius < 2.0, right, torch.zeros_like(radius)))
        return basis / basis.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.astype(int):
        value = (value << 1) | int(bit)
    return int(value)


def _seed_from_bits(bits: np.ndarray) -> int:
    return zlib.crc32(bits.tobytes()) & 0xFFFFFFFF
