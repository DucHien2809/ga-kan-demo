from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ga import DecodedNetwork, GenerationSnapshot, SearchSpace


NODE_COLORS = {
    "input": "#2f6f8f",
    "hidden": "#6f6ac9",
    "output": "#d46b3c",
}
GIF_MAX_WIDTH = 900


def render_frame(
    snapshot: GenerationSnapshot,
    history: list[GenerationSnapshot],
    space: SearchSpace,
    output_path: Path,
    total_generations: int,
    show_edge_curves: bool = False,
) -> None:
    fig = plt.figure(figsize=(14, 8), facecolor="#fbfaf7")
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[2.35, 1.0],
        height_ratios=[1.0, 0.95],
        wspace=0.18,
        hspace=0.22,
    )

    ax_network = fig.add_subplot(grid[:, 0])
    ax_curve = fig.add_subplot(grid[0, 1])
    ax_stats = fig.add_subplot(grid[1, 1])

    draw_network(
        ax_network,
        snapshot.decoded,
        snapshot.best_evaluation.edge_curves if show_edge_curves else None,
    )
    draw_loss_curve(ax_curve, history, total_generations)
    draw_stats_panel(ax_stats, snapshot, space)

    fig.suptitle(
        "GA-KAN Paper Pipeline Demo",
        fontsize=18,
        fontweight="bold",
        color="#202124",
        y=0.965,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def draw_network(
    ax: plt.Axes,
    decoded: DecodedNetwork,
    edge_curves: list[np.ndarray] | None = None,
) -> None:
    positions = _node_positions(decoded.width)

    ax.set_facecolor("#fbfaf7")
    ax.axis("off")
    ax.set_title(
        f"Decoded KAN width: {decoded.width} (depth={decoded.depth})",
        loc="left",
        fontsize=13,
        fontweight="bold",
        color="#252525",
        pad=12,
    )

    for layer_index, mask in enumerate(decoded.masks):
        for src in range(mask.shape[0]):
            for dst in range(mask.shape[1]):
                x0, y0 = positions[(layer_index, src)]
                x1, y1 = positions[(layer_index + 1, dst)]
                active = bool(mask[src, dst])
                if active:
                    color = "#20866c"
                    width = 2.6
                    alpha = 0.84
                    zorder = 2
                else:
                    color = "#d7d4cf"
                    width = 0.45
                    alpha = 0.16
                    zorder = 1
                ax.plot(
                    [x0, x1],
                    [y0, y1],
                    color=color,
                    linewidth=width,
                    alpha=alpha,
                    zorder=zorder,
                )
                if active and edge_curves is not None and layer_index < len(edge_curves):
                    curve_block = edge_curves[layer_index]
                    if src < curve_block.shape[0] and dst < curve_block.shape[1]:
                        draw_edge_function(
                            ax,
                            x0,
                            y0,
                            x1,
                            y1,
                            curve_block[src, dst],
                        )

    for layer_index, layer_size in enumerate(decoded.width):
        kind = _layer_kind(layer_index, len(decoded.width))
        color = NODE_COLORS[kind]
        for node_index in range(layer_size):
            x, y = positions[(layer_index, node_index)]
            ax.scatter(
                [x],
                [y],
                s=520 if kind != "hidden" else 470,
                color=color,
                edgecolors="#202124",
                linewidths=1.25,
                zorder=5,
            )
            ax.text(
                x,
                y,
                _node_label(kind, layer_index, node_index),
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                fontweight="bold",
                zorder=6,
            )

    for layer_index, layer_size in enumerate(decoded.width):
        x = layer_index / max(1, len(decoded.width) - 1)
        if layer_index == 0:
            label = "Input"
        elif layer_index == len(decoded.width) - 1:
            label = "Output"
        else:
            label = f"Hidden {layer_index}"
        ax.text(
            x,
            -0.09,
            f"{label}\n{layer_size} nodes",
            ha="center",
            va="top",
            fontsize=9,
            color="#3b3b3b",
        )

    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.14, 1.1)


def draw_loss_curve(
    ax: plt.Axes,
    history: list[GenerationSnapshot],
    total_generations: int,
) -> None:
    generations = [item.generation for item in history]
    best_values = np.array([item.best_loss for item in history], dtype=float)
    avg_values = np.array([item.avg_loss for item in history], dtype=float)

    finite_values = np.concatenate([best_values[np.isfinite(best_values)], avg_values[np.isfinite(avg_values)]])
    if finite_values.size == 0:
        finite_values = np.array([0.0, 1.0])
    y_min = max(0.0, float(finite_values.min()) * 0.9)
    y_max = max(float(finite_values.max()) * 1.08, y_min + 0.2)

    ax.set_facecolor("#ffffff")
    ax.plot(generations, avg_values, color="#9c8f7a", linewidth=1.6, label="Population avg")
    ax.plot(generations, best_values, color="#1d7f64", linewidth=2.6, label="Best so far")
    ax.fill_between(generations, best_values, color="#1d7f64", alpha=0.12)
    ax.set_xlim(0, max(1, total_generations - 1))
    ax.set_ylim(y_min, y_max)
    ax.set_title("Fitness evaluation", loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Validation loss")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def draw_stats_panel(
    ax: plt.Axes,
    snapshot: GenerationSnapshot,
    space: SearchSpace,
) -> None:
    ax.set_facecolor("#ffffff")
    ax.axis("off")

    evaluation = snapshot.best_evaluation
    lines = [
        "Dataset         Iris",
        f"Generation      {snapshot.generation:03d}",
        f"Best val loss   {_format_loss(snapshot.best_loss)}",
        f"Decoded depth   {evaluation.depth}",
        f"Decoded grid    {evaluation.grid}",
        f"Width           {snapshot.decoded.width}",
        f"Active edges    {evaluation.active_edges}/{evaluation.possible_edges}",
        f"Active params   {evaluation.active_params}",
        f"Valid path      {'yes' if evaluation.valid else 'no'}",
        f"Depth meaning   {evaluation.depth} KAN layer(s)",
        "",
        f"Max depth       {space.max_depth}",
        f"Hidden neurons  {space.hidden_width}",
        f"Chromosome bits {space.total_bits}",
        f"Connection bits {space.topology_bits}",
        f"Grid bits       {space.grid_bits}",
        f"Depth bits      {space.depth_bits}",
        "",
        "Note: depth=1 is input-output KAN.",
        "Edges are learnable spline functions.",
    ]

    ax.text(
        0.03,
        0.96,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
        color="#222222",
    )


def build_gif(frame_paths: list[Path], gif_path: Path, fps: int = 7) -> None:
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    paths = list(frame_paths)
    if not paths:
        raise ValueError("No frames available for GIF export.")

    duration_ms = max(125, int(round(1000 / max(1, fps))))
    frames = [_load_gif_frame(path) for path in paths]
    target_size = frames[0].size
    frames = [
        frame if frame.size == target_size else frame.resize(target_size, Image.Resampling.LANCZOS)
        for frame in frames
    ]

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=[duration_ms] * len(frames),
        loop=0,
        disposal=2,
        optimize=False,
    )


def _load_gif_frame(frame_path: Path) -> Image.Image:
    with Image.open(frame_path) as image:
        frame = image.convert("RGB")
        if frame.width <= GIF_MAX_WIDTH:
            return frame.copy()

        scale = GIF_MAX_WIDTH / frame.width
        size = (GIF_MAX_WIDTH, max(1, int(round(frame.height * scale))))
        return frame.resize(size, Image.Resampling.LANCZOS)


def render_edge_functions_frame(
    snapshot: GenerationSnapshot,
    output_path: Path,
    max_functions: int = 24,
) -> None:
    curves = snapshot.best_evaluation.edge_curves
    if not curves:
        _render_empty_edge_functions(snapshot, output_path)
        return

    items = []
    for layer_index, (mask, curve_block) in enumerate(zip(snapshot.decoded.masks, curves)):
        for src in range(mask.shape[0]):
            for dst in range(mask.shape[1]):
                if mask[src, dst]:
                    items.append((layer_index, src, dst, curve_block[src, dst]))

    if not items:
        _render_empty_edge_functions(snapshot, output_path)
        return

    shown = items[:max_functions]
    n_cols = 4
    n_rows = int(np.ceil(len(shown) / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(13.5, max(4.0, 2.05 * n_rows)),
        facecolor="#fbfaf7",
        squeeze=False,
    )
    fig.suptitle(
        f"Learned Edge Functions phi_ij(x) - Generation {snapshot.generation:03d}",
        fontsize=17,
        fontweight="bold",
        color="#202124",
        y=0.98,
    )

    for ax in axes.ravel():
        ax.set_visible(False)

    for ax, (layer_index, src, dst, curve) in zip(axes.ravel(), shown):
        ax.set_visible(True)
        curve = np.asarray(curve, dtype=float)
        x_values = np.linspace(-1.0, 1.0, curve.size)
        ax.plot(x_values, curve, color="#1d7f64", linewidth=2.0)
        ax.axhline(0.0, color="#bdb6aa", linewidth=0.8)
        ax.set_title(
            f"L{layer_index}: n{src + 1} -> n{dst + 1}",
            fontsize=10,
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.32)
        ax.tick_params(labelsize=8)
        ax.set_xlabel("x", fontsize=8)
        ax.set_ylabel("phi(x)", fontsize=8)

    if len(items) > max_functions:
        axes.ravel()[-1].set_visible(True)
        axes.ravel()[-1].axis("off")
        axes.ravel()[-1].text(
            0.5,
            0.5,
            f"+ {len(items) - max_functions} more active edge functions",
            ha="center",
            va="center",
            fontsize=11,
            color="#5f5a52",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _render_empty_edge_functions(snapshot: GenerationSnapshot, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#fbfaf7")
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"No active edge functions to display for generation {snapshot.generation:03d}.",
        ha="center",
        va="center",
        fontsize=13,
        color="#5f5a52",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _node_positions(widths: list[int]) -> dict[tuple[int, int], tuple[float, float]]:
    positions: dict[tuple[int, int], tuple[float, float]] = {}
    n_layers = len(widths)

    for layer_index, layer_size in enumerate(widths):
        x = layer_index / max(1, n_layers - 1)
        if layer_size == 1:
            y_values = np.array([0.5])
        else:
            y_values = np.linspace(0.08, 0.92, layer_size)

        for node_index, y in enumerate(y_values[::-1]):
            positions[(layer_index, node_index)] = (float(x), float(y))

    return positions


def _layer_kind(layer_index: int, n_layers: int) -> str:
    if layer_index == 0:
        return "input"
    if layer_index == n_layers - 1:
        return "output"
    return "hidden"


def _node_label(kind: str, layer_index: int, node_index: int) -> str:
    if kind == "input":
        return f"x{node_index + 1}"
    if kind == "output":
        return f"y{node_index + 1}"
    return f"h{layer_index}.{node_index + 1}"


def _format_loss(value: float) -> str:
    if not np.isfinite(value):
        return "inf"
    return f"{value:.4f}"


def draw_edge_function(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    curve: np.ndarray,
) -> None:
    curve = np.asarray(curve, dtype=float)
    if curve.size < 2 or not np.isfinite(curve).any():
        return

    curve = np.nan_to_num(curve, nan=0.0, posinf=0.0, neginf=0.0)
    curve = curve - float(np.mean(curve))
    max_abs = float(np.max(np.abs(curve)))
    if max_abs > 1e-8:
        curve = curve / max_abs

    dx = x1 - x0
    dy = y1 - y0
    length = float(np.hypot(dx, dy))
    if length < 1e-8:
        return

    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    midx, midy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    along_scale = min(0.055, max(0.025, length * 0.09))
    perp_scale = 0.022
    t_values = np.linspace(-1.0, 1.0, curve.size)

    xs = midx + t_values * along_scale * ux + curve * perp_scale * px
    ys = midy + t_values * along_scale * uy + curve * perp_scale * py

    ax.plot(xs, ys, color="#fbfaf7", linewidth=3.4, alpha=0.9, zorder=7)
    ax.plot(xs, ys, color="#292f36", linewidth=1.1, alpha=0.92, zorder=8)
