from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from ga import (
    GenerationSnapshot,
    SearchSpace,
    decode,
    evaluate_population,
    initialize_population,
    load_demo_dataset,
    make_offspring,
    select_next_population,
)
from visualize import build_gif, render_edge_functions_frame, render_frame


def run_demo(args: argparse.Namespace) -> tuple[Path | None, Path, Path, float]:
    rng = np.random.default_rng(args.seed)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(max(1, getattr(args, "torch_threads", 1)))

    try:
        gif_path, frames_dir, edge_functions_dir, final_loss = _run_demo_impl(args, rng)
    finally:
        torch.set_num_threads(previous_threads)

    return gif_path, frames_dir, edge_functions_dir, final_loss


def _run_demo_impl(
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> tuple[Path | None, Path, Path, float]:
    space = SearchSpace()
    dataset = load_demo_dataset(args.seed)
    population = initialize_population(space, args.population, rng)
    workers = getattr(args, "workers", 1)

    output_dir = Path(args.output_dir)
    frames_dir = output_dir / "frames"
    edge_functions_dir = output_dir / "edge_functions"
    if frames_dir.exists() and not args.keep_frames:
        shutil.rmtree(frames_dir)
    if edge_functions_dir.exists() and not args.keep_frames:
        shutil.rmtree(edge_functions_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    edge_functions_dir.mkdir(parents=True, exist_ok=True)

    history: list[GenerationSnapshot] = []
    frame_paths: list[Path] = []
    best_individual = None
    best_evaluation = None
    fitness_cache = {}
    evaluations = evaluate_population(
        population,
        space,
        dataset,
        fitness_epochs=args.fitness_epochs,
        cache=fitness_cache,
        workers=workers,
    )

    for generation in range(args.generations):
        finite_losses = [item.loss for item in evaluations if np.isfinite(item.loss)]
        avg_loss = float(np.mean(finite_losses)) if finite_losses else float("inf")
        current_best_index = max(
            range(len(population)),
            key=lambda index: -evaluations[index].loss,
        )
        current_best = population[current_best_index]
        current_eval = evaluations[current_best_index]

        if best_evaluation is None or current_eval.loss < best_evaluation.loss:
            best_individual = current_best.copy()
            best_evaluation = current_eval

        if best_individual is None or best_evaluation is None:
            raise RuntimeError("Population evaluation failed.")

        snapshot = GenerationSnapshot(
            generation=generation,
            best_loss=best_evaluation.loss,
            avg_loss=avg_loss,
            best_individual=best_individual.copy(),
            best_evaluation=best_evaluation,
            decoded=decode(best_individual, space),
        )
        history.append(snapshot)

        should_render = generation % args.render_every == 0 or generation == args.generations - 1
        if should_render:
            frame_path = frames_dir / f"frame_{generation:03d}.png"
            render_frame(
                snapshot=snapshot,
                history=history,
                space=space,
                output_path=frame_path,
                total_generations=args.generations,
            )
            frame_paths.append(frame_path)
            edge_frame_path = edge_functions_dir / f"edge_{generation:03d}.png"
            render_edge_functions_frame(
                snapshot=snapshot,
                output_path=edge_frame_path,
            )

        if generation < args.generations - 1:
            offspring = make_offspring(
                population=population,
                space=space,
                rng=rng,
                crossover_rate=args.crossover_rate,
                mutation_rate=args.mutation_rate,
            )
            offspring_evals = evaluate_population(
                offspring,
                space,
                dataset,
                fitness_epochs=args.fitness_epochs,
                cache=fitness_cache,
                workers=workers,
            )
            population, evaluations = select_next_population(
                parents=population,
                parent_evals=evaluations,
                offspring=offspring,
                offspring_evals=offspring_evals,
                population_size=args.population,
            )

    gif_path = None
    if not args.skip_gif:
        gif_path = output_dir / args.gif_name
        build_gif(frame_paths, gif_path, fps=args.fps)

    final_loss = best_evaluation.loss if best_evaluation is not None else float("inf")
    return gif_path, frames_dir, edge_functions_dir, float(final_loss)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone GA network-search visualization demo."
    )
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--fps", type=int, default=7)
    parser.add_argument("--render-every", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="ga_network_demo/outputs")
    parser.add_argument("--gif-name", type=str, default="ga_network_search.gif")
    parser.add_argument("--skip-gif", action="store_true")
    parser.add_argument("--keep-frames", action="store_true")

    parser.add_argument("--crossover-rate", type=float, default=0.9)
    parser.add_argument("--mutation-rate", type=float, default=0.5)
    parser.add_argument("--fitness-epochs", type=int, default=5)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gif_path, frames_dir, edge_functions_dir, _ = run_demo(args)

    print("GA network demo complete.")
    print(f"Frames: {frames_dir}")
    print(f"Edge functions: {edge_functions_dir}")
    if gif_path is not None:
        print(f"GIF:    {gif_path}")


if __name__ == "__main__":
    main()
