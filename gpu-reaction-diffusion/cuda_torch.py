#!/usr/bin/env python3
"""Run the same Gray-Scott model on an NVIDIA CUDA GPU in an online IDE.

The Metal implementation is the primary, verified native build. This PyTorch
version lets a reviewer run the model in Google Colab or another CUDA runtime.
It requires a real CUDA device for --backend cuda and never falls back silently.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image


PRESETS = {
    "spots": (0.0367, 0.0649),
    "stripes": (0.0220, 0.0510),
    "waves": (0.0140, 0.0540),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU Gray-Scott pattern simulator")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--patches", type=int, default=20)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--preset", choices=PRESETS, default="spots")
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", default="artifacts/cuda_run")
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    if min(options.width, options.height) < 8:
        parser.error("width and height must be at least 8")
    if options.width * options.height > 16_777_216:
        parser.error("image size must be at most 16M pixels")
    if min(options.steps, options.patches, options.sample_every) < 1:
        parser.error("steps, patches, and sample interval must be positive")
    return options


def initial_state(width: int, height: int, seed: int, patches: int) -> np.ndarray:
    state = np.zeros((2, height, width), dtype=np.float32)
    state[0] = 1.0
    generator = np.random.default_rng(seed)
    for _ in range(patches):
        center_x = int(generator.integers(width))
        center_y = int(generator.integers(height))
        radius = int(generator.integers(4, 12))
        ys = (np.arange(center_y - radius, center_y + radius + 1) % height)
        xs = (np.arange(center_x - radius, center_x + radius + 1) % width)
        state[0][np.ix_(ys, xs)] = 0.5
        state[1][np.ix_(ys, xs)] = 0.25
    return state


def laplacian_numpy(state: np.ndarray) -> np.ndarray:
    cardinal = (np.roll(state, 1, axis=1) + np.roll(state, -1, axis=1)
                + np.roll(state, 1, axis=2) + np.roll(state, -1, axis=2))
    diagonal = (np.roll(state, (1, 1), axis=(1, 2))
                + np.roll(state, (1, -1), axis=(1, 2))
                + np.roll(state, (-1, 1), axis=(1, 2))
                + np.roll(state, (-1, -1), axis=(1, 2)))
    return -state + 0.2 * cardinal + 0.05 * diagonal


def step_numpy(state: np.ndarray, feed: float, kill: float) -> np.ndarray:
    laplacian = laplacian_numpy(state)
    u, v = state
    reaction = u * v * v
    return np.stack((
        np.clip(u + 0.16 * laplacian[0] - reaction + feed * (1 - u), 0, 1),
        np.clip(v + 0.08 * laplacian[1] + reaction - (feed + kill) * v, 0, 1),
    )).astype(np.float32)


def step_torch(state, feed: float, kill: float):
    import torch

    cardinal = (torch.roll(state, 1, 1) + torch.roll(state, -1, 1)
                + torch.roll(state, 1, 2) + torch.roll(state, -1, 2))
    diagonal = (torch.roll(state, (1, 1), (1, 2))
                + torch.roll(state, (1, -1), (1, 2))
                + torch.roll(state, (-1, 1), (1, 2))
                + torch.roll(state, (-1, -1), (1, 2)))
    laplacian = -state + 0.2 * cardinal + 0.05 * diagonal
    u, v = state[0], state[1]
    reaction = u * v * v
    return torch.stack((
        (u + 0.16 * laplacian[0] - reaction + feed * (1 - u)).clamp(0, 1),
        (v + 0.08 * laplacian[1] + reaction - (feed + kill) * v).clamp(0, 1),
    ))


def metrics(state: np.ndarray, step: int) -> tuple[int, float, float, float]:
    v = state[1]
    return step, float(v.mean()), float(v.max()), float((v > 0.1).mean())


def save_png(state: np.ndarray, path: Path) -> None:
    value = np.clip(state[1] * 2.5, 0, 1)
    glow = np.sqrt(value)
    pixels = np.empty((*value.shape, 3), dtype=np.uint8)
    pixels[:, :, 0] = 12 + 237 * glow
    pixels[:, :, 1] = 18 + 176 * value
    pixels[:, :, 2] = 40 + 123 * (1 - value)
    Image.fromarray(pixels).save(path)


def verify_cuda(torch_module) -> None:
    initial = initial_state(64, 64, 17, 4)
    cpu = initial.copy()
    gpu = torch_module.from_numpy(initial).to("cuda")
    for _ in range(20):
        cpu = step_numpy(cpu, *PRESETS["spots"])
        gpu = step_torch(gpu, *PRESETS["spots"])
    difference = float(np.max(np.abs(cpu - gpu.cpu().numpy())))
    print(f"Verification: CPU/CUDA max absolute error after 20 steps = {difference:.8g} (limit 0.0001)")
    if difference > 1e-4:
        raise RuntimeError("CUDA and NumPy reference disagree")


def main() -> None:
    options = arguments()
    prefix = Path(options.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    feed, kill = PRESETS[options.preset]
    initial = initial_state(options.width, options.height, options.seed, options.patches)
    save_png(initial, Path(f"{prefix}_initial.png"))
    rows = [metrics(initial, 0)]

    if options.backend == "cuda":
        try:
            import torch
        except ImportError as error:
            raise SystemExit("PyTorch is required: pip install torch") from error
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU available. Enable a GPU runtime in the online IDE.")
        if options.verify:
            verify_cuda(torch)
        device_name = torch.cuda.get_device_name(0)
        state = torch.from_numpy(initial).to("cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for step in range(1, options.steps + 1):
                state = step_torch(state, feed, kill)
                if step % options.sample_every == 0 or step == options.steps:
                    rows.append(metrics(state.cpu().numpy(), step))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        final = state.cpu().numpy()
    else:
        device_name = "NumPy CPU reference"
        state = initial.copy()
        start = time.perf_counter()
        for step in range(1, options.steps + 1):
            state = step_numpy(state, feed, kill)
            if step % options.sample_every == 0 or step == options.steps:
                rows.append(metrics(state, step))
        seconds = time.perf_counter() - start
        final = state

    save_png(final, Path(f"{prefix}_final.png"))
    with Path(f"{prefix}_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "mean_v", "max_v", "active_fraction"))
        writer.writerows(rows)
    print(f"Backend: {options.backend}")
    print(f"Device: {device_name}")
    print(f"Preset: {options.preset} (feed={feed}, kill={kill})")
    print(f"Image: {options.width} x {options.height}")
    print(f"Steps: {options.steps}")
    print(f"Seed: {options.seed}, patches: {options.patches}")
    print(f"Simulation seconds: {seconds:.3f}")
    print(f"Cell updates: {options.width * options.height * options.steps}")
    print(f"Final mean V: {rows[-1][1]:.6f}")
    print(f"Final active fraction: {rows[-1][3]:.6f}")
    print(f"Artifacts prefix: {prefix}")


if __name__ == "__main__":
    main()
