# Gray-Scott-reaction-diffusion-simulator
# GPU Reaction-Diffusion Studio

This project simulates the Gray-Scott reaction-diffusion model and turns its
concentration field into images. The main implementation is a **Metal compute
shader** for GPUs. A second implementation uses **PyTorch on CUDA** so the
same experiment can run in an NVIDIA GPU online IDE such as Google Colab. Both
paths expose command-line controls and write PNG images and CSV measurements.

The GPU does the numerical work: each thread updates one image cell from its
eight neighbors. The CPU is used to seed the field, save files, and provide a
reference calculation. The CUDA program **exits if no CUDA GPU is available**;
it does not silently claim a CPU run as GPU evidence.

## What the simulation computes

Each cell stores two concentrations, `U` and `V`. The model combines diffusion,
the reaction `U * V * V`, a feed rate, and a kill rate:

```text
next_U = U + dt * (Du * laplacian(U) - U*V*V + feed*(1-U))
next_V = V + dt * (Dv * laplacian(V) + U*V*V - (feed+kill)*V)
```

The Laplacian uses the center cell with weight `-1`, four direct neighbors
with weight `0.2`, and four diagonal neighbors with weight `0.05`. Edges wrap
around. The GPU and CPU alternate between two buffers so every cell in a step
reads the same previous state. `spots`, `stripes`, and `waves` change the feed
and kill rates; the other constants are `Du=0.16`, `Dv=0.08`, and `dt=1`.

## Files

| Path | Purpose |
| --- | --- |
| `src/main.mm` | Native Metal runner, CPU reference, PNG and CSV export, CLI |
| `shaders/gray_scott.metal` | GPU compute kernel |
| `cuda_torch.py` | CUDA runner for an NVIDIA GPU online IDE; NumPy CPU reference |
| `Makefile` | Compile the Metal program |
| `run_demo.sh` | Run three 1024 × 1024 Metal GPU cases |
| `run_benchmark.sh` | Run the same large case on CPU and Metal GPU |
| `artifacts/demo/` | Existing Metal execution logs, initial/final PNGs, metrics |
| `artifacts/benchmark/` | Existing CPU/GPU comparison logs and outputs |

## Path A: Run in an NVIDIA GPU online IDE

Use this path if your online IDE offers an NVIDIA CUDA GPU. These instructions
use Google Colab as an example. Other online IDEs can run the same Python
commands in a terminal. A CPU-only online IDE cannot produce CUDA GPU proof.

1. **Enable a GPU.** In Colab, open a notebook and choose **Runtime → Change
   runtime type → GPU**. Run `!nvidia-smi` in a cell. If it does not show an
   NVIDIA GPU, change the runtime before proceeding. Colab GPU availability is
   subject to its current resource limits: <https://research.google.com/colaboratory/faq.html>.

2. **Move the code into the IDE.** Before the repository is public, upload
   `cuda_torch.py` using the Colab Files panel. After publishing the repository,
   you can instead run `!git clone YOUR_PUBLIC_REPOSITORY_URL` and change into
   its directory. Only the Python file is needed to run this path.

3. **Install dependencies if needed.** The Python code needs NumPy, Pillow,
   and a CUDA-enabled PyTorch build. In Colab, first check what is installed:

   ```python
   import torch, numpy, PIL
   print("PyTorch:", torch.__version__)


   !python -m pip install numpy pillow
!python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA GPU')"