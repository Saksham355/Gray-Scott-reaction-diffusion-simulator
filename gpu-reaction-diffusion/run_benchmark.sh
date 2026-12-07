#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$project_dir"
make
mkdir -p artifacts/benchmark

for backend in cpu gpu; do
  ./build/reaction_diffusion --backend "$backend" --preset stripes \
    --width 1024 --height 1024 --steps 1200 --seed 31 --patches 28 \
    --sample-every 200 --output "artifacts/benchmark/${backend}" \
    | tee "artifacts/benchmark/${backend}.log"
done
