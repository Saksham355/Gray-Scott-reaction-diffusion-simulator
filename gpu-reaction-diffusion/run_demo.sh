#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")" && pwd)"
cd "$project_dir"
make
mkdir -p artifacts/demo

./build/reaction_diffusion --preset spots --width 1024 --height 1024 \
  --steps 1200 --seed 17 --patches 28 --sample-every 200 \
  --output artifacts/demo/spots --verify | tee artifacts/demo/spots.log

./build/reaction_diffusion --preset stripes --width 1024 --height 1024 \
  --steps 1200 --seed 31 --patches 28 --sample-every 200 \
  --output artifacts/demo/stripes | tee artifacts/demo/stripes.log

./build/reaction_diffusion --preset waves --width 1024 --height 1024 \
  --steps 1200 --seed 47 --patches 28 --sample-every 200 \
  --output artifacts/demo/waves | tee artifacts/demo/waves.log
