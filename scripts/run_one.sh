#!/usr/bin/env bash
set -ex

# The command to run is passed in the environment variable CMD
: "${CMD:?set CMD}"

# Install every time
python -m pip install --upgrade pip

# Pin jax/jaxlib to the image's GPU build, so pip can't replace them with the CPU build.
# Ask for the version pip has on record: jax.__version__ can differ for a JAX built from source.
JAX_VERSION="$(python -c 'from importlib.metadata import version; print(version("jax"))')"
JAXLIB_VERSION="$(python -c 'from importlib.metadata import version; print(version("jaxlib"))')"

# Install only what the image is missing. pip skips anything that is already there.
python -m pip install distrax gymnax chex wandb pillow moviepy imageio \
  "jax==$JAX_VERSION" "jaxlib==$JAXLIB_VERSION"

# Install jaxued itself, without touching any other package
python -m pip install --no-deps -e .

# Fail early if JAX can't see a GPU (e.g. pip swapped in the CPU-only JAX build)
python -c 'import jax; assert jax.default_backend() == "gpu", jax.devices()'

# Run the command for this job
echo "Now starting: $CMD"
bash -c "$CMD"
