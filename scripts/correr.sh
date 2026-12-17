#!/bin/bash
export JAX_PLATFORMS=cpu PYTHONPATH="$HOME/jax-fem" OPENBLAS_NUM_THREADS=1
exec "$HOME/conda-envs/jax-fem/bin/python" scripts/calcular.py
