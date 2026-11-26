# Sourced on a CPU node before any run (remote_launch.sh does it). Never sourced on the main server.
# Node layout: $APPML_NODE_DIR (default $HOME/appml-node), see remote/README.md.
N=${APPML_NODE_DIR:-$HOME/appml-node}
export APPML_NODE_DIR="$N"
export PATH="$N/env/bin:$PATH"
export PY="$N/env/bin/python"
export TS_ENV_DIR="$N/repo/third_party/ts-env"
export APPML_DEVICE=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="$N/cache" TORCH_HOME="$N/cache/torch" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PIP_NO_CACHE_DIR=1
# determinism knobs: none by default, see remote/README.md "Cross-machine consistency"
