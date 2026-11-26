#!/usr/bin/env bash
# Runs ON a remote node (copied there by sync_node.sh --setup): installs a private Python into
# $APPML_NODE_DIR/env (default $HOME/appml-node/env) with the versions the main server's game runs use (2026-11-25):
#   python 3.12.14 (conda-forge h5f976f7_3_cpython), numpy 2.3.4 (pip wheel), torch 2.13.0 (CPU wheel instead of
#   +cu129), pytest 9.1.1.  No sudo, nothing outside the node dir, package caches removed at the end.
# Expects <node dir>/micromamba.tar.bz2 (copied by sync_node.sh). Idempotent: an existing env is kept.
set -euo pipefail
N=${APPML_NODE_DIR:-$HOME/appml-node}
export MAMBA_ROOT_PREFIX=$N/mamba XDG_CACHE_HOME=$N/cache PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# never see (or install into) a per-user site-packages of the home directory
export PYTHONNOUSERSITE=1 PIP_USER=0
cd "$N"
if [ ! -x "$N/bin/micromamba" ]; then
  tar -xjf "$N/micromamba.tar.bz2" -C "$N" bin/micromamba
fi
MM="$N/bin/micromamba"
if [ ! -x "$N/env/bin/python" ]; then
  "$MM" create -y -r "$N/mamba" -p "$N/env" -c conda-forge --override-channels \
      'python=3.12.14=h5f976f7_3_cpython' pip \
    || "$MM" create -y -r "$N/mamba" -p "$N/env" -c conda-forge --override-channels 'python=3.12.14' pip
fi
PY="$N/env/bin/python"
"$PY" -m pip install --no-cache-dir 'numpy==2.3.4' 'pytest==9.1.1'
"$PY" -m pip install --no-cache-dir 'torch==2.13.0' --index-url https://download.pytorch.org/whl/cpu
"$MM" clean -a -y >/dev/null 2>&1 || true
rm -rf "$N/mamba/pkgs" "$N/cache"
"$PY" -c 'import sys, numpy, torch; print(sys.version.split()[0], numpy.__version__, torch.__version__, torch.backends.cpu.get_cpu_capability())'
du -sh "$N/env"
