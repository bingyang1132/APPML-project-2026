#!/usr/bin/env bash
# Progress of the launched tags on a node: state (RUNNING / DONE / EXITED rc / STOPPED / DEAD), games done per
# group vs the plan, errors, process count of the tag's process group, last runner.log line, node load and disk.
#
#   remote/remote_status.sh <host> [tag ...]
set -euo pipefail
HOST=${1:?usage: remote_status.sh <host> [tag ...]}; shift
N=${APPML_NODE_DIR:-$HOME/appml-node}
EXPR=$N/repo/pipeline
ssh -o BatchMode=yes -o LogLevel=ERROR "$HOST" "APPML_NODE_DIR=$N python3 $EXPR/remote/node_status.py $*" 2>/dev/null
