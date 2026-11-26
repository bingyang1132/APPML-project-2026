#!/usr/bin/env bash
# Pull a tag's game files from a node back to the main server (pull only: nothing is deleted on either side).
#
#   remote/remote_collect.sh <host> <tag> [dest_dir] [--rows-only]
#
#   --rows-only  skip the per-decision logs (<group>.log.jsonl, ~20 KB per game; histories live there, so the
#                step-by-step consistency check needs them); rows, run.json, errors and node files only
#   dest_dir  default $APPML_DATA/remote_in/<host>/<tag>/ (APPML_DATA default <repo>/runs/data); a destination inside
#             games_r1/ or games_r2/ is refused (merge into those deliberately, after checking, never by this tool).
#   Copies out/<tag>/* (<group>.jsonl, .log.jsonl, .jsonl.run.json, errors.jsonl, node.json) and the launcher state
#   run/<tag>/ into <dest>/_node/. Safe while the tag runs (each game is one flushed line; a torn last line is
#   reported and dropped by readers that skip bad JSON); re-run to refresh. Prints per-group counts afterwards.
set -euo pipefail
HOST=${1:?usage: remote_collect.sh <host> <tag> [dest_dir]}; TAG=${2:?usage: remote_collect.sh <host> <tag> [dest_dir]}
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad tag" >&2; exit 2; }
ROWS_ONLY=0; DEST=
for a in "${@:3}"; do case "$a" in --rows-only) ROWS_ONLY=1;; *) DEST=$a;; esac; done
DEST=${DEST:-${APPML_DATA:-$(cd "$(dirname "$0")/../.." && pwd)/runs/data}/remote_in/$HOST/$TAG}
EXCL=(); [ $ROWS_ONLY = 1 ] && EXCL=(--exclude '*.log.jsonl')
REAL=$(realpath -m "$DEST")   # checked before anything is created
case "$REAL/" in
  */games_r1/*|*/games_r2/*) echo "refusing to write into $REAL (games_r1 / games_r2)" >&2; exit 2;;
esac
mkdir -p "$REAL"
N=${APPML_NODE_DIR:-$HOME/appml-node}
SSH="ssh -o BatchMode=yes -o LogLevel=ERROR"
$SSH "$HOST" "test -d $N/out/$TAG" 2>/dev/null || { echo "no out/$TAG on $HOST" >&2; exit 1; }
rsync -a "${EXCL[@]}" -e "$SSH" "$HOST:$N/out/$TAG/" "$REAL/" 2>/dev/null
mkdir -p "$REAL/_node"
rsync -a -e "$SSH" "$HOST:$N/run/$TAG/" "$REAL/_node/" 2>/dev/null
STATE=$("$(dirname "$0")/remote_status.sh" "$HOST" "$TAG" | sed -n '2p' | awk '{print $2}')
python3 - "$REAL" "$STATE" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); tot = 0
for f in sorted(d.glob('*.jsonl')):
    if f.name.endswith('.log.jsonl') or f.name == 'errors.jsonl':
        continue
    ok = err = bad = 0
    for l in open(f):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except ValueError:
            bad += 1; continue
        err += 'error' in r; ok += 'error' not in r
    tot += ok
    print(f'  {f.stem:28s} {ok:5d} games' + (f', {err} error rows' if err else '') + (f', {bad} torn line(s)' if bad else ''))
print(f'collected {tot} games into {d} (tag state on node: {sys.argv[2]})')
EOF
