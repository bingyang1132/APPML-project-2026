#!/usr/bin/env bash
# Sync engine + pipeline code + checkpoints from the main server to a CPU node's local disk ($APPML_NODE_DIR,
# default $HOME/appml-node).
#
#   remote/sync_node.sh <host> [--setup] [--ckpt GLOB]... [--all-ckpts] [--engine-commit SHA] [--ref-commit SHA]
#
#   --setup          also (re)run remote/setup_node.sh there (private python 3.12.14 / numpy 2.3.4 / torch 2.13.0 CPU)
#   --ckpt GLOB      extra checkpoint dirs under $APPML_CKPT_OUT (default <repo>/runs/checkpoints; default selection
#                    r1_* r2_*); repeatable. The shipped <repo>/checkpoints/ are always synced.
#   --all-ckpts      every checkpoint dir under $APPML_CKPT_OUT (mind the node's disk)
#   --engine-commit  ts-env commit to check out there (default: HEAD of <repo>/third_party/ts-env, the pinned 544e59a)
#   --ref-commit     also check out this commit as the reference engine <node>/ts-env-ref (e.g. dd93090, the
#                    pre-fast-engine release, for same-node engine audits; remote_launch.sh --engine ref)
#
# Layout on the node (plans are rewritten <repo>/ -> <node>/repo/ by remote_launch.sh):
#   <node>/env/                         python (setup_node.sh)
#   <node>/repo/third_party/ts-env/     git clone (from a bundle of the main server's checkout), detached at the commit
#   <node>/ts-env-ref/                  same, detached at --ref-commit (optional)
#   <node>/repo/pipeline/               code only (*.py, tests, remote/), no data / results / analysis / train
#   <node>/repo/checkpoints/<name>/     the shipped checkpoints (model.json + value.pt)
#   <node>/repo/runs/checkpoints/<name>/  trained checkpoints (additive, never deleted)
#   <node>/out/<tag>/  <node>/run/<tag>/  runner output / launcher state (remote_launch.sh)
# Re-run after any code or checkpoint change on the main server. Code is mirrored with --delete (inside pipeline/
# only); checkpoints are only added / updated. Checkpoints named in plans must live under <repo>/ so that the plan
# rewrite finds them.
set -euo pipefail
HOST=${1:?usage: sync_node.sh <host> [--setup] [--ckpt GLOB]... [--all-ckpts] [--engine-commit SHA] [--ref-commit SHA]}; shift
SETUP=0; CKPTS=(); ALL=0; COMMIT=; REFC=
while [ $# -gt 0 ]; do
  case "$1" in
    --setup) SETUP=1;;
    --ckpt) CKPTS+=("$2"); shift;;
    --all-ckpts) ALL=1;;
    --engine-commit) COMMIT=$2; shift;;
    --ref-commit) REFC=$2; shift;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac; shift
done
REPO=$(cd "$(dirname "$0")/../.." && pwd)
EXP=$REPO/pipeline
CK=${APPML_CKPT_OUT:-$REPO/runs/checkpoints}
ENGINE=$REPO/third_party/ts-env
N=${APPML_NODE_DIR:-$HOME/appml-node}
RE=$N/repo
TMP=$(mktemp -d "${TMPDIR:-/tmp}/appml_sync.XXXXXX"); trap 'rm -rf "$TMP"' EXIT
SSH="ssh -o BatchMode=yes -o LogLevel=ERROR"
q() { $SSH "$HOST" "$@" 2>/dev/null; }

COMMIT=${COMMIT:-$(git -C "$ENGINE" rev-parse HEAD)}
if [ -n "$(git -C "$ENGINE" status --porcelain --untracked-files=no -- twilight)" ]; then
  echo "WARNING: $ENGINE has uncommitted changes in twilight/; the node gets commit $COMMIT, not the working tree" >&2
fi
q "mkdir -p $N $RE/pipeline $RE/checkpoints $RE/runs/checkpoints $RE/third_party $N/out $N/run"

if [ $SETUP = 1 ]; then
  [ -f "$TMP/mm.tar.bz2" ] || curl -sSL -o "$TMP/mm.tar.bz2" https://micro.mamba.pm/api/micromamba/linux-64/latest
  rsync -a -e "$SSH" "$TMP/mm.tar.bz2" "$HOST:$N/micromamba.tar.bz2"
  rsync -a -e "$SSH" "$EXP/remote/setup_node.sh" "$HOST:$N/setup_node.sh"
  q "APPML_NODE_DIR=$N bash $N/setup_node.sh"
fi

# ---- engines: bundle of the main server's ts-env repo (all refs) -> one clone per engine there, detached, clean
git -C "$ENGINE" bundle create "$TMP/ts-env.bundle" --all >/dev/null 2>&1
rsync -a -e "$SSH" "$TMP/ts-env.bundle" "$HOST:$N/ts-env.bundle"
sync_engine() {  # <dir on the node> <commit>
  local D=$1 C=$2
  q "set -e; if [ ! -d $D/.git ]; then git clone -q --no-checkout $N/ts-env.bundle $D; else git -C $D fetch -q $N/ts-env.bundle '+refs/*:refs/remotes/bundle/*'; fi
     git -C $D -c advice.detachedHead=false checkout -q --force --detach $C
     git -C $D clean -q -fdx -e __pycache__"
  local GOT; GOT=$(q "git -C $D rev-parse HEAD; git -C $D status --porcelain --untracked-files=no | wc -l" | tr '\n' ' ')
  echo "engine $D on $HOST: $GOT(want $C, 0 = clean)"
  case "$GOT" in "$C 0 ") ;; *) echo "ENGINE MISMATCH on $HOST ($D)" >&2; exit 1;; esac
}
sync_engine "$RE/third_party/ts-env" "$COMMIT"
if [ -n "$REFC" ]; then
  REFC=$(git -C "$ENGINE" rev-parse "$REFC")
  sync_engine "$N/ts-env-ref" "$REFC"
fi
q "rm -f $N/ts-env.bundle"

# ---- pipeline code (no data, results, caches)
rsync -a --delete -e "$SSH" \
  --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude 'safe_greedy/results/' \
  --exclude 'analysis/' --exclude 'train/' \
  --exclude '*.jsonl' --exclude '*.npz' --exclude '*.npy' --exclude '*.pt' --exclude '*.log' --exclude '*.out' \
  "$EXP/" "$HOST:$RE/pipeline/"

# ---- checkpoints (model.json + weights only; additive): the shipped ones, then the selected trained ones
rsync -a -e "$SSH" --include '*/' --include 'model.json' --include '*.pt' --exclude '*' \
  "$REPO/checkpoints/" "$HOST:$RE/checkpoints/"
SEL=()
if [ -d "$CK" ]; then
  cd "$CK"
  if [ $ALL = 1 ]; then SEL=(*/); else for g in 'r1_*' 'r2_*' "${CKPTS[@]}"; do for d in $g; do [ -d "$d" ] && SEL+=("$d/"); done; done; fi
  [ ${#SEL[@]} -gt 0 ] && rsync -a -R -e "$SSH" --include '*/' --include 'model.json' --include '*.pt' --include '*.txt' \
    --include '*.joblib' --include '*.npz' --exclude '*' "${SEL[@]}" "$HOST:$RE/runs/checkpoints/"
fi
echo "checkpoints on $HOST: $(q "ls $RE/checkpoints $RE/runs/checkpoints | wc -l") entries (${#SEL[@]} trained dirs selected now)"

# ---- record what was synced
STAMP="$(date '+%F %T') from $(hostname): engine ts-env $COMMIT, reference ${REFC:-none}, code sha256 of *.py: $(cd "$EXP" && find . -name '*.py' -not -path '*/__pycache__/*' -not -path './analysis/*' -not -path './train/*' | sort | xargs sha256sum | sha256sum | cut -c1-16)"
q "echo '$STAMP' > $N/SYNCED; df -h $N | tail -1; du -sh $N"
echo "$STAMP"
