#!/usr/bin/env bash
# Start a game plan on a CPU node, detached (setsid + nohup: survives the ssh session).
#
#   remote/remote_launch.sh <host> <plan.json> <tag> [--resume] [--workers N] [--nice N] [--engine pinned|ref|DIR]
#                           [--runner r1|search] [--env VAR=VAL]... [-- <extra runner args, e.g. --interleave --prune 5>]
#
#   runner   r1 (default) = agent/run_games_r1.py, search = search/run_search.py: the same runner and per-game logic
#            as on the main server, called through remote/node_run.py. Runner defaults apply unless given
#            after `--` (r1: prune 10, k 4, salt a, safe_greedy_static completer / scorer / mask opponent).
#   engine   pinned (default; alias perf) = <node>/repo/third_party/ts-env, the fast engine 544e59a (Game.clone
#            resumes from replay checkpoints, ~10x less CPU, step-identical to dd93090); ref = <node>/ts-env-ref
#            (sync_node.sh --ref-commit, e.g. dd93090, for same-node audits); or an absolute dir on the node.
#            Also settable as APPML_ENGINE=pinned|ref|DIR in the caller's environment.
#   workers  default: eda01 20, eda02 20 (measured optimum, see README), nice 0; others 8
#   --env    extra environment for the runner on the node (e.g. a determinism knob), repeatable
#
# The plan is rewritten (every string <repo>/... -> <node>/repo/..., node dir = $APPML_NODE_DIR, default
# $HOME/appml-node) and copied to <node>/run/<tag>/plan.json; output goes to <node>/out/<tag>/ on the node's own
# disk. State in <node>/run/<tag>/: plan.json, launch.json, pid (= process group id), runner.log, exit_code (when
# the runner has exited), stopped (remote_stop.sh). --resume continues a tag: games already finished are skipped
# (the runner's own --resume); without --resume an existing tag is refused.
set -euo pipefail
usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 3 ] || usage
HOST=$1 PLAN=$2 TAG=$3; shift 3
RESUME=0 WORKERS= NICE= RUNNER=r1 ENGINE_SEL=${APPML_ENGINE:-pinned} EXTRA_ENV=() RARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --resume) RESUME=1;;
    --workers) WORKERS=$2; shift;;
    --nice) NICE=$2; shift;;
    --engine) ENGINE_SEL=$2; shift;;
    --runner) RUNNER=$2; shift;;
    --env) EXTRA_ENV+=("$2"); shift;;
    --) shift; RARGS=("$@"); break;;
    *) echo "unknown arg $1" >&2; usage;;
  esac; shift
done
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "tag must match [A-Za-z0-9._-]+" >&2; exit 2; }
[ -f "$PLAN" ] || { echo "no plan $PLAN" >&2; exit 2; }
case "$RUNNER" in r1|search) ;; *) echo "runner must be r1 or search" >&2; exit 2;; esac
case "$HOST" in
  eda01) WORKERS=${WORKERS:-20}; NICE=${NICE:-0};;
  eda02) WORKERS=${WORKERS:-20}; NICE=${NICE:-0};;
  *)     WORKERS=${WORKERS:-8};  NICE=${NICE:-10};;
esac
REPO=$(cd "$(dirname "$0")/../.." && pwd)
N=${APPML_NODE_DIR:-$HOME/appml-node}
RE=$N/repo
EXPR=$RE/pipeline
case "$ENGINE_SEL" in
  pinned|perf) ENG=$RE/third_party/ts-env;;
  ref)  ENG=$N/ts-env-ref;;
  /*)   ENG=$ENGINE_SEL;;
  *) echo "engine must be pinned, ref or an absolute dir" >&2; exit 2;;
esac
for kv in "${EXTRA_ENV[@]}"; do [[ "$kv" =~ ^[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.,/:=+-]*$ ]] || { echo "bad --env $kv" >&2; exit 2; }; done
SSH="ssh -o BatchMode=yes -o LogLevel=ERROR"
q() { $SSH "$HOST" "$@" 2>/dev/null; }
RUN=$N/run/$TAG OUT=$N/out/$TAG

# refuse a live tag; refuse an existing tag without --resume
STATE=$(q "if [ -f $RUN/pid ] && kill -0 \$(cat $RUN/pid) 2>/dev/null; then echo live; elif [ -d $RUN ] || [ -d $OUT ]; then echo exists; else echo new; fi")
[ "$STATE" = live ] && { echo "tag $TAG is running on $HOST (pid $(q "cat $RUN/pid")); stop it first" >&2; exit 1; }
[ "$STATE" = exists ] && [ $RESUME = 0 ] && { echo "tag $TAG exists on $HOST; use --resume or another tag" >&2; exit 1; }
q "test -x $N/env/bin/python && test -f $ENG/twilight/__init__.py" || { echo "node $HOST not set up or no engine $ENG (run sync_node.sh)" >&2; exit 1; }

TMP=$(mktemp -d "${TMPDIR:-/tmp}/appml_launch.XXXXXX"); trap 'rm -rf "$TMP"' EXIT
python3 - "$PLAN" "$TMP/plan.json" "$REPO/" "$RE/" <<'EOF'
import json, sys
OLD, NEW = sys.argv[3], sys.argv[4]
def fix(x):
    if isinstance(x, str):
        return x.replace(OLD, NEW)
    if isinstance(x, list):
        return [fix(v) for v in x]
    if isinstance(x, dict):
        return {k: fix(v) for k, v in x.items()}
    return x
plan = json.load(open(sys.argv[1]))
json.dump(fix(plan), open(sys.argv[2], 'w'), indent=1)
print(f'plan: {len(plan)} groups, {sum(2 * g.get("games", 0) for g in plan)} games (both sides)', file=sys.stderr)
EOF
q "mkdir -p $RUN $OUT"
rsync -a -e "$SSH" "$TMP/plan.json" "$HOST:$RUN/plan.json"
RA=""; for a in "${RARGS[@]}"; do RA+=" $(printf '%q' "$a")"; done
[ $RESUME = 1 ] && RA+=" --resume"
EE=""; for kv in "${EXTRA_ENV[@]}"; do EE+=" export $kv;"; done
CMD="export APPML_NODE_DIR=$N; source $EXPR/remote/node_env.sh; export TS_ENV_DIR=$ENG;$EE cd $EXPR; rm -f $RUN/exit_code $RUN/stopped; echo \$\$ > $RUN/pid; \
nice -n $NICE \$PY remote/node_run.py --runner $RUNNER --plan $RUN/plan.json --out-dir $OUT --workers $WORKERS$RA; \
echo \$? > $RUN/exit_code"
python3 - "$TMP/launch.json" <<EOF
import json, sys, time, socket
json.dump({'host': '$HOST', 'tag': '$TAG', 'plan_src': '$(realpath "$PLAN")', 'runner': '$RUNNER', 'engine': '$ENG',
           'workers': $WORKERS, 'nice': $NICE, 'resume': bool($RESUME), 'extra_env': '${EXTRA_ENV[*]:-}',
           'runner_args': '${RARGS[*]:-}', 'launched_from': socket.gethostname(), 'time': time.strftime('%F %T')},
          open(sys.argv[1], 'w'), indent=1)
EOF
rsync -a -e "$SSH" "$TMP/launch.json" "$HOST:$RUN/launch.$(date +%Y%m%d_%H%M%S).json"
# (the redirections must sit on the backgrounded command itself, or ssh waits for the channel to close)
q "cd $N; setsid nohup bash -c $(printf '%q' "$CMD") >> $RUN/runner.log 2>&1 < /dev/null &"
sleep 8
PID=$(q "cat $RUN/pid 2>/dev/null")
if [ -n "$PID" ] && q "kill -0 $PID"; then
  echo "launched $TAG on $HOST: pgid $PID, $WORKERS workers, nice $NICE, engine $ENG, out $OUT"
  q "tail -3 $RUN/runner.log"
else
  echo "launch of $TAG on $HOST FAILED; runner.log:" >&2; q "tail -20 $RUN/runner.log" >&2; exit 1
fi
