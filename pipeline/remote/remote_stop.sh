#!/usr/bin/env bash
# Stop ONE tag on a node: SIGTERM to the process group recorded in <node>/run/<tag>/pid (the setsid session
# of remote_launch.sh: launcher bash, runner, its spawn workers), SIGKILL after 30 s if anything is left. The pgid
# is only signalled after checking that its leader's command line names this tag's run dir (no pkill patterns,
# no PID-reuse accidents). Finished games stay in out/<tag>/; continue later with remote_launch.sh ... --resume.
#
#   remote/remote_stop.sh <host> <tag>
set -euo pipefail
HOST=${1:?usage: remote_stop.sh <host> <tag>}; TAG=${2:?usage: remote_stop.sh <host> <tag>}
[[ "$TAG" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad tag" >&2; exit 2; }
RUN=${APPML_NODE_DIR:-$HOME/appml-node}/run/$TAG
ssh -o BatchMode=yes -o LogLevel=ERROR "$HOST" bash -s -- "$RUN" 2>/dev/null <<'EOF'
RUN=$1
[ -f "$RUN/pid" ] || { echo "no pid file in $RUN"; exit 1; }
P=$(cat "$RUN/pid")
[[ "$P" =~ ^[0-9]+$ ]] || { echo "bad pid file"; exit 1; }
if ! kill -0 "$P" 2>/dev/null; then echo "tag not running (pgid $P gone)"; exit 0; fi
PG=$(ps -o pgid= -p "$P" | tr -d ' ')
grep -qa -- "$RUN/" "/proc/$P/cmdline" || { echo "pid $P does not belong to $RUN; refusing"; exit 1; }
[ "$PG" = "$P" ] || { echo "pid $P is not its group leader (pgid $PG); refusing"; exit 1; }
echo "stopping pgid $P ($(ps -o pid= -g "$P" | wc -l) processes)"
touch "$RUN/stopped"
kill -TERM -- "-$P" 2>/dev/null || true
for i in $(seq 30); do
  [ "$(ps -o pid= -g "$P" | wc -l)" = 0 ] && { echo "stopped"; exit 0; }
  sleep 1
done
echo "still alive after 30 s; SIGKILL"
kill -KILL -- "-$P" 2>/dev/null || true
sleep 1
echo "left: $(ps -o pid= -g "$P" | wc -l) processes"
EOF
