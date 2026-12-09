#!/bin/bash
# Sends immediate alerts or heartbeats from PACE login/compute nodes over HTTPS
# to the Mac SMS bridge (which texts +18582659936 via Messages.app) and logs locally.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
CDIR="$REPO_DIR/runs/campaign_v9"
mkdir -p "$CDIR"

MODE="${1:-alert}"
ALERT_TOPIC="talisman-v9-alert-9e1d3a5e3a93bde625c9"
HB_TOPIC="talisman-v9-hb-96af8590e79420d4c82d"

if [ "$MODE" = "heartbeat" ]; then
  MSG="${2:-ok}"
  curl -fsS --max-time 8 -X POST "https://ntfy.sh/$HB_TOPIC" \
    -d "$MSG" >/dev/null 2>&1 || true
  exit 0
fi

KEY="${2:-general}"
TEXT="${3:-Talisman v9 PACE alert}"
DONE_FLAG="${4:-0}"
FORCE_FLAG="${5:-0}"

PAYLOAD=$(python3 - "$KEY" "$TEXT" "$DONE_FLAG" "$FORCE_FLAG" <<'EOF'
import json, socket, sys, time
key, text, done_f, force_f = sys.argv[1:5]
print(json.dumps({
    "key": key,
    "text": text,
    "done": done_f == "1",
    "force": force_f == "1",
    "host": socket.gethostname(),
    "ts": int(time.time()),
}))
EOF
)
echo "$PAYLOAD" >> "$CDIR/alerts_outbox.jsonl"
curl -fsS --max-time 10 -X POST "https://ntfy.sh/$ALERT_TOPIC" \
  -H "Priority: urgent" \
  -d "$PAYLOAD" >/dev/null 2>&1 || echo "$(date -Is) warning: ntfy alert post failed: $PAYLOAD" >> "$CDIR/alerts_errors.log"
exit 0
