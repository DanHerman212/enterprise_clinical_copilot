#!/usr/bin/env bash
# scale_cloud_sql.sh — switch the Cloud SQL PostgreSQL tier for danielmherman-db
# between idle/holiday, small, and full-production sizes (in place, zero data loss).
#
# Usage:
#   scripts/scale_cloud_sql.sh idle|micro    -> db-f1-micro       (~$0.30/day, 25 conns)
#   scripts/scale_cloud_sql.sh small         -> db-g1-small       (~$0.85/day, 50 conns)
#   scripts/scale_cloud_sql.sh prod|work     -> db-custom-1-3840  (~$1.67/day, 100 conns)
#   scripts/scale_cloud_sql.sh status        -> show current tier, state, and flags
set -euo pipefail

PROJECT="${GCP_PROJECT:-trim-icon-498815-a0}"
INSTANCE="${CLOUDSQL_INSTANCE:-danielmherman-db}"
SITE_URL="${SITE_URL:-https://www.danielmherman.com/}"

usage() {
  cat <<'EOF'
Usage: scripts/scale_cloud_sql.sh <idle|micro|small|prod|work|status>

Commands:
  idle | micro   Set tier to db-f1-micro (~$0.30/day, 25 connections)
  small          Set tier to db-g1-small (~$0.85/day, 50 connections)
  prod | work    Set tier to db-custom-1-3840 (~$1.67/day, 100 connections)
  status         Show current instance tier, state, and database flags

Environment overrides:
  GCP_PROJECT        (default: trim-icon-498815-a0)
  CLOUDSQL_INSTANCE  (default: danielmherman-db)
  SITE_URL           (default: https://www.danielmherman.com/)
EOF
}

print_status() {
  gcloud sql instances describe "$INSTANCE" \
    --project="$PROJECT" \
    --format='yaml(name,settings.tier,state,settings.databaseFlags)'
}

verify_site() {
  echo "=== Verifying $SITE_URL ==="
  local code=000
  for attempt in $(seq 1 6); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 "$SITE_URL" || true)"
    echo "  attempt ${attempt}/6 -> HTTP ${code}"
    if [[ "$code" == "200" ]]; then
      return 0
    fi
    sleep 5
  done
  echo "ERROR: $SITE_URL did not return HTTP 200 (last: $code)" >&2
  return 1
}

if [[ $# -ne 1 ]]; then
  usage >&2
  exit 1
fi

case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
  status)
    print_status
    exit 0
    ;;
  idle|micro)
    TARGET_TIER="db-f1-micro"
    ;;
  small)
    TARGET_TIER="db-g1-small"
    ;;
  prod|work)
    TARGET_TIER="db-custom-1-3840"
    ;;
  *)
    echo "Unknown argument: $1" >&2
    usage >&2
    exit 1
    ;;
esac

CURRENT_TIER="$(gcloud sql instances describe "$INSTANCE" \
  --project="$PROJECT" \
  --format='value(settings.tier)')"

if [[ "$CURRENT_TIER" == "$TARGET_TIER" ]]; then
  echo "$INSTANCE is already on tier $TARGET_TIER — no restart needed."
  print_status
  exit 0
fi

echo "Patching $INSTANCE in $PROJECT: $CURRENT_TIER -> $TARGET_TIER (brief ~2-5 min restart)..."
gcloud sql instances patch "$INSTANCE" \
  --tier="$TARGET_TIER" \
  --project="$PROJECT" \
  --quiet

echo
print_status
echo
verify_site
