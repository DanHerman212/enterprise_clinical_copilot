#!/usr/bin/env bash
# scale_cloud_run.sh — toggle Cloud Run min-instances between 1 (working) and 0 (idle)
# for agent, mcp-server, and danielmherman.
set -euo pipefail

PROJECT="${GCP_PROJECT:-trim-icon-498815-a0}"
REGION="${GCP_REGION:-us-east1}"
SERVICES=(agent mcp-server danielmherman)

usage() {
  cat <<'EOF'
Usage: scripts/scale_cloud_run.sh <1|up|on|work|0|down|off|idle|status>

Commands:
  1 | up | on | work     Set --min-instances=1 on agent, mcp-server, danielmherman
  0 | down | off | idle  Set --min-instances=0 on agent, mcp-server, danielmherman
  status                 Show current min-instances for the three services

Environment overrides:
  GCP_PROJECT (default: trim-icon-498815-a0)
  GCP_REGION  (default: us-east1)
EOF
}

print_status() {
  gcloud run services list \
    --project="$PROJECT" \
    --region="$REGION" \
    --filter="metadata.name:(agent OR mcp-server OR danielmherman)" \
    --format='table(metadata.name,metadata.labels."cloud.googleapis.com/location",spec.template.metadata.annotations."autoscaling.knative.dev/minScale":label=MIN_INSTANCES)'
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
  1|up|on|work)
    MIN_INSTANCES=1
    ;;
  0|down|off|idle)
    MIN_INSTANCES=0
    ;;
  *)
    echo "Unknown argument: $1" >&2
    usage >&2
    exit 1
    ;;
esac

echo "Scaling (${SERVICES[*]}) to --min-instances=${MIN_INSTANCES} in ${PROJECT} (${REGION})..."

pids=()
logs=()
for svc in "${SERVICES[@]}"; do
  log_file="/tmp/scale_cloud_run_${svc}.log"
  logs+=("$log_file")
  gcloud run services update "$svc" \
    --region="$REGION" \
    --project="$PROJECT" \
    --min-instances="$MIN_INSTANCES" \
    --quiet >"$log_file" 2>&1 &
  pids+=($!)
done

failed=0
for i in "${!SERVICES[@]}"; do
  svc="${SERVICES[$i]}"
  pid="${pids[$i]}"
  log_file="${logs[$i]}"
  if wait "$pid"; then
    echo "  [ok] ${svc} -> min-instances=${MIN_INSTANCES}"
  else
    echo "  [failed] ${svc} (see ${log_file}):" >&2
    tail -n 20 "$log_file" >&2 || true
    failed=1
  fi
done

echo
print_status
exit "$failed"
