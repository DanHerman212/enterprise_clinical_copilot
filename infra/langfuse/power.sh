#!/usr/bin/env bash
# power.sh — cleanly stop, start, or inspect the Langfuse data-plane VM
# (`langfuse-data`) and its Cloud Monitoring alert policy.
#
# Stopping the VM stops the ~$3.21/day e2-standard-4 compute charge while
# retaining the 50 GB Balanced PD (~$0.16/day) with all ClickHouse traces,
# MinIO event/media blobs, Redis state, and /opt/langfuse/.env intact.
#
# Usage:
#   infra/langfuse/power.sh up|on|start
#   infra/langfuse/power.sh down|off|stop
#   infra/langfuse/power.sh status
set -euo pipefail

PROJECT="${GCP_PROJECT:-trim-icon-498815-a0}"
REGION="${GCP_REGION:-us-east1}"
ZONE="${GCP_ZONE:-us-east1-b}"
VM="${LANGFUSE_VM:-langfuse-data}"
WEB_SERVICE="${LANGFUSE_WEB_SERVICE:-langfuse-web}"
REMOTE="/opt/langfuse"
EXPECTED_IP="${LANGFUSE_VM_IP:-10.142.0.3}"
ALERT_POLICY="${LANGFUSE_ALERT_POLICY:-projects/${PROJECT}/alertPolicies/9811254580458671437}"
DOMAIN="${LANGFUSE_DOMAIN:-observability.danielmherman.com}"

usage() {
  cat <<'EOF'
Usage: infra/langfuse/power.sh <up|on|start|down|off|stop|status>

Commands:
  up | on | start     Start VM, verify internal IP, start Compose stack, wait for
                      ClickHouse, restore langfuse-web ingress to all, wait for
                      Langfuse health, then re-enable alert policy
  down | off | stop   Disable alert policy, restrict langfuse-web ingress to
                      internal (blocks uptime-check cold starts), cleanly stop
                      Compose stack so ClickHouse flushes to disk, then stop VM
                      (keeps disk/data)
  status              Show VM state, internal IP, alert policy state,
                      langfuse-web ingress, and container statuses when running

Environment overrides:
  GCP_PROJECT           (default: trim-icon-498815-a0)
  GCP_REGION            (default: us-east1)
  GCP_ZONE              (default: us-east1-b)
  LANGFUSE_VM           (default: langfuse-data)
  LANGFUSE_WEB_SERVICE  (default: langfuse-web)
  LANGFUSE_VM_IP        (default: 10.142.0.3)
  LANGFUSE_ALERT_POLICY (default: projects/<project>/alertPolicies/9811254580458671437)
  LANGFUSE_DOMAIN       (default: observability.danielmherman.com)
EOF
}

vm_status() {
  gcloud compute instances describe "$VM" \
    --zone="$ZONE" \
    --project="$PROJECT" \
    --format='value(status)'
}

vm_internal_ip() {
  gcloud compute instances describe "$VM" \
    --zone="$ZONE" \
    --project="$PROJECT" \
    --format='value(networkInterfaces[0].networkIP)'
}

ssh_vm() {
  gcloud compute ssh "$VM" \
    --zone="$ZONE" \
    --project="$PROJECT" \
    --tunnel-through-iap \
    --command="$1"
}

print_status() {
  local state
  state="$(vm_status)"
  echo "=== VM ==="
  gcloud compute instances describe "$VM" \
    --zone="$ZONE" \
    --project="$PROJECT" \
    --format='table(name,zone.basename(),machineType.basename(),networkInterfaces[0].networkIP:label=INTERNAL_IP,status)'
  echo "=== Alert Policy ==="
  gcloud monitoring policies describe "$ALERT_POLICY" \
    --project="$PROJECT" \
    --format='table(displayName,enabled)'
  echo "=== Cloud Run Web Service ==="
  gcloud run services describe "$WEB_SERVICE" \
    --region="$REGION" \
    --project="$PROJECT" \
    --format="table(metadata.name,metadata.annotations['run.googleapis.com/ingress']:label=INGRESS)"
  if [[ "$state" == "RUNNING" ]]; then
    echo "=== Containers ==="
    ssh_vm "cd $REMOTE && sudo docker compose ps --format 'table {{.Name}}\t{{.Status}}'" 2>&1 \
      | grep -vE "Warning:|To increase|please see|^$" || true
  fi
}

cmd_down() {
  echo "=== Disabling alert policy ==="
  gcloud monitoring policies update "$ALERT_POLICY" \
    --project="$PROJECT" \
    --no-enabled \
    --quiet

  echo "=== Restricting $WEB_SERVICE ingress to internal (blocks uptime-check cold starts) ==="
  gcloud run services update "$WEB_SERVICE" \
    --region="$REGION" \
    --project="$PROJECT" \
    --ingress=internal \
    --quiet

  local state
  state="$(vm_status)"
  if [[ "$state" == "RUNNING" ]]; then
    echo "=== Cleanly stopping Compose stack on $VM (flushes ClickHouse to disk) ==="
    ssh_vm "cd $REMOTE && sudo docker compose stop" 2>&1 \
      | grep -vE "Warning:|To increase|please see|^$"
    echo "=== Stopping VM $VM ($ZONE) ==="
    gcloud compute instances stop "$VM" \
      --zone="$ZONE" \
      --project="$PROJECT" \
      --quiet
  elif [[ "$state" == "TERMINATED" ]]; then
    echo "=== VM $VM is already TERMINATED — nothing to stop ==="
  else
    echo "=== VM $VM is in state $state; attempting stop ==="
    gcloud compute instances stop "$VM" \
      --zone="$ZONE" \
      --project="$PROJECT" \
      --quiet
  fi

  print_status
}

cmd_up() {
  local state
  state="$(vm_status)"
  if [[ "$state" != "RUNNING" ]]; then
    echo "=== Starting VM $VM ($ZONE) ==="
    gcloud compute instances start "$VM" \
      --zone="$ZONE" \
      --project="$PROJECT" \
      --quiet
  else
    echo "=== VM $VM is already RUNNING ==="
  fi

  local ip
  ip="$(vm_internal_ip)"
  if [[ "$ip" != "$EXPECTED_IP" ]]; then
    echo "ERROR: $VM internal IP is '$ip', expected '$EXPECTED_IP'." >&2
    echo "infra/langfuse/deploy.sh pins VM_IP=$EXPECTED_IP; update deploy.sh or restore IP before re-enabling traffic." >&2
    exit 1
  fi
  echo "  internal IP confirmed: $ip"

  echo "=== Waiting for IAP SSH ==="
  local ssh_ready=0
  for _ in $(seq 1 24); do
    if ssh_vm "true" >/dev/null 2>&1; then
      ssh_ready=1
      break
    fi
    sleep 5
  done
  if [[ "$ssh_ready" != "1" ]]; then
    echo "ERROR: timed out waiting for IAP SSH to $VM" >&2
    exit 1
  fi

  echo "=== Starting Compose stack ==="
  ssh_vm "cd $REMOTE && sudo docker compose up -d" 2>&1 \
    | grep -vE "Warning:|To increase|please see|^$"

  echo "=== Waiting for ClickHouse /ping ==="
  local ch_ready=0
  for _ in $(seq 1 24); do
    if ssh_vm "curl -fsS --max-time 5 http://localhost:8123/ping | grep -qx 'Ok.'" >/dev/null 2>&1; then
      ch_ready=1
      break
    fi
    sleep 5
  done
  if [[ "$ch_ready" != "1" ]]; then
    echo "ERROR: timed out waiting for ClickHouse /ping on $VM" >&2
    ssh_vm "cd $REMOTE && sudo docker compose ps --format 'table {{.Name}}\t{{.Status}}'" || true
    exit 1
  fi
  ssh_vm "cd $REMOTE && sudo docker compose ps --format 'table {{.Name}}\t{{.Status}}'" 2>&1 \
    | grep -vE "Warning:|To increase|please see|^$"

  echo "=== Restoring $WEB_SERVICE ingress to all ==="
  gcloud run services update "$WEB_SERVICE" \
    --region="$REGION" \
    --project="$PROJECT" \
    --ingress=all \
    --quiet

  echo "=== Waiting for https://$DOMAIN/api/public/health ==="
  local web_ready=0
  local code=000
  for _ in $(seq 1 18); do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "https://${DOMAIN}/api/public/health" || true)"
    if [[ "$code" == "200" ]]; then
      web_ready=1
      break
    fi
    sleep 10
  done
  if [[ "$web_ready" != "1" ]]; then
    echo "ERROR: https://${DOMAIN}/api/public/health did not return HTTP 200 (last: $code); leaving alert policy disabled" >&2
    exit 1
  fi
  echo "  health check returned HTTP 200"

  echo "=== Re-enabling alert policy ==="
  gcloud monitoring policies update "$ALERT_POLICY" \
    --project="$PROJECT" \
    --enabled \
    --quiet

  print_status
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
  up|on|start)
    cmd_up
    ;;
  down|off|stop)
    cmd_down
    ;;
  status)
    print_status
    ;;
  *)
    echo "Unknown argument: $1" >&2
    usage >&2
    exit 1
    ;;
esac
