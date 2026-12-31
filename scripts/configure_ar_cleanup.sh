#!/usr/bin/env bash
# configure_ar_cleanup.sh — manage Artifact Registry cleanup policies to prune
# superseded container images while keeping `:latest` and the N most recent
# versions per package.
#
# Explicitly excludes `langfuse-images` (~630 MB): its images are mirrored and
# pinned by digest in infra/langfuse/deploy.sh.
#
# Usage:
#   scripts/configure_ar_cleanup.sh dry-run
#   scripts/configure_ar_cleanup.sh apply
#   scripts/configure_ar_cleanup.sh status
set -euo pipefail

PROJECT="${GCP_PROJECT:-trim-icon-498815-a0}"
LOCATION="${GCP_REGION:-us-east1}"
KEEP_COUNT="${AR_KEEP_COUNT:-3}"
REPOS=(readmission danielmherman-repo ecc-eval)
POLICY_FILE=""
trap '[[ -n "$POLICY_FILE" ]] && rm -f "$POLICY_FILE"' EXIT

usage() {
  cat <<'EOF'
Usage: scripts/configure_ar_cleanup.sh <dry-run|apply|status>

Commands:
  dry-run   Attach cleanup policy in dry-run mode (logs candidates, deletes nothing)
  apply     Attach cleanup policy with --no-dry-run (GCP purges asynchronously ~24h)
  status    Show repository sizes, dry-run mode, and active cleanup policies

Managed repositories:
  readmission, danielmherman-repo, ecc-eval
Excluded:
  langfuse-images (digest-pinned in infra/langfuse/deploy.sh)

Environment overrides:
  GCP_PROJECT    (default: trim-icon-498815-a0)
  GCP_REGION     (default: us-east1)
  AR_KEEP_COUNT  (default: 3)
EOF
}

print_status() {
  for repo in "${REPOS[@]}"; do
    echo "=== $repo ==="
    gcloud artifacts repositories describe "$repo" \
      --project="$PROJECT" \
      --location="$LOCATION" \
      --format='yaml(sizeBytes,cleanupPolicyDryRun,cleanupPolicies)'
  done
}

apply_policy() {
  local dry_run_flag="$1"
  POLICY_FILE="$(mktemp)"

  cat >"$POLICY_FILE" <<EOF
[
  {
    "name": "keep-latest-tag",
    "action": {
      "type": "Keep"
    },
    "condition": {
      "tagState": "tagged",
      "tagPrefixes": ["latest"]
    }
  },
  {
    "name": "keep-recent-versions",
    "action": {
      "type": "Keep"
    },
    "mostRecentVersions": {
      "keepCount": ${KEEP_COUNT}
    }
  },
  {
    "name": "delete-old-versions",
    "action": {
      "type": "Delete"
    },
    "condition": {
      "tagState": "any"
    }
  }
]
EOF

  for repo in "${REPOS[@]}"; do
    echo "=== Setting cleanup policy on $repo ($dry_run_flag, keepCount=$KEEP_COUNT) ==="
    gcloud artifacts repositories set-cleanup-policies "$repo" \
      --project="$PROJECT" \
      --location="$LOCATION" \
      --policy="$POLICY_FILE" \
      "$dry_run_flag"
  done
  rm -f "$POLICY_FILE"
  POLICY_FILE=""

  echo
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
  dry-run)
    apply_policy --dry-run
    ;;
  apply)
    apply_policy --no-dry-run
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
