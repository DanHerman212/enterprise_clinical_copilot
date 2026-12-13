#!/usr/bin/env bash
# Render assets/diagrams/src/*.mmd (Mermaid source of truth) -> assets/diagrams/*.png
# Usage: scripts/render_diagrams.sh [max-size-px]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/assets/diagrams/src"
OUT="$ROOT/assets/diagrams"
SIZE="${1:-1600}"

if command -v mmdc >/dev/null 2>&1; then
  RENDER=(mmdc)
elif command -v npx >/dev/null 2>&1; then
  RENDER=(npx --yes @mermaid-js/mermaid-cli)
else
  echo "Neither mmdc nor npx found. Install Node.js or @mermaid-js/mermaid-cli." >&2
  exit 1
fi

mkdir -p "$OUT"
for f in "$SRC"/*.mmd; do
  name="$(basename "$f" .mmd)"
  "${RENDER[@]}" -i "$f" -o "$OUT/$name.png" -b white -t default -s 2 --size "$SIZE" -q
  echo "rendered $name.png"
done
