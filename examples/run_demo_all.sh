#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
for category in mermaid music code formula; do
    echo "=== Demo: ${category} ==="
    IN="${HERE}/demo_${category}_input.png"
    OUT="${HERE}/demo_${category}_expected.md"
    if [ -f "$OUT" ]; then
        echo "Expected output:"
        head -5 "$OUT"
    fi
    echo ""
done
