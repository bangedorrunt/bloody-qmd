#!/bin/bash
# Verify that all source files implementing an ADR have the governed-by comment.
# Usage: ./docs/decisions/_scripts/verify-adr-links.sh
set -eu

MISSING=0

# Files that should have the governed-by comment
FILES=$(find qmd/src qmd-cli/src -name '*.rs')

for f in $FILES; do
    if ! grep -q "governed-by: docs/decisions/" "$f" 2>/dev/null; then
        echo "MISSING: $f"
        MISSING=$((MISSING + 1))
    fi
done

if [ "$MISSING" -eq 0 ]; then
    echo "All files have governed-by ADR links."
    exit 0
else
    echo "FAIL: $MISSING file(s) missing governed-by comment."
    exit 1
fi
