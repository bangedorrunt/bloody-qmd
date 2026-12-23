#!/bin/sh
# ADR-0002 Integration test for qmd CLI.

set -eu

QMD="${1:-./target/release/qmd}"
TEST_DIR="$(mktemp -d)"
INDEX="qmd_adr0002_$$"

cleanup() {
    rm -rf "$TEST_DIR"
    rm -f "${HOME}/.cache/qmd/${INDEX}.sqlite"
    rm -f "${HOME}/.config/qmd/${INDEX}.yml"
}
trap cleanup EXIT

ok()   { printf '\033[32mPASS\033[0m  %s\n' "$1"; }
fail() { printf '\033[31mFAIL\033[0m  %s\n' "$1"; exit 1; }

mkdir -p "$TEST_DIR"
cat > "$TEST_DIR/test.md" << 'EOF'
# Test Doc
This is a test document.
EOF

echo "=== qmd ADR-0002 integration test ==="

# 1. Implement and test 'qmd sql'
$QMD --index "$INDEX" add "$TEST_DIR" --name testcol

echo "Testing 'qmd sql'..."
RESULT=$($QMD --index "$INDEX" sql "SELECT COUNT(*) FROM documents")
echo "SQL Result: $RESULT"
echo "$RESULT" | grep -q "1" \
    && ok "qmd sql: COUNT(*) -> 1" || fail "qmd sql: COUNT(*)"

$QMD --index "$INDEX" sql "SELECT path FROM documents LIMIT 1" 2>&1 | grep -q "test.md" \
    && ok "qmd sql: path -> test.md" || fail "qmd sql: path"

# 2. Hierarchical Document Tiering (Abstract vs Full Text)
echo "Testing Hierarchical Document Tiering..."
$QMD --index "$INDEX" sql "SELECT abstract FROM content LIMIT 1" > /dev/null 2>&1 \
    && ok "Schema has abstract column" || fail "Schema missing abstract column"

GIST=$($QMD --index "$INDEX" sql "SELECT abstract FROM content LIMIT 1")
echo "Gist Result: $GIST"
echo "$GIST" | grep -q "This is a test document." \
    && ok "Gist content is correct" || fail "Gist content mismatch"

echo "Testing 'qmd get --json' for gist..."
$QMD --index "$INDEX" get "test.md" --json 2>&1 | grep -q '"gist": "This is a test document."' \
    && ok "qmd get --json includes gist" || fail "qmd get --json missing gist"

echo ""
echo "=== ADR-0002 tests passed ==="
