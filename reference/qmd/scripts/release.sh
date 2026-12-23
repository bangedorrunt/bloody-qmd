#!/usr/bin/env bash
# qmd release automation: version bump + git-cliff changelog + tag + publish.
# Usage:
#   scripts/release.sh [patch|minor|major]   # bump, changelog, commit, tag
#   scripts/release.sh --dry-run [type]      # show changelog, change nothing
#   scripts/release.sh --publish [type]      # additionally push + gh release
# Requires: git-cliff (brew install git-cliff), optional: gh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=0
PUBLISH=0
BUMP_TYPE="patch"

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --publish) PUBLISH=1 ;;
    patch|minor|major) BUMP_TYPE="$arg" ;;
    *) echo "error: unknown argument: $arg" >&2; exit 1 ;;
  esac
done

if [ "$DRY_RUN" -eq 0 ]; then
  if [ -n "$(git status --porcelain)" ]; then
    echo "error: working tree not clean; commit or stash first" >&2
    exit 1
  fi
  git fetch --tags origin 2>/dev/null || true
fi

if ! command -v git-cliff >/dev/null; then
  echo "error: git-cliff not found; brew install git-cliff" >&2
  exit 1
fi

CURRENT="$(git describe --tags --abbrev=0 2>/dev/null || echo v0.0.0)"
NEXT="$(git-cliff --bump "$BUMP_TYPE" --bumped-version 2>/dev/null || echo "")"
NEXT="${NEXT#v}"

if [ -z "$NEXT" ] || ! echo "$NEXT" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$'; then
  echo "error: git-cliff could not compute next version (no commits since $CURRENT?)" >&2
  exit 1
fi

echo "current: $CURRENT -> next: v$NEXT (${BUMP_TYPE})"

if [ "$DRY_RUN" -eq 1 ]; then
  git-cliff --tag "v$NEXT" --unreleased
  exit 0
fi

sed -i.bak -E "s/^version = \"[0-9]+\.[0-9]+\.[0-9]+\"/version = \"$NEXT\"/" Cargo.toml
rm -f Cargo.toml.bak

# Refresh Cargo.lock root-package version without compiling.
cargo metadata --format-version 1 --no-deps >/dev/null

# Generate release section and prepend, preserving the hand-written history.
git-cliff --tag "v$NEXT" --unreleased --prepend CHANGELOG.md

git add Cargo.toml Cargo.lock CHANGELOG.md cliff.toml scripts/release.sh
git commit -m "chore(release): $NEXT" --allow-empty
git tag -a "v$NEXT" -m "v$NEXT"

echo "released v$NEXT locally. Next:"
echo "  git push origin main v$NEXT"
echo "  gh release create v$NEXT --generate-notes --verify-tag"

if [ "$PUBLISH" -eq 1 ]; then
  git push origin HEAD v$NEXT
  if command -v gh >/dev/null; then
    gh release create "v$NEXT" --generate-notes --verify-tag
  else
    echo "warning: gh not installed; skipped GitHub release" >&2
  fi
fi
