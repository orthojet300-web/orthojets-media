#!/usr/bin/env bash
# usage: tools/publish_manual.sh SLUG FILE YYYY-MM
# Keeps the videos that must be posted BY HAND (Metricool monthly quota full) on the branch `manual`, so the owner's
# main chat can send them on the posting day (the `media` branch only ever holds the latest upload).
# The branch holds only the current month's files: when YYYY-MM changes, it starts again from empty.
set -euo pipefail
SLUG="$1"; FILE="$(realpath "$2")"; MONTH="$3"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="$(git -C "$ROOT" remote get-url origin)"
REPO="$(echo "$REMOTE" | sed -E 's#.*github.com[:/]##; s#\.git$##')"
TMP="$(mktemp -d)"
if git clone -q --depth 1 --branch manual "$REMOTE" "$TMP" 2>/dev/null && [ -d "$TMP/$MONTH" ]; then
  :
else
  rm -rf "$TMP"; mkdir -p "$TMP"; git -C "$TMP" init -q; git -C "$TMP" checkout -q --orphan manual
fi
mkdir -p "$TMP/$MONTH"
find "$TMP" -mindepth 1 -maxdepth 1 -type d ! -name .git ! -name "$MONTH" -exec rm -rf {} +
cp "$FILE" "$TMP/$MONTH/$SLUG.mp4"
printf '# Orthojets manual posts\nVideos to post by hand this month (Metricool quota full). Reset every month.\n' > "$TMP/README.md"
git -C "$TMP" add -A
git -C "$TMP" -c user.name="orthojets-bot" -c user.email="orthojet300@gmail.com" commit -q -m "manual: $MONTH/$SLUG"
git -C "$TMP" push -q -f "$REMOTE" HEAD:manual
echo "https://raw.githubusercontent.com/$REPO/manual/$MONTH/$SLUG.mp4"
