#!/usr/bin/env bash
set -euo pipefail

BASE_SHA=$1
git cat-file -e "${BASE_SHA}^{commit}"

# A merge-updated PR already contains the base and its conflict resolutions.
# Rebasing it again flattens those merges and can replay obsolete conflicts.
if git merge-base --is-ancestor "$BASE_SHA" HEAD; then
  echo "Source already includes base snapshot $BASE_SHA"
else
  git rebase "$BASE_SHA"
fi
