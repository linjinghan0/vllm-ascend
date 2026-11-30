#!/usr/bin/env bash
set -euo pipefail

BASE_SHA=$1
git cat-file -e "${BASE_SHA}^{commit}"

# A merge-updated PR already contains the base and its conflict resolutions.
# Rebasing it again flattens those merges and can replay obsolete conflicts.
if git merge-base --is-ancestor "$BASE_SHA" HEAD; then
  echo "Source already includes base snapshot $BASE_SHA"
else
  # Integrate a base that advanced during CI without discarding resolutions
  # from earlier merges. Genuine conflicts still fail this preparation step.
  git merge --no-edit "$BASE_SHA"
fi
