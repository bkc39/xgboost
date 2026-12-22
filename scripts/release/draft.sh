#!/usr/bin/env bash
#   scripts/release/draft.sh TAG DIST    (GH_REPO names the repository)
# Drafts TAG's GitHub Release with the files of DIST, or replaces the files of
# the draft it already has. A published release is left alone.
set -euo pipefail

tag=$1 dist=$2
drafts=$(gh release list --limit 1000 --json tagName,isDraft \
           --jq ".[] | select(.tagName == \"$tag\") | .isDraft")
case $drafts in
  "")
    gh release create "$tag" --draft --verify-tag --title "$tag" \
      --notes "The native packages of xgboost, with their checksums and manifests." \
      "$dist"/*
    ;;
  true) gh release upload "$tag" --clobber "$dist"/* ;;
  *)
    echo "draft: $tag is published already, or has several releases: ${drafts//$'\n'/ }" >&2
    exit 1
    ;;
esac
