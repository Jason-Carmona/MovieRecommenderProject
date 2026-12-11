#!/bin/sh
# Render build step: put the model and catalogue in ./artifacts.
#
# They can't live in this public repo (the MovieLens licence forbids
# redistributing its data), so they come from a private repo instead.
# The token goes in a header rather than the URL so it never shows up in logs.
set -eu
: "${DATA_REPO:?set DATA_REPO, e.g. your-name/movierec-data}"
: "${DATA_TOKEN:?set DATA_TOKEN to a read-only GitHub token for DATA_REPO}"

AUTH=$(printf 'x-access-token:%s' "$DATA_TOKEN" | base64 | tr -d '\n')
rm -rf artifacts
git -c http.extraHeader="Authorization: Basic $AUTH" \
    clone --quiet --depth 1 "https://github.com/$DATA_REPO.git" artifacts
rm -rf artifacts/.git

for f in model.npz movies.csv links.csv; do
  [ -f "artifacts/$f" ] || { echo "missing artifacts/$f in $DATA_REPO" >&2; exit 1; }
done
echo "artifacts ready: $(du -sh artifacts | cut -f1)"
