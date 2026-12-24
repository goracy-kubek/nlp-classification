#!/usr/bin/env bash
# Zips all models into one archive, zip_models/zip_models.zip:
#   models/<name>/
#   scripts/triton/model_repository/<name>/
# An existing archive is replaced. Restore with ./unzip_models.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

ARCHIVE="zip_models/zip_models.zip"

folders=()
for folder in models/*/ scripts/triton/model_repository/*/; do
    [ -d "$folder" ] && folders+=("${folder%/}")
done
if [ "${#folders[@]}" -eq 0 ]; then
    echo "No models found" >&2
    exit 1
fi

mkdir -p zip_models
TMP="$(mktemp -d zip_models/.tmp.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT
trap 'exit 130' INT TERM

echo "Zipping ${#folders[@]} models:"
printf '  %s\n' "${folders[@]}"

# The old archive is replaced only once the new one is complete.
# -1: fast compression, model weights barely compress anyway
zip -1 -r -q "$TMP/zip_models.zip" "${folders[@]}" -x '*.DS_Store'
mv -f "$TMP/zip_models.zip" "$ARCHIVE"
echo "Done: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1 | tr -d ' '))"
