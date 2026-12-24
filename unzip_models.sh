#!/usr/bin/env bash
# Downloads the archive with all models from Google Drive, unzips it into the model folders
# and deletes the downloaded archive:
#   models/<name>/
#   scripts/triton/model_repository/<name>/
#
#   ./unzip_models.sh           keep files that already exist
#   ./unzip_models.sh --force   overwrite them (also use it after an interrupted run)
#   ./unzip_models.sh --local   use zip_models/zip_models.zip (made by ./zip_models.sh)
#                               instead of downloading; that file is not deleted
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# https://drive.google.com/file/d/<FILE_ID>/view - must be open to "Anyone with the link"
FILE_ID="1hxTq2JyPitoNcIsWpLrWQZgcQ9KCkiZy"
URL="https://drive.usercontent.google.com/download?id=$FILE_ID&export=download&confirm=t"

mode="-n"
local_archive=false
for arg in "$@"; do
    case "$arg" in
        --force) mode="-o" ;;
        --local) local_archive=true ;;
        *) echo "Usage: $0 [--force] [--local]" >&2; exit 2 ;;
    esac
done

if "$local_archive"; then
    ARCHIVE="zip_models/zip_models.zip"
    if [ ! -f "$ARCHIVE" ]; then
        echo "$ARCHIVE not found. Create it with ./zip_models.sh" >&2
        exit 1
    fi
else
    # The download goes to its own temporary folder, which is deleted however the script ends
    mkdir -p zip_models
    TMP="$(mktemp -d zip_models/.download.XXXXXX)"
    trap 'rm -rf "$TMP"' EXIT
    trap 'exit 130' INT TERM
    ARCHIVE="$TMP/zip_models.zip"

    echo "Downloading models from Google Drive (about 2.6 GB)..."
    curl --fail --location --retry 3 --progress-bar --output "$ARCHIVE" "$URL"
fi

# Google Drive answers with a web page instead of the file if access is closed or the
# download limit is reached
if ! unzip -Z1 "$ARCHIVE" >/dev/null 2>&1; then
    echo "Not a valid zip archive. Check that the Google Drive link is public, or try again later" >&2
    exit 1
fi

# Paths inside the archive start at the project root; only the model folders are unpacked
echo "Unzipping..."
unzip -q "$mode" "$ARCHIVE" 'models/*' 'scripts/triton/model_repository/*' -d .
echo "Done: models are in models/ and scripts/triton/model_repository/"
