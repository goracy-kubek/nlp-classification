#!/usr/bin/env bash
# Starts the whole project, also right after cloning:
#   1. creates .env from .env.example if there is none
#   2. downloads the models with ./unzip_models.sh if any are missing
#   3. builds and starts all services with docker compose and waits until they respond
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TIMEOUT=300  # seconds to wait for the services
MODEL_FOLDERS=(
    models/tf_idf
    models/word2vec_self
    models/word2vec_navec
    models/fasttext_self
    scripts/triton/model_repository/rubert-tiny2
    scripts/triton/model_repository/rubert-tiny2-optuna
    scripts/triton/model_repository/rubert_large
)

fail() {
    echo "Error: $*" >&2
    exit 1
}

# --- Checks ---
for tool in docker curl unzip; do
    command -v "$tool" >/dev/null || fail "$tool is not installed"
done
docker compose version >/dev/null 2>&1 || fail "docker compose is not installed"
docker info >/dev/null 2>&1 || fail "Docker is not running. Start it and try again"

# --- Settings ---
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example"
fi

# --- Models ---
# This file exists only while models are being unpacked, so it reveals an interrupted run
INCOMPLETE="zip_models/.incomplete"

missing=false
for folder in "${MODEL_FOLDERS[@]}"; do
    [ -d "$folder" ] || missing=true
done

if [ -f "$INCOMPLETE" ]; then
    echo "The previous download was interrupted, starting it again"
    ./unzip_models.sh --force
    rm -f "$INCOMPLETE"
elif "$missing"; then
    mkdir -p zip_models
    touch "$INCOMPLETE"
    ./unzip_models.sh
    rm -f "$INCOMPLETE"
else
    echo "Models are already in place"
fi

# --- Services ---
docker compose up -d --build

# Requests go from the backend container, so they don't depend on the published ports
responds() {
    docker compose exec -T backend python -c \
        "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" "$1" >/dev/null 2>&1
}

wait_for() {
    local name="$1" url="$2"
    echo "Waiting for $name..."
    until responds "$url"; do
        [ "$SECONDS" -lt "$deadline" ] || fail "$name did not start in $TIMEOUT seconds. See: docker compose logs $name"
        sleep 2
    done
}

deadline=$((SECONDS + TIMEOUT))
wait_for backend http://backend:8000/
wait_for triton http://triton:8000/v2/health/ready
wait_for frontend http://frontend:8501/_stcore/health

echo "Ready: http://localhost:8501"
