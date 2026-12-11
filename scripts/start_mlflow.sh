#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${BANK_RECO_MLFLOW_PORT:-5000}"

if ! command -v mlflow >/dev/null 2>&1; then
    printf '%s\n' 'Активируйте окружение проекта с установленным MLflow.' >&2
    exit 1
fi

mkdir -p "$root/.mlflow/artifacts"
cd "$root/.mlflow"
printf 'Запуск MLflow по адресу http://127.0.0.1:%s\n' "$port"
exec mlflow server --host 127.0.0.1 --port "$port" --workers 1 \
    --backend-store-uri 'sqlite:///mlflow.db' \
    --serve-artifacts --artifacts-destination './artifacts'
