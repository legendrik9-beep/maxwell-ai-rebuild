#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${REPO_ROOT}/artifacts/venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    echo "Error: ${PYTHON} not found or not executable" >&2
    exit 1
fi

HOST="${MXW_HOST:-0.0.0.0}"
PORT="${MXW_PORT:-8080}"

exec "${PYTHON}" -m uvicorn web.server:app --host "${HOST}" --port "${PORT}"
