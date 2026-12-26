#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python app.py "$@"
fi
exec "${VOICECLOAK_PYTHON:-python3}" app.py "$@"
