#!/usr/bin/env bash
# Start the scapyter GUI (Linux / macOS).
#
#   ./run_gui.sh                      # open the GUI in the browser
#   ./run_gui.sh traces.h5            # ... with a trace file
#   ./run_gui.sh --port 5010 --no-browser
#
# The first run creates a virtual environment in .venv next to this script
# and installs scapyter with its GUI dependencies; later runs start at once
# (and reinstall only when pyproject.toml has changed).
set -euo pipefail

cd "$(dirname "$0")"
# keep other Python installs (e.g. a sourced ROS) out of the environment
unset PYTHONPATH
VENV=.venv
STAMP="$VENV/.installed-pyproject.toml"

find_python() {
    local candidate
    for candidate in python3.13 python3.12 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 &&
            "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if [ ! -x "$VENV/bin/python" ]; then
    if ! PYTHON=$(find_python); then
        echo "scapyter needs Python 3.12 or newer. On Ubuntu:" >&2
        echo "    sudo apt install python3 python3-venv" >&2
        echo "(Ubuntu 24.04 and later ship 3.12; on older releases use the deadsnakes PPA.)" >&2
        exit 1
    fi
    echo "Creating a virtual environment in $VENV with $PYTHON ..."
    if ! "$PYTHON" -m venv "$VENV"; then
        echo "Could not create the virtual environment. On Ubuntu install the venv module:" >&2
        echo "    sudo apt install python3-venv" >&2
        exit 1
    fi
fi

if ! cmp -s pyproject.toml "$STAMP"; then
    echo "Installing scapyter and its GUI dependencies (this takes a few minutes the first time) ..."
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install -e ".[gui]"
    cp pyproject.toml "$STAMP"
fi

exec "$VENV/bin/scapyter-gui" "$@"
