#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    printf 'Usage: %s REGISTER_A.csv REGISTER_B.csv OUTPUT.csv\n' "$0" >&2
    exit 2
fi

if [ ! -f "$1" ]; then
    printf 'Error: register A input is not a file: %s\n' "$1" >&2
    exit 2
fi
if [ ! -f "$2" ]; then
    printf 'Error: register B input is not a file: %s\n' "$2" >&2
    exit 2
fi

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" exec python3 -m reconciler "$1" "$2" "$3"
