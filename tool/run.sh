#!/bin/bash
# usage: run.sh <queries.faa> <db.faa> <out.tsv> <threads>
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/bin/nsearch" ]; then bash "$DIR/build.sh" 1>&2; fi
THREADS="${4:-8}"
export OMP_NUM_THREADS="$THREADS"
exec "$DIR/bin/nsearch" "$1" "$2" "$3" "$THREADS"
