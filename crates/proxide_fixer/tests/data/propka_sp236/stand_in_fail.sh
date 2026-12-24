#!/bin/sh
# Failing stand-in for propka3, same arguments as stand_in.sh. It writes the
# capture, then exits non-zero, as propka3 can after writing output.
set -eu
pwd > "$2"
cp "$1" "$(basename "$3" .pdb).pka"
echo "stand-in failure" >&2
exit 1
