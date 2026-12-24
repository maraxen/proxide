#!/bin/sh
# Stand-in for propka3 in the sp236 tests. Arguments, in order:
#   $1  the captured .pka file to replay (a file committed next to this script)
#   $2  a marker file that receives the working directory (must not be the caller's)
#   $3  the PDB path that the wrapper passes last
# Writes the capture to <stem of PDB>.pka in the working directory, as propka3 does.
set -eu
pwd > "$2"
cp "$1" "$(basename "$3" .pdb).pka"
