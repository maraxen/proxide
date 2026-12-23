#!/bin/sh
# Captures the PROPKA 3.5.1 output that the sp236 tests replay.
# Run from this directory:  sh capture_propka.sh
# For each target residue, residue 1 of 1CRN (THR) is renamed in place, then
# PROPKA runs on the renamed file. The .pka files are written next to it.
set -eu
SRC=../../../../proxide-io/tests/data/1CRN.pdb
for aa in GLU ASP HIS; do
  sed "s/^\(.\{17\}\)THR A   1/\1${aa} A   1/" "$SRC" > "1crn_res1_${aa}.pdb"
  uv run --no-project --with propka==3.5.1 propka3 "1crn_res1_${aa}.pdb"
done
