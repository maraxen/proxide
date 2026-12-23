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
# CYS 3 with its SG removed: PROPKA prints no row for it, and the repack step
# later rebuilds the SG beside CYS 40's. Used by the reconcile_report tests.
awk '!(substr($0, 13, 4) == " SG " && substr($0, 23, 4) == "   3")' "$SRC" > 1crn_cys3_noSG.pdb
uv run --no-project --with propka==3.5.1 propka3 1crn_cys3_noSG.pdb
# Intact 1CRN: CYS 3 and CYS 40 are bonded, so PROPKA prints 99.99 for them.
# Used to test that the bonded-cysteine guard holds at a pH above 99.99.
cp "$SRC" 1crn_intact.pdb
uv run --no-project --with propka==3.5.1 propka3 1crn_intact.pdb
