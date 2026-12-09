#!/usr/bin/env bash
set -u
WT="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity"
echo "=== fetch_amber_assets.py --check in fresh worktree ==="
/home/marielle/projects/proxide/.venv/bin/python "$WT/scripts/fetch_amber_assets.py" --check 2>&1
echo "exit_check=$?"
echo "=== .gitignore check ==="
grep -n -E "outputs/|ATOMTYPE_GFF2" "$WT/.gitignore"
echo "=== gaff2.py anchors ==="
grep -n -C 3 "Gaff2ParameterMissingError\|assign_gaff2_atom_types(" "$WT/src/proxide/chem/gaff2.py" | head -n 40
echo "=== MASS_REFERENCE callers ==="
grep -rn "MASS_REFERENCE\|get_reference_mass" "$WT/tests/" "$WT/src/" "$WT/scripts/" 2>&1
