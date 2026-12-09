#!/usr/bin/env bash
set -u
WT="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity"
echo "=== proxide .venv (3.12) imports + bathos pure-stdlib parity modules ==="
PYTHONPATH="$WT/src:/home/marielle/projects/bathos/src" /home/marielle/projects/proxide/.venv/bin/python -c "
import sys
print('py:', sys.version.split()[0])
import rdkit; print('rdkit:', rdkit.__version__)
try:
    import parmed; print('parmed:', parmed.__version__)
except Exception as e:
    print('parmed: MISSING', e)
import proxide.chem.gaff2 as g
print('proxide.chem.gaff2:', g.__file__)
for mod in ('bathos.parity.npy_stdlib', 'bathos.parity.compared_call', 'bathos.parity.evidence', 'bathos.parity.sealed_dump_writer', 'bathos.parity.corpus', 'bathos.parity.env_capture_ref'):
    try:
        __import__(mod)
        print('import OK:', mod)
    except Exception as e:
        print('import FAIL:', mod, type(e).__name__, e)
" 2>&1
echo "=== bathos venv (3.14) imports ==="
PYTHONPATH="$WT/src" /home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
import sys; print('py:', sys.version.split()[0])
for mod in ('rdkit', 'parmed', 'proxide.chem.gaff2'):
    try:
        __import__(mod)
        print('import OK:', mod)
    except Exception as e:
        print('import FAIL:', mod, type(e).__name__, e)
" 2>&1
echo "=== python3.13 imports ==="
/home/marielle/.local/bin/python3.13 -c "
import sys; print('py:', sys.version.split()[0])
for mod in ('rdkit', 'parmed', 'bathos'):
    try:
        __import__(mod)
        print('import OK:', mod)
    except Exception as e:
        print('import FAIL:', mod, type(e).__name__, e)
" 2>&1
echo "=== antechamber / cache / rust targets ==="
which antechamber parmchk2 2>&1 || true
ls -d ~/.local/share/mamba/envs/* "$WT/.cache/geostd" "/home/marielle/projects/proxide/.cache/geostd" 2>&1 || true
cargo metadata --manifest-path "$WT/Cargo.toml" --offline --no-deps --format-version 1 2>&1 | python3 -c "import sys, json; d=json.load(sys.stdin); print('cargo packages:', [p['name'] for p in d['packages']])" 2>&1 || true
