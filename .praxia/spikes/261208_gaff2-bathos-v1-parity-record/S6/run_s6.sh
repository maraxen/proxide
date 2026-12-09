#!/usr/bin/env bash
set -u
WT="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity"
echo "=== 1. sealed_dump_writer + StringArray check ==="
/home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
import tempfile
from pathlib import Path
from bathos.parity.npy_stdlib import StringArray
from bathos.parity.sealed_dump_writer import write_sealed_dump
with tempfile.TemporaryDirectory() as td:
    arr = StringArray.from_strings(['c3', 'hc'])
    try:
        write_sealed_dump(Path(td) / 'dump', {'mol1': {'atom_types': arr}}, run_id='run_s6', git_commit='0'*40)
        print('UNEXPECTED_SUCCESS')
    except Exception as e:
        print('EXPECTED_FAIL:', type(e).__name__, e)
" 2>&1
echo "=== 2. JUDGEMENT_STEPS + DECLARABLE_FRAMEWORKS ==="
/home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
from bathos.parity.judgement import JUDGEMENT_STEPS
from bathos.parity.compared_call import DECLARABLE_FRAMEWORKS
print('JUDGEMENT_STEPS:', JUDGEMENT_STEPS)
print('DECLARABLE_FRAMEWORKS:', sorted(DECLARABLE_FRAMEWORKS))
" 2>&1
echo "=== 3. MASS_REFERENCE vs gaff-2.2.20.dat MASS ==="
/home/marielle/projects/proxide/.venv/bin/python -c "
from pathlib import Path
from proxide.chem.gaff2 import load_gaff2_parameters
import sys; sys.path.insert(0, '$WT')
# Parse MASS_REFERENCE without running pytest fixture/file-dependent code
import ast
src = Path('$WT/tests/test_gaff2_golden.py').read_text()
tree = ast.parse(src)
mass_ref = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], 'id', None) == 'MASS_REFERENCE':
        mass_ref = ast.literal_eval(node.value)
dat = load_gaff2_parameters(Path('$WT/src/proxide/assets/gaff/dat/gaff-2.2.20.dat'))
for k, v in mass_ref.items():
    print(f'{k:4s}: MASS_REFERENCE={v:<8} gaff-2.2.20_mass={dat[\"masses\"].get(k)} rmin_half={dat[\"vdw\"].get(k, (None,))[0]}')
" 2>&1
echo "=== 4. bth parity & registry CLI check ==="
/home/marielle/.local/bin/bth parity export --help 2>&1 | grep -E "Usage|--out"
/home/marielle/.local/bin/bth parity capture-ref-env --help 2>&1 | grep -E "Usage|--python|--cwd"
/home/marielle/.local/bin/bth parity registry --help 2>&1 || /home/marielle/.local/bin/bth registry --help 2>&1 | head -n 30
