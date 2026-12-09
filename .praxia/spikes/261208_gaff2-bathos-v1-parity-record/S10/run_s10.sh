#!/usr/bin/env bash
set -euo pipefail
WT="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity"
/home/marielle/projects/proxide/.venv/bin/python -c "
import ast, importlib.util, shutil
from pathlib import Path
from proxide.chem.gaff2 import load_gaff2_parameters

print('rdkit_present:', importlib.util.find_spec('rdkit') is not None)
print('parmed_present:', importlib.util.find_spec('parmed') is not None)
print('openmm_present:', importlib.util.find_spec('openmm') is not None)
print('antechamber_on_path:', shutil.which('antechamber') is not None)
print('geostd_cache_exists:', Path('/home/marielle/projects/proxide/.cache/geostd').exists())

tg = Path('$WT/tests/test_gaff2.py').read_text().splitlines()
print('test_gaff2_rule_lines:', any('never fetched or stubbed by an agent' in l for l in tg[15:30]))

tree = ast.parse(Path('$WT/tests/test_gaff2_golden.py').read_text())
mass_ref = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], 'id', None) == 'MASS_REFERENCE':
        mass_ref = ast.literal_eval(node.value)
dat = load_gaff2_parameters(Path('$WT/src/proxide/assets/gaff/dat/gaff-2.2.20.dat'))
for k in ('c3', 'oh', 'hc'):
    print(f'{k}: ref={mass_ref[k]} dat_mass={dat[\"masses\"][k]} rmin_half={dat[\"vdw\"][k][0]}')

gpl_toml = Path('$WT/crates/proxide_py_gpl/Cargo.toml').read_text()
print('proxide_py_gpl_has_gaff2_engine:', 'gaff2-engine' in gpl_toml)
"
