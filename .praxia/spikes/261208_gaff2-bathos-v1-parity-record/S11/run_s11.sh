#!/usr/bin/env bash
set -euo pipefail
export BTH_LOG_DIR=/tmp/bathos_logs
mkdir -p "$BTH_LOG_DIR"
WT="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity"
PYTHONPATH="/home/marielle/projects/bathos/src" /home/marielle/projects/proxide/.venv/bin/python -c "
import inspect, sys
from pathlib import Path
print('py:', sys.version.split()[0])
for mod in ('bathos.parity.npy_stdlib', 'bathos.parity.compared_call', 'bathos.parity.evidence', 'bathos.parity.sealed_dump_writer', 'bathos.parity.corpus'):
    __import__(mod)
    print('py312_import_ok:', mod)
tg = ' '.join(Path('$WT/tests/test_gaff2.py').read_text().splitlines()[19:26])
print('test_gaff2_agent_rule:', 'never fetched or stubbed by an agent' in tg)
"
/home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
import inspect
import bathos.cli_cyclopts as cli
import bathos.registry.cli as rcli
for fn in ('parity_grade_cmd', 'parity_register_cmd', 'parity_export_cmd', 'parity_capture_ref_env_cmd'):
    print(fn, str(inspect.signature(getattr(cli, fn))))
print('registry_extract_default_manual:', 'python_ast' in inspect.getsource(rcli))
"
