#!/usr/bin/env bash
set -u
DIR="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity/.praxia/spikes/261208_gaff2-bathos-v1-parity-record/S4"
echo "=== bth parity validate --draft v2 ==="
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_typing_v2.parity.bth.toml" 2>&1
echo "exit_typing_v2=$?"
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_rust_v2.parity.bth.toml" 2>&1
echo "exit_rust_v2=$?"
echo "=== bathos pure-stdlib modules under py3.12 ==="
PYTHONPATH="/home/marielle/projects/bathos/src" /home/marielle/projects/proxide/.venv/bin/python -c "
import sys; print('py:', sys.version.split()[0])
for mod in ('bathos.parity.npy_stdlib', 'bathos.parity.compared_call', 'bathos.parity.evidence', 'bathos.parity.sealed_dump_writer', 'bathos.parity.corpus', 'bathos.parity.env_capture_ref'):
    try:
        __import__(mod)
        print('import OK:', mod)
    except Exception as e:
        print('import FAIL:', mod, type(e).__name__, e)
" 2>&1
echo "=== where is _proxider*.so ==="
find /home/marielle/projects/proxide/src /home/marielle/projects/proxide/.venv /home/marielle/projects/proxide/.claude/worktrees -name "*_proxider*.so" 2>&1 | head -n 20
