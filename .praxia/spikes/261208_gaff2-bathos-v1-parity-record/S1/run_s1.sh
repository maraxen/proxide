#!/usr/bin/env bash
set -u
DIR="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity/.praxia/spikes/261208_gaff2-bathos-v1-parity-record/S1"
echo "=== bth --version ==="
/home/marielle/.local/bin/bth --version 2>&1
echo "exit=$?"
echo "=== installed ACTIVE_G_CODES vs main ==="
/home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
import bathos, bathos.parity.axes as a, bathos.parity.schema as s
print('installed __file__:', bathos.__file__)
print('installed ACTIVE_G_CODES:', sorted(a.ACTIVE_G_CODES))
print('installed APPLICABLE_G_CODES:', s.APPLICABLE_G_CODES)
print('pending:', sorted(set(s.APPLICABLE_G_CODES) - set(a.ACTIVE_G_CODES)))
" 2>&1
echo "=== bth parity validate --draft draft_typing ==="
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_typing.parity.bth.toml" 2>&1
echo "exit_typing=$?"
echo "=== bth parity validate --draft draft_rust ==="
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_rust.parity.bth.toml" 2>&1
echo "exit_rust=$?"
