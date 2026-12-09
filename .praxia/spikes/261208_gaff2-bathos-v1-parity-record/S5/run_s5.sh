#!/usr/bin/env bash
set -u
DIR="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity/.praxia/spikes/261208_gaff2-bathos-v1-parity-record/S5"
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_typing_v3.parity.bth.toml" 2>&1
echo "exit_typing_v3=$?"
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_parm_dat_v3.parity.bth.toml" 2>&1
echo "exit_parm_dat_v3=$?"
/home/marielle/.local/bin/bth parity validate --draft "$DIR/draft_rust_v3.parity.bth.toml" 2>&1
echo "exit_rust_v3=$?"
