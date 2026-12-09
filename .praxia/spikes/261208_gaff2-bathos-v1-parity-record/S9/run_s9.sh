#!/usr/bin/env bash
set -euo pipefail
export BTH_LOG_DIR=/tmp/bathos_logs
mkdir -p "$BTH_LOG_DIR"
S5="/home/marielle/projects/proxide/.claude/worktrees/261208-gaff2-bathos-parity/.praxia/spikes/261208_gaff2-bathos-v1-parity-record/S5"
/home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
import inspect, tempfile
from pathlib import Path
import bathos
import bathos.cli_cyclopts as cli
from bathos.parity import axes, badge, schema, judgement, compared_call, grader, sealed_dump_writer, npy_stdlib

print('bathos_version:', bathos.__version__)
print('active_g:', sorted(axes.ACTIVE_G_CODES))
print('pending_g:', sorted(set(schema.APPLICABLE_G_CODES) - set(axes.ACTIVE_G_CODES)))
print('has_readiness_cmd:', any('readiness' in name for name in dir(cli)))
print('chained_floor_ref:', 'chained base PROVISIONAL floor' in inspect.getsource(badge))
print('judgement_steps:', judgement.JUDGEMENT_STEPS)
print('declarable_frameworks:', sorted(compared_call.DECLARABLE_FRAMEWORKS))
print('per_input_full_dump_cache_line:', 'sealed_dump_cache[dump_sha]' in inspect.getsource(grader._evaluate_per_input_manifest))

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    ps = td_p / 'prod.py'
    ps.write_text('# p\n')
    arr = npy_stdlib.StringArray(shape=(2,), values=('c3', 'hc'))
    try:
        sealed_dump_writer.write_sealed_dump(
            store=td_p / 'store',
            upstream_repo='https://github.com/phenix-project/geostd',
            upstream_commit='eaf8906a478e0fee4e6e6d3d3b2854d0fa13eabb',
            producer_script=ps,
            arrays={'mol1': arr},
            producer_run_id='run_s9_001',
        )
    except Exception as e:
        print('sealed_dump_stringarray_error:', type(e).__name__, 'RawArray does not accept' in str(e) or 'without NumPy' in str(e))
"
/home/marielle/.local/bin/bth parity validate --draft "$S5/draft_typing_v3.parity.bth.toml"
/home/marielle/.local/bin/bth parity validate --draft "$S5/draft_parm_dat_v3.parity.bth.toml"
/home/marielle/.local/bin/bth parity validate --draft "$S5/draft_rust_v3.parity.bth.toml"
