#!/usr/bin/env bash
set -u
/home/marielle/.local/share/uv/tools/bathos/bin/python3 -c "
import tempfile
from pathlib import Path
import numpy as np
from bathos.parity.npy_stdlib import StringArray
from bathos.parity.sealed_dump_writer import write_sealed_dump
from bathos.parity.grader import _evaluate_per_input_manifest

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    arr = StringArray(shape=(2,), values=('c3', 'hc'))
    try:
        write_sealed_dump(td_p / 'dump_str', {'mol1': {'atom_types': arr}}, run_id='run_s7', git_commit='a'*40)
        print('STR_UNEXPECTED_SUCCESS')
    except Exception as e:
        print('STR_EXPECTED_FAIL:', type(e).__name__, e)

    sd = write_sealed_dump(
        td_p / 'dump_int',
        {'mol1_types': {'v': np.array([1, 2], dtype=np.int64)}, 'mol2_types': {'v': np.array([3, 4], dtype=np.int64)}},
        run_id='run_s7',
        git_commit='b'*40,
    )
    print('INT_DUMP_SHA:', sd.dump_sha256[:12])
    from bathos.parity.sealed_dump import load_sealed_dump_arrays
    loaded = load_sealed_dump_arrays(td_p / 'dump_int')
    manifest = {
        'run_id': 'run_ours_1',
        'cell_id': '0'*16,
        'per_input_records': [
            {'input_digest': 'c'*64, 'status': 'ok', 'ours': {'status': 'ok', 'arrays': {'mol1_types': {'npy_sha256': '0'*64}}}}
        ],
    }
    ev = _evaluate_per_input_manifest(
        manifest=manifest,
        use_entry={'parity_kind': 'bitwise', 'threshold': 1.0, 'min_n': 1},
        auth_ref={'kind': 'sealed_dump', 'identity': {'dump_sha256': sd.dump_sha256}},
        tolerances_by_id={},
        ours_arrays_by_run={'run_ours_1': {'mol1_types': np.array([1, 2], dtype=np.int64)}},
        sealed_dump_cache={sd.dump_sha256: loaded},
        reference_npz_cache={},
    )
    print('PER_INPUT_EVAL:', ev.get('verdict'), ev.get('reason'), ev.get('flags'))
" 2>&1
