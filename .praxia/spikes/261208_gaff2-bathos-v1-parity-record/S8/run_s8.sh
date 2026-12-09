#!/usr/bin/env bash
set -u
cat << 'PYEOF' > /tmp/s8_probe.py
import hashlib, tempfile
from pathlib import Path
import numpy as np
from bathos.parity.npy_stdlib import StringArray, coerce_to_raw_array
from bathos.parity.sealed_dump_writer import write_sealed_dump
from bathos.parity.store import ParityStore
from bathos.parity.corpus import store_corpus_list
from bathos.parity.evidence import write_cell_evidence
from bathos.parity.schema import compute_cell_id
from bathos.parity.grader import _evaluate_per_input_manifest

with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    store = ParityStore(td_p / "store")
    pscript = td_p / "prod.py"
    pscript.write_text("# probe\n")
    arr = StringArray(shape=(2,), values=("c3", "hc"))
    try:
        coerce_to_raw_array(arr)
        print("COERCE_UNEXPECTED_SUCCESS")
    except Exception as e:
        print("COERCE_EXPECTED_FAIL:", type(e).__name__, e)
    try:
        write_sealed_dump(
            store=store,
            upstream_repo="https://github.com/phenix-project/geostd",
            upstream_commit="eaf8906a478e0fee4e6e6d3d3b2854d0fa13eabb",
            producer_script=pscript,
            arrays={"mol1": arr},
            producer_run_id="run_s8_1234",
        )
        print("STR_DUMP_UNEXPECTED_SUCCESS")
    except Exception as e:
        print("STR_DUMP_EXPECTED_FAIL:", type(e).__name__, e)

    sd = write_sealed_dump(
        store=store,
        upstream_repo="https://github.com/phenix-project/geostd",
        upstream_commit="eaf8906a478e0fee4e6e6d3d3b2854d0fa13eabb",
        producer_script=pscript,
        arrays={"mol1_types": np.array([1, 2], dtype=np.int64), "mol2_types": np.array([3, 4], dtype=np.int64)},
        producer_run_id="run_s8_1234",
    )
    print("INT_DUMP_OK:", sd.dump_sha256[:12])
    d1 = hashlib.sha256(b"mol1").hexdigest()
    csha = store_corpus_list(store, [d1])
    cid = compute_cell_id("assign", "u1", {"k": 1}, {"corpus": "c"}, "production_shape", "fixture")
    w = write_cell_evidence(
        store=store,
        record_id="rec-s8",
        run_id="run_s8_ev1",
        cell_id=cid,
        per_input=[{"input_digest": d1, "status": "ok", "ours": {"mol1_types": np.array([1, 2], dtype=np.int64)}}],
    )
    import json
    manifest = json.loads(Path(w.manifest_path).read_text())
    ev = _evaluate_per_input_manifest(
        manifest=manifest,
        declaration={"use": [{"id": "u1", "parity_kind": "bitwise", "min_n": 1}]},
        plan_cell={"use_id": "u1", "corpus_sha256": csha, "pooling_rule": "per_input"},
        declared_kind="bitwise",
        ref_kind="sealed_dump",
        ref_entry={"kind": "sealed_dump", "identity": {"dump_sha256": sd.dump_sha256}},
        store=store,
        sealed_dump_cache={},
        rid="run_s8_ev1",
        m_sha=w.manifest_sha256,
        input_key=(("run_s8_ev1",), ()),
        inp={"corpus": "c"},
        ref_source="amber-geostd",
        manifest_ev_level="smoke",
    )
    print("PER_INPUT_EVAL:", ev.get("verdict"), ev.get("reason"), ev.get("per_input_results"))
PYEOF
/home/marielle/.local/share/uv/tools/bathos/bin/python3 /tmp/s8_probe.py 2>&1
