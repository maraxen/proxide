---
title: Bathos recording rules for proxide
description: 'Rules for writing .bth.toml sidecars and running bth in proxide: clean commits, exact-agreement metric, wording of [[use]].purpose'
status: final
task_id: 261230_placer-and-parameter-fidelity
date: '261230'
---
# Bathos recording rules for proxide

Read this before you write or edit a `.bth.toml` sidecar, or run `bth run`.

1. **Commit before you run.** Run `bth run` only on a clean commit: `git status --short` must be empty. A dirty tree marks the run dirty, and the record cannot be used as a finding.
2. **Exact agreement uses `compare_bitwise` and `sealed_dump`.** When two outputs should match bit for bit, set the metric to `bathos.parity.metrics:compare_bitwise@builtin` and the reference to a `sealed_dump.v1` archive. Examples: `scripts/validation/gaff2_parity/gaff2_typing.parity.bth.toml`, `scripts/validation/gaff2_parity/produce_parmed_sealed_dump.bth.toml`. Use a tolerance metric only when exact equality does not hold and the tolerance is stated by the owner.
3. **Do not write the bare word "parity" in `[[use]].purpose`.** Bathos's report lint flags it, even inside phrases such as "within-tolerance parity", and the report fails to render. Write "agreement" instead.
4. **Use `bth`, never `uv run bth`.**

