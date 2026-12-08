# JSONSchemaBench run for the ICML 2027 paper

One timing pass of GLRMask static, GLRMask dynamic, llguidance and XGrammar on the CFA native harness.

## Pins
- GLRMask: this checkout (1.0.0-rc.2, 1acf35f72).
- CFA harness: IsaacBreen/constraint-framework-analysis at bef8016d, plus `cfa.patch`. The patch is the only change to CFA:
  - it ports the GLRMask runner to the 1.0 API;
  - it pins XGrammar to v0.2.9 (8f9a1279);
  - it builds XGrammar on Windows with MSVC (Visual Studio 17 2022, Release: /O2 /Ob2 /DNDEBUG).
- llguidance 1.9.1 (f0971424).
- Input: frozen final-jsb-v1 JSONSchemaBench, 9,558 schemas, commit ba103c73. Tokenizer: unsloth/Meta-Llama-3.1-8B-Instruct a2856192.

## Layout
`$ROOT/glrmask2` (this checkout) and `$ROOT/cfa`. The CFA runner depends on `../../../../glrmask2`.

## Commands
```sh
scripts/icml-2027/run.sh setup   # clone CFA at the pin and apply cfa.patch
scripts/icml-2027/run.sh build   # four runners plus the suite driver, release, --locked
INPUT_DIR=/path/to/jsb-input scripts/icml-2027/run.sh time
```

Options:
- `LIMIT=100` for a calibration run.
- `RAYON_NUM_THREADS=1 CFA_XGRAMMAR_MAX_THREADS=1` for single-thread compile.
- `CPU_AFFINITY=FFF` (the default) pins the run to the P-cores.

Each run writes `$ROOT/results/jsb-<stamp>/`:
- `environment.txt`: versions, compiler and flags, machine, power plan, wall time;
- `temps.tsv`: CPU temperature, load and free disk every 30 s;
- `run.log`;
- the harness output in `native/`.

To stop a run, kill the processes named `final-native`, `glrmask`, `glrmask_dynamic`, `llguidance` and `xgrammar2`. The harness runs copies of the runners under these names.

Check out with LF line endings (`core.autocrlf=false`), or `git apply cfa.patch` may fail.

## Status (8 Dec 2026)
Validated only up to a 100-schema calibration on a Windows laptop. Every attempt was stopped by CPU heat, and the full run is deferred to after 1.0.
