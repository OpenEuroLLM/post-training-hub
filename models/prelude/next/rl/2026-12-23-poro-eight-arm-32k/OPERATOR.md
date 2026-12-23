# Operator notes

## Render and launch with native commands

Set `RECIPE` to this directory, `BINDINGS` to a filled copy outside Git, `MODE` to `full` or `rehearsal`, and `OUTPUT` to a fresh rendered-config directory. Fill the bindings with inventoried paths, endpoints, and a unique run output path. The templates use Python `string.Template` leaves only; they are otherwise native Prime-RL TOML. Render them to a fresh output directory using this bounded CPU snippet. It rejects missing/unknown binding names and parses every result. It does not check asset availability or start jobs.

```bash
python3 - "$RECIPE" "$BINDINGS" "$MODE" "$OUTPUT" <<'PY'
import json, re, sys, tomllib
from pathlib import Path
from string import Template
recipe, bindings, mode, output = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
if mode not in ('full', 'rehearsal'):
    raise SystemExit('mode must be full or rehearsal')
b = json.loads(bindings.read_text())
values = b['paths'] | b['placement'] | b['output']
if len(values) != sum(len(b[k]) for k in ('paths', 'placement', 'output')):
    raise SystemExit('duplicate binding key')
values = {k: str(v) for k, v in values.items()}
needed = set().union(*(set(re.findall(r'\$\{([A-Z_]+)\}', p.read_text())) for p in (recipe / mode).glob('*.toml')))
if set(values) != needed:
    raise SystemExit(f'binding mismatch: missing={sorted(needed-set(values))}, unknown={sorted(set(values)-needed)}')
output.mkdir(parents=True, exist_ok=False)
for source in sorted((recipe / mode).glob('*.toml')):
    rendered = Template(source.read_text()).substitute(values)
    tomllib.loads(rendered)
    (output / source.name).write_text(rendered)
print(output)
PY
```

Use the selected native Prime-RL checkout and interpreter in the site's qualified allocation. Start one `inference @ OUTPUT/policy-inference.toml` instance per listed policy URL, using a distinct GPU and `--server.port 8001` for policy-1 (the template binds 8000); start `inference @ OUTPUT/judge-inference.toml` for the judge.

After all health endpoints are ready, start `orchestrator @ OUTPUT/orchestrator.toml --output-dir RUN_OUTPUT/run_default` and `torchrun --nproc-per-node N -m prime_rl.trainer.rl.train @ OUTPUT/trainer.toml --output-dir RUN_OUTPUT`.

The worksheet uses loopback addresses for one node. `N` and device visibility come from a qualified site layout. The two-GPU judge assignment serves on only one GPU at source TP1; the other is unused unless `--parallel.tp 2` is selected, recorded and qualified. Supply the fastText LID path through `FASTTEXT_LID_PATH`. The CLI `--output-dir` must match the rendered `RUN_OUTPUT` values. A configured 32K completion cap shares the 32K model context with the prompt; actual serving near that boundary remains unqualified.

For the rehearsal, verify observed rollout/reward coverage for every environment; equal configured ratios do not prove coverage in three steps. Follow the native owner's recovery process and retain full-state checkpoints; `resume_step` starts fresh here. Do not execute the historical `.sbatch` launcher as a Prelude workflow.

The policy inference template selects `vllm_extra.model_impl = "transformers"` as a Prelude compatibility candidate. Poro did not set this option; retain it as an explicit inference implementation difference and compare it before interpreting results. The source launcher used 16 policy instances; the worksheet offers two instances for an unqualified one-node placement.
