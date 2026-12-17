# Review: native handoff v2 (source snapshot)

**Scope.** I read only the attached source. I made no infrastructure calls and did not inspect upstream template bodies. Each item is labelled either **demonstrated**, meaning it follows from the attached code, or **conditional**, meaning it depends on site or upstream behaviour I cannot see.

## Blockers

### B1. The code that actually runs is not pinned (demonstrated)

**Where.** In `prepare_native_campaign`, the manifest uses `"files": _inventory(output)`. That covers `producer/`, the exported copy. The only file read back from the run directory is:

```python
_write(output / "config.yaml", _read_regular(run_directory / "config.yaml"))
```

The CPU qualification asserts that `run / "src/post_training/methods/sft.py"` exists. So `prepare_run` freezes source into `run_dir/src`, and that frozen copy is what the launch uses. It is never hashed:
- not at prepare time,
- not compared on resume (the parent equality check covers patch, site, assets and authored files only),
- not checked by `collect_training`.

`docs/NATIVE_INTEGRATION.md` says "every exported source file [is] hashed". That is true, but it does not cover the executed bytes.

**Fix.**
1. Inside the lock, after the producer returns, take an inventory of whatever `prepare_run` froze (at least `src/` and `scripts/` if present), excluding `__pycache__`.
2. Require it to equal the corresponding subtree of `producer/`.
3. Record it as `native_frozen_files` in `body`.
4. On resume, require `inventory(run_dir frozen) == parent["native_frozen_files"]`.
5. In `collect_training` (v2), recompute and record match or mismatch.
6. Add `PYTHONDONTWRITEBYTECODE=1` to the pinned `env_file`, so `__pycache__` exclusion is not a hole.

### B2. Attempts are neither single-use nor ordered (demonstrated)

**Where.** The command is:

```python
argv = ["flock", ..., str(ownership_lock), "bash", result["launch_script"]]
```

The flock only prevents *overlap*. Nothing prevents the following:
- re-running a fresh handoff after it has already run (the v1 `launch.py` refused existing run output; v2 removed that guard);
- a stale queued job for attempt *N* running after attempt *N+1*;
- two resume handoffs prepared from the same parent (both pass `_verify_handoff(previous)` and acquire the lock one after the other);
- resuming before the parent attempt has been collected, even though the handoff README says "Collect the stopped attempt ... before resuming".

A stale attempt that starts after a completed run will let native resume select the final checkpoint and may rewrite run-level outputs such as `train_results.json`.

**Fix.** Keep the native launcher and add a POSIX-sh claim guard inside the flock (this is not a Trainer or runpy wrapper):

```python
guard = 'mkdir -- "$1" || exit 74; [ "$(cat -- "$2")" = "$3" ] || exit 75; exec bash -- "$4"'
argv = ["flock", "--exclusive", "--nonblock", "--conflict-exit-code", "73", str(ownership_lock),
        "/bin/sh", "-c", guard, "attempt-guard",
        str(execution_directory / "claimed"), str(current), attempt_id, result["launch_script"]]
```

- `current` is `run_directory.parent / ("." + run_directory.name + ".current-attempt")`.
- `attempt_id` is the execution directory name.
- Write `current` with `_write` as the last step after `_sync(output)`, still under `_run_lock`. A failed prepare then never becomes current.
- On resume, require `parent["execution_directory"]` name == contents of `current`. This rejects sibling and stale resumes.
- Optionally require a parent collection carrying a receipt.
- Map exit codes 73, 74 and 75 to "not started" in collection (see B5).

### B3. Resume pins different inputs from the ones it executes (demonstrated)

On resume, `request.yaml` is the parent's frozen `config.yaml`. Its fields therefore point at the parent's prepared files: `model.name_or_path`, `tokenizer_name_or_path`, `data.datasets[0].path`, `chat_template_path` and `preparation_reference`. The parent check in the code, however, does the following:

- It hashes the *current* binding's `paths["model_path"]` and `paths["tokenizer_path"]`. It compares only their inventories and never compares the paths. A different directory with identical contents passes, while the directory that is actually executed is never rehashed.
- It recomputes and writes `prepared.jsonl`, `preparation.json` and the effective template into the new handoff. These files are not used by the run and are not compared to the parent's.
- It never checks that `run_dir/config.yaml` still equals the parent's pinned `config.yaml` before or after the producer runs. The test asserts this, but the code does not.

**Fix.** In the `if parent:` block:

```python
_need(all(parent["local_paths"][k] == str(paths[k]) for k in ("model_path", "tokenizer_path", "output_root")), "Resume must bind the same asset paths.")
_need(file_entry(run_directory / "config.yaml") == parent["files"]["config.yaml"], "Native frozen config changed since the parent attempt.")
```

After building `files`, add:

```python
for n in ("prepared.jsonl", "preparation.json", "effective-template.jinja", "upstream-template.jinja"):
    _need({"bytes": len(files[n]), "sha256": bytes_digest(files[n])} == parent["files"][n], "Resume preparation differs from the executed parent preparation.", n)
```

After the producer returns, recheck the `config.yaml` equality.

### B4. Unvalidated paths cross into rendered shell (demonstrated from the patch context)

The patch context shows these patterns in the launch templates:
- `--bind "{{ mount }}"`
- `"{{ container_image }}"`
- an outer `bash -lc "..."` body

Double quotes do not neutralise `$`, backticks or `"`. The values involved come from the site file and the hub: bind mounts, image, `env_file`, `container.path`, the handoff `output` path (launch dir and `launch.env`) and the data paths. The patch whitelists only `runtime` and `gpu_flag`.

**Fix.** Before calling the producer, require every value that may be interpolated to match a conservative pattern:
- values: `str(output)`, `paths[*]`, `image`, `env_file`, each `bind_mounts` entry, `container.path`;
- pattern: `re.fullmatch(r"[A-Za-z0-9_./:+,=@-]+", v)`.

Fail with a message that names the key.

### B5. Receipt semantics are still v1 and per-run (demonstrated latent issue; misleading status)

**Run-level receipt locations.** `collect_training` still auto-discovers `run/process-result.json` and `.<run>.process-result.json`. Both are per-run locations shared by every v2 attempt.
- Any receipt written there blocks every later collection. For example, it trips "Explicit and native process results disagree", or `_receipt` rejects the foreign `handoff_id`.
- For `schema_version == 2`, ignore both locations. Accept only `--execution-receipt`, preferably required to sit under `manifest["execution_directory"]`.

**Lease conflict reported as a training failure.** In `_report`, `process["exit_code"] != 0 → "failed"`. Exit code 73 (lease conflict) would be reported as a failed training attempt, alongside checkpoints from earlier attempts.
- Map 73, 74 and 75 to `"not_started"`.
- Also copy `continuation` and `parent_handoff_id` into the report, so cumulative run-directory files are not read as this attempt's output.

## Reliability fixes

### R1. Path normalisation mismatch (demonstrated inconsistency; impact is conditional)

- `prepare_native_campaign` uses `output = Path(output).absolute()`.
- The patch returns `Path(launch_directory).resolve() / "launch.sh"`.
- The hub then requires `result["launch_script"] == str(output / "native-launch/launch.sh")`.

Any symlink in the handoff's parent path therefore fails preparation. Separately, `collect_training._path` rejects symlinked handoff paths.

**Fix.**
- Use `output = Path(os.path.realpath(output))` after the non-existence check.
- Document that collection takes the resolved path.

### R2. Exported patched source can be shadowed (conditional)

`_run` passes `{**os.environ, **OFFLINE}` and runs `producer/scripts/prepare_run.py`. An inherited `PYTHONPATH`, or an editable install of the checkout in `native_python`, can make `import post_training` resolve to the unpatched checkout. That would affect both what is validated and what is frozen.

**Fix.**
- For producer commands, set `PYTHONPATH=str(producer/"src")` and `PYTHONNOUSERSITE=1`.
- First run `[python, "-c", "import post_training;print(post_training.__file__)"]` and require the result to be under `producer/src`.

### R3. `git apply` result is not verified (conditional)

`git apply --unsafe-paths --directory=... ` runs with `cwd=producer`. If `output` lies inside some git worktree, `git apply` path handling changes, and hunks can be skipped while still exiting 0.

**Fix.**
- Run it with `GIT_CEILING_DIRECTORIES=str(output.parent)`.
- Better, pin the expected post-patch tree digest as a constant and require `_inventory(producer)` to match it.

### R4. Unleased run-level launcher (demonstrated by inference from the pre-patch return value)

Before the patch, a new run returned `run_dir/slurm/launch.sh` without calling `render_for_run_dir`. This implies `_prepare_new_run` renders that file.

With the patch, a fresh run gets both scripts:
- the per-attempt script;
- a run-level `slurm/launch.sh`, which has no flock or claim guard and is not refreshed on resume.

**Fix.** In the patch, when `--launch-directory` is given, suppress run-level rendering in `_prepare_new_run`. Alternatively, have the hub fail if `run_dir/slurm/launch.sh` exists.

### R5. Missing site key crashes with `KeyError` (demonstrated)

`site["slurm"]["gpus_per_node"]` raises `KeyError` when the key is absent. That is caught as `BaseException` and surfaces as a non-HubError. Validate it up front, together with `num_nodes`:

```python
_need(type(site["slurm"].get("gpus_per_node")) is int and site["slurm"]["gpus_per_node"] > 0, ...)
```

### R6. Handoff output could be placed inside the run directory (demonstrated, minor)

Nothing prevents a resume handoff `output` from being placed inside `run_directory`. Add the same separation check that collection already uses.

## Misleading UX

- **Batch-size mismatch (known).** The recipe sets `effective_batch_size: 1` while the LUMI site sets `gpus_per_node: 8`. I agree with your plan: a 1-GPU site default, with 8 GPUs as an explicit recipe choice. Optionally, add a hub pre-check that `effective_batch_size % (per_device * nodes * gpus) == 0` and names both files.
- **Wrong busy message in prepare.** `_run_lock` raises `NATIVE_COLLECTION_BUSY` with the text "Collect after it exits" even during prepare. Parameterise the code and message.
- **Inconsistent row count.** `source_rows: len(raw.splitlines())` counts blank lines; v1 does not.
- **Collection can block queued jobs.** `collect_training` hashes every checkpoint, including optimizer and RNG state, while holding the lease. A queued attempt that starts during collection exits 73 and wastes the allocation. Document this, or have the site adapter retry on 73.
- **Pinned site file includes scheduler fields.** The site file is pinned as a whole and carries outer-scheduler fields (account, partition, wall time) that the site adapter also owns. Changing only the wall time therefore forces a fork. Two sources for `gpus_per_node` can also drift. The site adapter should read resources from `command.json`.
- **Docs overstate source pinning.** The pinning sentence in the docs should say exported *and* frozen source once B1 lands.

## Unqualified scope (not bugs)

- **Lustre locking.** Cross-client flock depends on each mount using `flock` rather than `localflock`. Qualify each `output_root` filesystem, not just one.
- **Node crash.** After a node crash, the lease persists until Lustre evicts the client, so collection and resume will report busy until then.
- **Lease lifetime vs. step teardown.**
  - Lease lifetime follows the `flock`/`bash` process. Python launchers close inherited file descriptors, so ranks do not hold the lock.
  - This is fine inside a Slurm step. Collection after the step ends is safe; the receipt is written after `srun` returns, and inventory before/after mitigates partial windows.
- **GPU visibility.** The v1 one-GPU visibility check is gone. The site must give the single task all declared GPUs (no `--gpus-per-task=1` binding).
- **Checkpoint layouts.** The collector's checkpoint heuristics do not cover DeepSpeed or FSDP layouts. `resume_qualified: False` and checkpoint-step-only consumption are correctly stated.

## Test gaps to add

- Actual-upstream rendering with `gpus_per_node: 8`: assert `--multi_gpu` and the process count.
- Actual-upstream resume through `render_for_run_dir(..., launch_directory=...)`.
- Re-execution of a used or stale attempt returns 74/75 (B2).
- A sibling resume of the same parent is rejected (B2).
- Resume rejects changed `model_path` or changed run `config.yaml` (B3).
- A shell-metacharacter path is rejected (B4).
- A symlinked handoff parent (R1).
- A shadowing `PYTHONPATH` (R2).

## Verified sound

- **Lock path.** It is identical across prepare, the shell flock and collection. All three use a resolved `run_directory`, and acquisition is non-blocking.
- **Fresh runs.** Run names are unique, `new_run` is cross-checked, and the launch directory uses `exist_ok=False`.
- **Resume equality.** Resume checks authored files, site, patch and inventories, and the producer selects the checkpoint.
- **Preparation check.** The template and preparation reference are SHA-bound in the worker, and the population, collator and labels are checked before training.
- **Collection safety.** Collection never overwrites existing output, detects concurrent changes, and claims no optimizer restore, row consumption or release eligibility.