"""Shared observations for the Prelude S512, B8 matched runtime control.

The frameworks still own batching, losses, backward and optimizer updates.
These observations establish engineering execution, never gradient parity.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

ROWS_SHA = "df40da456579c13a15b5987a1aa7405e3d093834f2de74e086a94cc1ec7f97b6"
MODEL_SHA = "58b1ea3c382caf88d02f01a3165b65cd01196c6726fc3c486e89b9da207b0847"
TIMING = ("Synchronize before acquisition of the update's batches; include acquisition, "
          "supervised-token counting, forward/backward, clipping, optimizer and scheduler "
          "bookkeeping; synchronize before stop. Exclude initialization, external logging "
          "and checkpoint/export. Cross-rank MAX aggregation is after stopping. "
          "TRL includes in-step entropy/token accuracy but excludes its later logging/loss gather; "
          "Megatron includes train_step loss reduction and native timers. Accelerate look-ahead "
          "can shift collation cost between updates. These scopes are not identical end-to-end timings.")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def file_pin(path):
    path = Path(path)
    with path.open("rb") as stream:
        identity = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": identity, "bytes": path.stat().st_size}


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_pin(value):
    path = Path(inspect.getsourcefile(value)).resolve()
    return {"path": str(path), **file_pin(path)}


def verify_known_sources(sources, group):
    pins = json.loads((Path(__file__).parent / "gradient-source-pins.json").read_text())
    for relative, expected in pins[group].items():
        matches = {(observed["path"], observed["sha256"]) for observed in sources.values()
                   if observed["path"].endswith("/" + relative)}
        need(len(matches) == 1, "Require one observed source file for " + relative)
        need(next(iter(matches))[1] == expected, "Known training source changed: " + relative)


@contextmanager
def replaced(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield original
    finally:
        setattr(owner, name, original)


def load_rows(path):
    need(file_pin(path)["sha256"] == ROWS_SHA, "Use the identified released control rows.")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    need(len(rows) == len({row["id"] for row in rows}) == 16, "Expected sixteen unique row IDs.")
    for row in rows:
        need(len(row["tokens"]) == len(row["loss_mask"]) == 513
             and row["loss_mask"][0] == row["loss_mask"][-1] == 0
             and row["cu_seqlens"] == row["cu_seqlens_padded"] == [0, 512]
             and all(type(v) is int and v in (0, 1) for v in row["loss_mask"])
             and sum(row["loss_mask"]) > 0, "Invalid frozen row/shift/boundary contract.")
    return rows


def add_windows(parser):
    parser.add_argument("--diagnostic-steps", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--measured-steps", type=int, default=2)


def windows(args):
    values = (args.diagnostic_steps, args.warmup_steps, args.measured_steps)
    need(all(type(v) is int and v >= 0 for v in values) and values[0] >= 2 and values[2] > 0,
         "Use at least two diagnostic steps, nonnegative warmup and positive measured steps.")
    return values


def rank_max(torch, elapsed, peak):
    need(torch.distributed.get_world_size() == 8, "Expected eight actual distributed ranks.")
    values = torch.tensor([elapsed, peak], dtype=torch.float64, device="cuda")
    torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX)
    return values.tolist()


def cpu(value):
    return None if value is None else value.detach().cpu().tolist()


def optimizer_groups(optimizer):
    groups = optimizer.param_groups
    need(bool(groups), "Actual optimizer groups are absent.")
    result = []
    for group in groups:
        settings = {key: group[key] for key in ("lr", "betas", "eps", "weight_decay")}
        need(settings == {"lr": 1e-5, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0}
             or settings == {"lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
             "Actual optimizer differs from the declared AdamW control.")
        parameters = group["params"]
        result.append({"settings": settings, "parameter_count": len(parameters),
                       "parameter_dtypes": sorted({str(p.dtype) for p in parameters}),
                       "parameter_elements": sum(p.numel() for p in parameters)})
    need(sum(group["parameter_count"] for group in result) > 0, "Optimizer has no local parameters.")
    return result


class Recorder:
    def __init__(self, output, rank, rows, framework, device, *, counts=(2, 0, 2),
                 aggregate, clock=time.monotonic):
        need(type(rank) is int and 0 <= rank < 8, "This control requires eight ranks.")
        need(framework in ("trl", "megatron"), "Unknown control framework.")
        self.output, self.rank, self.rows = Path(output), rank, rows
        self.framework, self.device, self.clock = framework, device, clock
        self.counts, self.aggregate = counts, aggregate
        need(len(counts) == 3 and all(type(v) is int and v >= 0 for v in counts)
             and counts[0] >= 2 and counts[2] > 0, "Invalid diagnostic/warmup/measured windows.")
        self.step, self.started, self.updates = 0, None, 0
        self.native_dp_rank = None
        self.pending, self.sample_ids, self.events = [], [], []
        self.after_timer, self.raw_loss = [], None
        self.path = self.output / f"rank-{rank}.jsonl"
        self.path.touch(exist_ok=False)

    @property
    def diagnostic(self):
        return self.step < self.counts[0]

    @property
    def phase(self):
        return "diagnostic" if self.diagnostic else (
            "warmup" if self.step < sum(self.counts[:2]) else "measured")

    @property
    def denominator(self):
        return sum(sum(r["loss_mask"][1:]) for r in
                   self.rows[self.step % 2 * 8:self.step % 2 * 8 + 8])

    def record(self, kind, **value):
        self.pending.append({"kind": kind, "step": self.step, **value})

    def flush(self):
        with self.path.open("a") as stream:
            for value in self.pending:
                stream.write(json.dumps(value, allow_nan=False) + "\n")
        self.events.extend(self.pending)
        self.pending.clear()

    def begin(self):
        need(self.started is None and self.step < sum(self.counts), "Unexpected or overlapping optimizer update.")
        self.device.synchronize()
        self.device.reset_peak_memory_stats()
        self.sample_ids = []
        self.after_timer, self.raw_loss = [], None
        self.started = self.clock()

    def consume(self, indices):
        need(self.started is not None, "A batch was consumed outside its timed update.")
        need(all(type(i) is int and 0 <= i < 16 for i in indices), "Invalid actual dataset indices.")
        self.sample_ids.extend(indices)

    def updated(self):
        need(self.started is not None, "Optimizer update occurred outside the observed interval.")
        self.updates += 1

    def finish(self):
        need(self.started is not None, "No active update to finish.")
        self.device.synchronize()
        elapsed = self.clock() - self.started
        peak = self.device.max_memory_allocated()
        if self.framework == "trl":
            expected = [self.step * 8 % 16 + self.rank]
        else:
            need(self.native_dp_rank in (0, 1), "Observe the actual native DP rank before sampling.")
            expected = [(self.step * 8 + micro * 2 + self.native_dp_rank) % 16 for micro in range(4)]
        need(self.sample_ids == expected, "Actual row IDs/order differ from the matched global batch.")
        need(self.updates == self.step + 1, "Missing, repeated or skipped native optimizer update.")
        need(math.isfinite(elapsed) and elapsed > 0 and type(peak) is int and peak > 0,
             "Invalid actual duration or memory observation.")
        for observe in self.after_timer:
            observe()
        self.after_timer.clear()
        max_elapsed, max_peak = self.aggregate(elapsed, peak)
        need(math.isfinite(max_elapsed) and max_elapsed >= elapsed and max_peak >= peak,
             "Invalid cross-rank maximum duration or memory.")
        self.record("step-complete", elapsed_seconds=elapsed, peak_allocated_bytes=peak,
                    max_rank_elapsed_seconds=max_elapsed, max_rank_peak_allocated_bytes=int(max_peak),
                    phase=self.phase, measured=self.phase == "measured", row_indices=list(self.sample_ids),
                    sample_ids=[self.rows[i]["id"] for i in self.sample_ids],
                    expected_global_supervised_denominator=self.denominator)
        self.flush()
        self.started = None
        self.step += 1

    def completed(self):
        need(self.step == self.updates == sum(self.counts) and self.started is None,
             "All requested successful updates are required.")


def verify_trl_batch(recorder, inputs, indices, denominator):
    need(len(indices) == 1, "TRL control has one example per rank.")
    row = recorder.rows[indices[0]]
    labels = [token if mask else -100 for token, mask in zip(row["tokens"][:-1], row["loss_mask"][:-1])]
    need(cpu(inputs["input_ids"]) == [row["tokens"][:-1]] and cpu(inputs["labels"]) == [labels]
         and cpu(inputs["attention_mask"]) == [[1] * 512] and float(denominator) == recorder.denominator,
         "Actual TRL model inputs or global denominator differ from frozen rows.")
    recorder.record("actual-trainer-input", row_indices=indices, sample_ids=[row["id"]],
                    input_ids=cpu(inputs["input_ids"]), labels=cpu(inputs["labels"]),
                    attention_mask=cpu(inputs["attention_mask"]), global_supervised_denominator=int(denominator))


def completion(recorder, args, sources, checkpoint):
    recorder.completed()
    return {"schema_version": 1, "kind": "megatron_comparison_training" if recorder.framework == "megatron"
            else "trl_comparison_training", "status": "completed", "completed_steps": recorder.step,
            "simulation": False, "checkpoint": checkpoint,
            "source_model": {"path": str(args.hf_model.resolve()), "weight_sha256": MODEL_SHA},
            "source_revisions": json.loads((Path(__file__).parent / "provenance.json").read_text())["source_repositories"],
            "source_revision_scope": "Declared preserved snapshot references; observed_sources identifies the actual imported files. Site bundle verification remains required.",
            "observed_sources": sources, "rows_sha256": ROWS_SHA, "timing_scope": TIMING,
            "world_size": 8,
            "layout": {"TP": 1, "PP": 4, "DP": 2, "CP": 1} if recorder.framework == "megatron"
                      else {"TP": 1, "PP": 1, "DP": 8, "CP": 1, "zero_stage": 3},
            "rank_traces": {str(rank): {"path": str((recorder.output / f"rank-{rank}.jsonl").resolve()),
                                        **file_pin(recorder.output / f"rank-{rank}.jsonl")} for rank in range(8)},
            "step_windows": dict(zip(("diagnostic", "warmup", "measured"), recorder.counts)),
            "numerical_parity_qualified": False, "gradient_parity_qualified": False,
            "scope": "Engineering execution; configured measurement window does not by itself establish steady state or numerical parity."}


def observe_norm(recorder, value):
    value = float(value)
    need(math.isfinite(value), "Actual optimizer gradient norm is nonfinite.")
    recorder.record("actual-global-preclip-norm", value=value, written_after_timer=True,
                    gradient_parity_qualified=False)
