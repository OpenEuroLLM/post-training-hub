"""Run the CPU author/reviewer journey in two fresh local clones.

Usage: uv run --locked --offline python scripts/qualify_checkout.py --output /tmp/hub-checkout-check

The source must be committed and clean; dependencies must already be in uv's
cache. The output directory must be new and outside the source checkout. It
retains private command logs, packets, workspaces and local Git commits. Only
summary.json is a compact result ledger. Nothing is pushed or uploaded.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import yaml


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(checkout, *arguments):
    return subprocess.check_output(
        ["git", "-C", str(checkout), "-c", "commit.gpgSign=false", *arguments], text=True
    ).strip()


def file_digests(directory):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.iterdir())}


class Journey:
    def __init__(self, source, output):
        self.source, self.output = source, output
        self.author = output / "author-checkout"
        self.reviewer = output / "reviewer-workspace"
        self.reviewer_checkout = output / "reviewer-checkout"
        self.commands = []
        self.sequence = 0
        self.command_lock = threading.Lock()
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "",
                    "HIP_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
                    "UV_PYTHON_DOWNLOADS": "never"}
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
            self.env.pop(name, None)

    def clone(self, source, destination, commit):
        with (self.output / f"{destination.name}-install.log").open("w") as log:
            subprocess.run(["git", "clone", "--no-hardlinks", str(source), str(destination)],
                           env=self.env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
            subprocess.run(["git", "-C", str(destination), "checkout", "--detach", commit],
                           env=self.env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=30)
            subprocess.run(["uv", "sync", "--locked", "--offline", "--group", "dev", "--python",
                            str(Path(sys.executable).resolve())], cwd=destination, env=self.env,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        git(destination, "config", "user.name", "CPU reference qualification")
        git(destination, "config", "user.email", "cpu-qualification@example.invalid")

    def hub(self, *arguments, reviewer=False):
        checkout = self.reviewer_checkout if reviewer else self.author
        workspace = self.reviewer if reviewer else self.author
        argv = [str(checkout / ".venv/bin/hub"), *map(str, arguments),
                "--workspace", str(workspace), "--json"]
        with self.command_lock:
            self.sequence += 1
            number = self.sequence
        prefix = self.output / "raw-commands" / f"{number:02d}-{arguments[0]}"
        prefix.with_suffix(".argv.json").write_text(json.dumps(argv, indent=2) + "\n")
        started = time.monotonic()
        result = subprocess.run(argv, cwd=checkout, env=self.env, capture_output=True, text=True, timeout=120)
        prefix.with_suffix(".stdout").write_text(result.stdout)
        prefix.with_suffix(".stderr").write_text(result.stderr)
        response = json.loads(result.stdout)
        with self.command_lock:
            self.commands.append({"step": number, "argv": argv, "exit_code": result.returncode,
                                  "elapsed_seconds": time.monotonic() - started, "response": response})
            self.commands.sort(key=lambda command: command["step"])
            (self.output / "commands.json").write_text(json.dumps(self.commands, indent=2) + "\n")
        print(f"Step {number:02d}: hub {arguments[0]} -> exit {result.returncode}", flush=True)
        require(result.returncode == 0 and response["ok"] is True, f"Step {number} failed: {response}")
        return response["result"]

    def run_arms(self, frozen, **options):
        def arm(name):
            return self.hub("run", frozen["locks"][name],
                            "--site", "local" if name == "baseline" else "slurm-shim", **options)
        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(arm, ("baseline", "treatment")))

    def compare(self, runs, **options):
        return self.hub("compare", *(run["evaluation"] for run in runs), **options)

    def commit(self, message):
        git(self.author, "add", ".gitignore", "models", "fixtures")
        if (self.author / "recipes").exists():
            git(self.author, "add", "recipes")
        git(self.author, "commit", "-m", message)
        require(not git(self.author, "status", "--porcelain"), "Author checkout must stay clean after commit.")

    def run(self, implementation_commit):
        self.clone(self.source, self.author, implementation_commit)
        require(self.hub("doctor")["ready"], "The cloned CPU environment is not ready.")
        created = self.hub("init", self.author, "--in-place")
        self.commit("Author clean-checkout CPU qualification campaign")
        author_commit = git(self.author, "rev-parse", "HEAD")
        frozen = self.hub("freeze", created["experiment"])
        partial = self.hub("run", frozen["locks"]["baseline"], "--fault", "uncommitted")
        require(partial["state"] == "incomplete", "Fault injection did not retain the partial checkpoint.")
        with ThreadPoolExecutor(max_workers=2) as pool:
            left = pool.submit(self.hub, "run", frozen["locks"]["baseline"], "--parent",
                               partial["checkpoint"], "--continuation", "resume")
            right = pool.submit(self.hub, "run", frozen["locks"]["treatment"], "--site", "slurm-shim")
            runs = [left.result(), right.result()]
        compared = self.compare(runs)
        require(all(row["optimizer_steps"] == frozen["plan"]["arms"]["baseline"]["steps"]
                    for row in compared["realized_training_budgets"]), "Resume changed cumulative optimizer steps.")
        scope = "simulation/prelude/reference/sft"
        target = frozen["plan"]["arms"]["treatment"]["data_build"]
        decision = self.hub("recommend", scope, target, "--evidence", compared["comparison"],
                            "--rationale", "Independent local CPU qualification")
        forked = [self.hub("run", frozen["locks"][arm], "--parent", runs[0]["checkpoint"],
                           "--continuation", "fork") for arm in ("baseline", "treatment")]
        require(len(self.compare(forked)["ancestry_data_admission"][0]) == 3, "Fork ancestry was lost.")
        spec = yaml.safe_load(Path(created["experiment"]).read_text())
        spec["experiment_id"] = "qualification-next-release"
        next_spec = self.author / "models/prelude/qualification-next/experiments/judge-ab.yaml"
        next_spec.parent.mkdir(parents=True)
        next_spec.write_text(yaml.safe_dump(spec, sort_keys=False))
        self.commit("Author second independent CPU release experiment")
        next_frozen = self.hub("freeze", next_spec)
        next_comparison = self.compare(self.run_arms(next_frozen))
        self.hub("recommend", "simulation/prelude/qualification-next/sft", target,
                 "--evidence", next_comparison["comparison"], "--rationale", "Independent release scope")
        require(self.hub("recommendation", scope)["current"]["decision_id"] == decision["decision"],
                "The second release changed the first release decision.")
        changes = self.output / "scorer-change.json"
        changes.write_text(json.dumps({"scorer": "fixture-score-v2"}))
        repaired = [self.hub("replay", run["evaluation"], "--repair", "numeric", "--changes", changes)
                    for run in runs]
        repaired_comparison = self.compare(repaired)
        packet = self.output / "private-packet"
        prepared = self.hub("review", "prepare", compared["comparison"], "--output", packet)
        review = prepared["report"]
        require(review["schema_version"] == 2, "Expected the current review schema.")
        for checkout_kind in ("tool_checkout", "workspace_checkout"):
            require(review[checkout_kind]["tracked_dirty"] is False
                    and review[checkout_kind]["untracked_code"] is False, "Review contains dirty code provenance.")
        committed_report = self.author / "models/prelude/reference/reports/qualification/review.json"
        committed_report.parent.mkdir(parents=True)
        shutil.copyfile(packet / "review.json", committed_report)
        self.commit("Retain sanitized CPU qualification report")
        self.hub("review", "verify", packet, "--report", committed_report)
        comparisons = [compared["comparison"], repaired_comparison["comparison"], next_comparison["comparison"]]
        first, second = self.output / "report-a", self.output / "report-b"
        exported = self.hub("report", *comparisons, "--packet", packet, "--output", first)
        self.hub("report", *comparisons, "--packet", packet, "--output", second)
        require(exported["panels"] == 2 and exported["evaluations"] == 6, "Report lost protocol panels or evaluations.")
        require(file_digests(first) == file_digests(second), "Repeated report bytes differ.")
        checked = self.hub("report", "--verify", first)
        require(checked["verified"] and not checked["evidence_verified"], "Report verification scope changed.")
        final_author_commit = git(self.author, "rev-parse", "HEAD")
        self.clone(self.author, self.reviewer_checkout, final_author_commit)
        imported = self.hub("review", "import", packet, reviewer=True)
        require(imported["locks"] == frozen["locks"], "Review import changed the locks.")
        reproduced = self.compare(self.run_arms(frozen, reviewer=True), reviewer=True)
        for field in ("metrics", "realized_training_budgets"):
            require(reproduced[field] == compared[field], f"Independent reviewer {field} differ.")
        author_report, reviewer_report = self.output / "author-shared-report", self.output / "reviewer-shared-report"
        self.hub("report", compared["comparison"], "--packet", packet, "--output", author_report)
        self.hub("report", compared["comparison"], "--packet", packet, "--output", reviewer_report, reviewer=True)
        require(file_digests(author_report) == file_digests(reviewer_report), "Independent report bytes differ.")
        require(self.hub("recommendation", scope, reviewer=True)["current"] is None,
                "Import installed the author's mutable recommendation.")
        require(not git(self.author, "status", "--porcelain")
                and not git(self.reviewer_checkout, "status", "--porcelain"), "A qualification checkout is dirty.")
        require(len(self.commands) == 32, "Expected the complete 32-command journey.")
        summary = {"schema_version": 1, "passed": True, "simulation": True, "gpu_used": False,
                   "implementation_commit": implementation_commit, "author_commit": author_commit,
                   "final_author_commit": final_author_commit, "commands": len(self.commands),
                   "comparison": compared["comparison"], "packet_id": review["packet_id"],
                   "report_id": exported["report_id"], "report_panels": exported["panels"],
                   "report_evaluations": exported["evaluations"], "report_files": file_digests(first),
                   "independent_rerun_metrics_match": True, "independent_export_bytes_match": True,
                   "parallel_release_isolation": True, "partial_resume_and_fork": True,
                   "source_checkout_clean": True, "recommendations_not_imported": True, "published": False,
                   "review_schema_version": review["schema_version"], "code_digest": review["code_digest"],
                   "dependency_digest": review["dependency_digest"], "reviewer_separate_checkout_and_environment": True,
                   "reviewer_checkout_commit": git(self.reviewer_checkout, "rev-parse", "HEAD")}
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Clean committed local checkout to qualify (default: this repository)")
    parser.add_argument("--output", type=Path, required=True, help="New private evidence directory outside the source checkout")
    arguments = parser.parse_args()
    source, output = arguments.source.resolve(), arguments.output.resolve()
    require(not output.is_relative_to(source), "Choose an output directory outside the source checkout.")
    require(shutil.which("uv"), "Install uv and populate its locked dependency cache first.")
    require(not git(source, "status", "--porcelain"), "Commit source changes before qualification.")
    commit = git(source, "rev-parse", "HEAD")
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw-commands").mkdir()
    result = Journey(source, output).run(commit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
