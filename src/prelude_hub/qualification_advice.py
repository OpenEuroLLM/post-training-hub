"""Read-only declared coverage advice shared by the SFT front doors."""

from collections import Counter
from pathlib import Path

from .errors import HubError
from .qualification_registry import (load_catalog, load_observations, load_target, match,
                                     related_observations)


DEFAULT_TARGETS = Path(__file__).resolve().parents[2] / "qualification/environment/targets.yaml"


def plain(value):
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in str(value))


def advice_for_run(run, *, site=None, targets=None):
    """Compare the selected run/site, never a guessed site or a Cartesian matrix.

    This describes declared coverage. Worker host/runtime attestation remains
    unknown even when a historical reviewed record matches the declaration.
    """
    run = Path(run).resolve()
    if run.is_dir():
        run = run / "run.yaml"
    path = Path(targets).resolve() if targets is not None else DEFAULT_TARGETS
    selected_site = Path(site).resolve() if site is not None else None
    result = {"kind": "qualification_advice", "results": [], "observations": [],
              "runtime_verified": False, "release_eligible": False,
              "verification_scope": "catalog_declarations_before_native_preparation",
              "effective_config_verified": False,
              "current_runtime": "unknown", "runtime_gaps": [
                  "current_host_stack_not_observed", "current_worker_runtime_not_observed",
                  "current_workload_not_observed"],
              "claim": "Declared coverage advice only; current worker runtime is unverified.",
              "next": "Import a scoped native check and review the missing runtime, workload and source bindings."}
    try:
        config, records = load_catalog(path)
        observations = load_observations(config, path.parent)
        relevant = {}
        for spec in config["targets"]:
            if (path.parent / spec["run"]).resolve() != run:
                continue
            # A run may have several independent site/runtime/workload pairs.
            # A new site must never inherit a different pair's declarations,
            # including when its file happens to contain identical settings.
            if selected_site is not None and (spec["site"] is None
                    or (path.parent / spec["site"]).resolve() != selected_site):
                continue
            selected = dict(spec, run=str(run), site=str(selected_site) if selected_site is not None else None)
            target = load_target(selected, path.parent)
            for row in match(target, records):
                row["related_observations"] = related_observations(target, observations)
                for observation in row["related_observations"]:
                    relevant.setdefault((observation["import_id"], observation["key"]), observation)
                result["results"].append(row)
        result["observations"] = list(relevant.values())
        if not result["results"]:
            result["results"] = [_unknown("No intended run/site pairing registered for the selected site."
                                          if selected_site is not None else "No intended run/site pairing registered.")]
    except (HubError, OSError, KeyError, TypeError) as error:
        if targets is not None:
            raise HubError("QUALIFICATION_ADVICE", "Explicit qualification catalog is invalid or unavailable.",
                           str(path), "Correct the catalog before retrying.") from error
        # An installed/login-host controller may not have the repository catalog
        # or a YAML reader. That is an advisory gap, never a reason to skip the
        # ordinary source/runtime integrity checks or fabricate coverage.
        result["results"] = [_unknown("Qualification catalog unavailable; supply --qualification-targets.")]
    return result


def _unknown(reason):
    return {"target": "selected-run", "capability": "site_binding", "status": "unknown",
            "evidence": [], "differences": [reason], "release_eligible": False}


def brief(report):
    counts = Counter(row["status"] for row in report["results"])
    counts_text = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    observations = report.get("observations", [])
    gaps = sorted({gap for row in report["results"] if row["status"] != "matched"
                   and row.get("capability") != "profile_binding" for gap in row["differences"]})
    profiles = sum(row.get("capability") == "profile_binding" for row in report["results"])
    if profiles:
        gaps.append(f"{profiles} unpaired profile groups (paths in --json)")
    lines = [f"Declared qualification coverage: {counts_text}; current worker runtime unverified."]
    if gaps:
        lines.append("Coverage gaps: " + ", ".join(plain(gap) for gap in gaps))
    if observations:
        lines.append(f"Scoped observations retained: {len(observations)}; these do not satisfy coverage.")
    return "\n".join(lines)


def describe(report):
    lines = [brief(report)]
    for item in report.get("observations", []):
        lines.append("Observed scope: " + plain(item["native_scope"])
                     + f"; outcome {plain(item['outcome'])}; real GPU {item['real_gpu_execution']}; simulation {item['simulation']}"
                     + "; cluster " + plain(item["cluster"])
                     + "; evidence " + plain(item["import_id"]))
        if item.get("coverage_differences"):
            lines.append("Coverage differs: " + ", ".join(item["coverage_differences"]))
        lines.append("Missing qualification facts: " + ", ".join(plain(gap) for gap in item["qualification_gaps"]))
    lines.append("Use --json for per-capability results, exact source pins and full limits. No release approval.")
    return "\n".join(lines)
