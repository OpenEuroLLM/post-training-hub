"""Editable admission drafts from observed bounded-source facts, never approvals."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path

import yaml

from .admission import REVIEW_SCHEMA
from .errors import HubError
from .source_evidence import dimension


def scaffold_review(hub, canonical: str) -> dict:
    canonical = hub.resolve(canonical, "canonical")
    population = hub.store.get(canonical)["payload"]
    if population.get("operation") == "mix":
        raise HubError("ADMISSION_SCAFFOLD_MIX", "Review each source population before mixing; a mix cannot replace its member reviews.", canonical)
    source_id = population["source"]
    source = hub.store.get(source_id)["payload"]
    namespace = source["namespace"]
    if "declared" in namespace:
        dataset = namespace["declared"]
    elif "repo" in namespace:
        provenance = source["provenance"].get("upstream_sample", {})
        dataset = namespace["repo"] + "@" + namespace["revision"] + "/" + provenance.get("config", "unknown") + "/" + provenance.get("split", "unknown")
    else:
        dataset = "local/retained-file@" + namespace["local_file_sha256"] + "/unknown/unknown"
    observed = Counter()
    records = population["records"] + [item["record"] for item in population["rejected"]]
    for record in records:
        component = dimension(record, "component") or "unresolved-component"
        group = dimension(record, "task") or ("tool_conversation" if any(message.get("tool_calls") for message in record["messages"]) else "conversation")
        language = record["declared_language"] or dimension(record, "answer_language") or "unknown"
        observed[(component, group, language)] += 1
    review = deepcopy(REVIEW_SCHEMA)
    review.update(dataset=dataset, source=source_id, canonical=canonical,
                  expected_components=sorted({component for component, _, _ in observed}), components=[])
    for name in review["expected_components"]:
        component = deepcopy(REVIEW_SCHEMA["components"][0])
        component.update(id=name, dataset=dataset, strata=[], reviews=[])
        for (found, group, language), count in sorted(observed.items()):
            if found != name:
                continue
            component["strata"].append({"group": group, "language": language})
            pending = deepcopy(REVIEW_SCHEMA["components"][0]["reviews"][0])
            pending.update(group=group, language=language, reviewer="UNASSIGNED", model="UNASSIGNED",
                           findings=f"Observed {count} retained source rows in this group, including any cleaning-rejected rows. Group/language are declared metadata or structural placeholders, not detected labels. No quality review has been performed; replace reviewed sample counts and evidence only after reviewing. The bounded sample does not establish complete corpus coverage.")
            component["reviews"].append(pending)
        review["components"].append(component)
    return review


def write_review_scaffold(hub, canonical: str, output: str | Path) -> dict:
    review = scaffold_review(hub, canonical)
    output = Path(output).absolute()
    if any(path.is_symlink() for path in (output, *output.parents)):
        raise HubError("ADMISSION_SCAFFOLD_PATH", "Review output and its parents cannot be symlinks.", str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(yaml.safe_dump(review, sort_keys=False, allow_unicode=True))
    except FileExistsError as exc:
        raise HubError("ADMISSION_SCAFFOLD_EXISTS", "Review output already exists; choose a new filename.", str(output)) from exc
    return {"output": str(output), "source": review["source"], "canonical": review["canonical"], "status": "review_pending"}
