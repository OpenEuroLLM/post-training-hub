"""Recursive controls for data studies, independently of authored artifact names."""
from copy import deepcopy

from .errors import HubError
from .identity import digest


def signature(hub, selection: str) -> dict:
    result = {}
    active = set()
    def visit(reference, weight):
        reference = hub.resolve(reference, "selection")
        if reference in active:
            raise HubError("LINEAGE_CYCLE", "Mixed selection ancestry contains a cycle.", reference)
        active.add(reference)
        build = hub.store.get(reference)["payload"]
        if "mix_members" in build:
            for member in build["mix_members"]:
                visit(member["selection"], weight * member["weight"])
        else:
            canonical = hub.store.get(build["population"])["payload"]
            source = canonical["source"]
            if source in result:
                raise HubError("POPULATION_AMBIGUOUS", "A controlled data study needs one leaf selection per source pin.", source,
                               "Combine disjoint subsets into one authored source recipe before comparing source weights.")
            judge = build.get("judge")
            if judge is None:
                judge = [{"kind": item["payload"]["sidecar"]["kind"], "recipe": item["payload"]["sidecar"]["recipe_id"]}
                         for item in (hub.store.get(ref) for ref in build["inputs"])
                         if item["kind"] == "annotation" and item["payload"]["sidecar"]["kind"].startswith("judge-")]
            result[source] = {"selection": reference, "canonical": build["population"], "judge": judge,
                "selection_policy": build["selection"]["policy"], "preparation": build["preparation"]["receipt"]["policy"],
                "scope": build.get("decontamination_suite"), "weight": weight,
                "canonicalizer": {"adapter": canonical.get("adapter"), "mapping": canonical.get("mapping") or {}},
                "cleaning": canonical["cleaning"]["policy"], "review": build.get("dataset_review")}
        active.remove(reference)
    visit(selection, 1)
    return deepcopy(result)


def check_populations(hub, arms: dict, builds: dict, control: str, *, final: bool = False) -> dict:
    signatures = {name: signature(hub, arm["data_build"]) for name, arm in arms.items()}
    left, right = (signatures[name] for name in ("baseline", "treatment"))
    shared = set(left) & set(right)
    if control == "same_canonical" and builds["baseline"]["population"] != builds["treatment"]["population"]:
        raise HubError("DIFFERENT_POPULATIONS", "Selection ablations must share the same pre-judge canonical population.",
                       hint="Use same_source for pre-judge cleaner changes or declared_sources for an intentional mix change.")
    if control == "same_source" and set(left) != set(right):
        raise HubError("POPULATION_CONTROL", "Cleaner ablations require the same source pins.")
    fixed = {"judge", "selection_policy", "preparation", "scope", "weight"}
    if control == "same_canonical":
        fixed = {"canonical", "canonicalizer", "cleaning", "preparation", "scope", "weight"}
    elif control == "declared_sources":
        fixed = (fixed - {"weight"}) | {"canonical", "canonicalizer", "cleaning"}
    mismatches = {source: sorted(key for key in fixed if left[source][key] != right[source][key])
                  for source in sorted(shared)}
    mismatches = {source: keys for source, keys in mismatches.items() if keys}
    if mismatches:
        raise HubError("PLAN_POPULATION_UNDECLARED", f"Shared source controls changed: {mismatches}.", control,
                       f"For {control}, keep these shared-source controls fixed: {', '.join(sorted(fixed))}; compare the other change in its own study.")
    scoped = final or any(leaf["scope"] is not None for values in signatures.values() for leaf in values.values())
    for name, leaves in signatures.items():
        for leaf in leaves.values():
            if scoped and leaf["scope"] != arms[name]["eval_suite"]:
                raise HubError("DECONTAMINATION_SCOPE", "This leaf lacks the experiment's exact evaluation scan scope.", leaf["selection"],
                               f"Reselect that source with --suite {arms[name]['eval_suite']}; nested mixes do not expand scan coverage.")
    changes = {"added_sources": sorted(set(right) - set(left)), "removed_sources": sorted(set(left) - set(right)),
               "reweighted_sources": {source: [left[source]["weight"], right[source]["weight"]]
                                      for source in sorted(shared) if left[source]["weight"] != right[source]["weight"]},
               "varied_controls": sorted({key for source in shared for key in left[source]
                                          if key not in {"selection", "canonical", "review"}
                                          and left[source][key] != right[source][key]})}
    # Canonical identity also binds authored recipe spelling. Compare the actual
    # policies and prepared content before declaring that a data treatment exists.
    semantic = [{source: {k: v for k, v in leaf.items() if k not in {"selection", "canonical", "review"}}
                 for source, leaf in values.items()} for values in signatures.values()]
    if (arms["baseline"]["data_build"] != arms["treatment"]["data_build"] and semantic[0] == semantic[1]
            and digest([{k: row[k] for k in ("source_record_id", "input_ids", "labels")} for row in builds["baseline"]["preparation"]["examples"]])
            == digest([{k: row[k] for k in ("source_record_id", "input_ids", "labels")} for row in builds["treatment"]["preparation"]["examples"]])):
        raise HubError("NO_DATA_TREATMENT", "These builds differ only in authoring or review metadata, not in data choices.")
    return {"signatures": signatures, **changes}
