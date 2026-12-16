"""Metric-specific producer facts and reproducible reducers, independent of harnesses.

A scalar answer score cannot replace a confusion matrix, likelihood vector or
corpus statistic. This contract keeps their units, failure populations and item
sampling separate. The reference producer below emits explicitly synthetic facts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
import random

from .errors import HubError
from .identity import digest


FAMILIES = {"classification", "pairwise", "translation", "code", "likelihood"}
PRIMARY = {"classification": "accuracy", "pairwise": "preference_rate", "translation": "bleu", "code": "pass_at_k", "likelihood": "accuracy"}
REFERENCE_FAMILIES = {"nlp": "likelihood", "fluency": "pairwise", "translation": "translation", "drift": "classification", "safety": "classification", "code": "code"}


def _require(condition, message, location="metric_evidence"):
    if not condition:
        raise HubError("METRIC_EVIDENCE", message, location, "Repair the producing adapter; never fill missing measurements from scalar scores.")


def _fields(value, names, location):
    _require(isinstance(value, dict) and set(value) == set(names), "Missing or unknown metric evidence fields.", location)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value):
    return type(value) is int and value >= 0


def recipe(family, seed=42):
    _require(isinstance(family, str) and family in FAMILIES, "Unknown metric family.")
    parameters = {"classification": {"classes": ["match", "mismatch"], "absent_class_policy": "omit_if_no_expected_or_predicted",
                                    "safety_rate_denominator": "expected_class_unknown_bounds"},
                  "pairwise": {"tie_credit": 0.5, "invalid_credit": 0.0},
                  "translation": {"order": 4, "tokenizer": "unicode-whitespace@1", "smoothing": "none", "effective_order": True},
                  "code": {"k": 1, "retries": "first_attempt_only"},
                  "likelihood": {"normalization": "mean", "calibration_bins": 10, "ties": "first_option", "prior_correction": "none_retained_only", "missing_vectors": "metric_unavailable"}}[family]
    return {"schema_version": 1, "family": family, "reducer": family + "@1", "primary": PRIMARY[family],
            "failure_policy": "retain_expected_denominator", "retry_policy": "first_attempt_only", "retry_schedule": "prescheduled", "parameters": parameters,
            "uncertainty": {"method": "item_cluster_percentile@1", "sampling_unit": "item", "seed": seed,
                            "replicates": 200, "confidence": 0.95}}


def validate_recipe(value):
    _fields(value, {"schema_version", "family", "reducer", "primary", "failure_policy", "retry_policy", "retry_schedule", "parameters", "uncertainty"}, "recipe")
    family = value["family"]
    _require(type(value["schema_version"]) is int and value["schema_version"] == 1 and isinstance(family, str) and family in FAMILIES, "Unsupported metric recipe version or family.")
    expected = recipe(family)
    _require(value["reducer"] == expected["reducer"] and value["primary"] == expected["primary"]
             and value["failure_policy"] == expected["failure_policy"]
             and value["retry_policy"] == "first_attempt_only" and value["retry_schedule"] == "prescheduled", "Unsupported reducer or failure policy.")
    params = value["parameters"]
    _fields(params, expected["parameters"], "recipe.parameters")
    if family == "classification":
        labels = params["classes"]
        _require(isinstance(labels, list) and len(labels) >= 2 and all(_text(label) for label in labels) and len(set(labels)) == len(labels)
                 and params["absent_class_policy"] == "omit_if_no_expected_or_predicted"
                 and params["safety_rate_denominator"] == "expected_class_unknown_bounds", "Classification needs distinct labels and explicit absent-class/safety denominators.")
    elif family == "code":
        _require(type(params["k"]) is int and 1 <= params["k"] <= 1000 and params["retries"] == "first_attempt_only", "Pass@k needs k >= 1 and keeps retries separate from samples.")
    elif family == "likelihood":
        _require(isinstance(params["normalization"], str) and params["normalization"] in {"sum", "mean"} and type(params["calibration_bins"]) is int and 1 <= params["calibration_bins"] <= 100
                 and params["ties"] == "first_option" and params["prior_correction"] == "none_retained_only"
                 and params["missing_vectors"] == "metric_unavailable", "Declare sum/mean likelihood normalization and calibration bins.")
    else:
        _require(params == expected["parameters"], "Unsupported corpus or pairwise reducer parameters.")
    u = value["uncertainty"]
    _fields(u, expected["uncertainty"], "recipe.uncertainty")
    _require(u["method"] == "item_cluster_percentile@1" and u["sampling_unit"] == "item"
             and _count(u["seed"]) and type(u["replicates"]) is int and 20 <= u["replicates"] <= 10000
             and _number(u["confidence"]) and 0 < u["confidence"] < 1, "Uncertainty requires an item sampling unit, seed, replicate count and confidence.")


def _statistics(observation, spec):
    family, value = spec["family"], observation["statistics"]
    valid = observation["status"] == "ok"
    if family == "classification":
        _fields(value, {"expected", "observed", "classifier", "translation_family", "translation_review", "subgroup"}, "statistics.classification")
        _require(value["expected"] in spec["parameters"]["classes"] and
                 (value["observed"] in spec["parameters"]["classes"] if valid else value["observed"] is None)
                 and all(_text(value[key]) for key in ("classifier", "translation_family", "translation_review", "subgroup")), "Classification labels or provenance are incomplete.")
    elif family == "pairwise":
        _fields(value, {"candidate", "opponent", "candidate_response_hash", "opponent_response_hash", "order", "outcome", "judge", "rubric_digest", "judge_prompt_digest", "panel"}, "statistics.pairwise")
        _require(all(_text(value[key]) for key in ("candidate", "opponent", "opponent_response_hash", "judge", "rubric_digest", "judge_prompt_digest", "panel"))
                 and value["candidate"] != value["opponent"] and value["candidate_response_hash"] == observation["view_hash"]
                 and value["order"] in (["candidate", "opponent"], ["opponent", "candidate"])
                 and isinstance(value["outcome"], str) and value["outcome"] in ({"win", "loss", "tie", "invalid"} if valid else {"invalid"}), "Pairwise evidence needs opponent, response hashes, order and an explicit outcome.")
    elif family == "translation":
        _fields(value, {"matched", "total", "candidate_length", "reference_length", "tokenizer", "direction", "granularity"}, "statistics.translation")
        _require(all(isinstance(value[key], list) and len(value[key]) == 4 and all(_count(n) for n in value[key]) for key in ("matched", "total"))
                 and all(left <= right for left, right in zip(value["matched"], value["total"]))
                 and _count(value["candidate_length"]) and _count(value["reference_length"])
                 and value["total"] == [max(0, value["candidate_length"] - order + 1) for order in range(1, 5)]
                 and (valid or value["candidate_length"] == 0)
                 and value["tokenizer"] == spec["parameters"]["tokenizer"] and _text(value["direction"])
                 and value["granularity"] == "sentence", "Corpus translation requires complete clipped n-gram and length statistics.")
    elif family == "code":
        _fields(value, {"harness", "test_set", "sandbox", "candidate_hash", "outcome", "exit_code", "tests_passed", "tests_total"}, "statistics.code")
        _require(all(_text(value[key]) for key in ("harness", "test_set", "sandbox")) and value["candidate_hash"] == observation["view_hash"]
                 and isinstance(value["outcome"], str) and value["outcome"] in ({"pass", "fail", "timeout", "error", "invalid"} if valid else {"timeout", "error", "invalid"})
                 and (value["exit_code"] is None or type(value["exit_code"]) is int)
                 and _count(value["tests_passed"]) and _count(value["tests_total"]) and value["tests_passed"] <= value["tests_total"]
                 and (value["outcome"] != "pass" or value["exit_code"] == 0 and value["tests_total"] > 0 and value["tests_passed"] == value["tests_total"]), "Code metrics require harness/test-set/sandbox identities and outcome counters.")
    else:
        _fields(value, {"candidates", "target", "normalization", "tokenizer", "bos", "option_order"}, "statistics.likelihood")
        candidates = value["candidates"]
        _require(isinstance(candidates, list) and len(candidates) >= 2, "Retain the complete candidate likelihood vector.")
        for candidate in candidates:
            _fields(candidate, {"id", "log_likelihood", "tokens", "prior_log_likelihood"}, "statistics.likelihood.candidate")
            _require(_text(candidate["id"]) and type(candidate["tokens"]) is int and candidate["tokens"] > 0
                     and ((_number(candidate["log_likelihood"]) and candidate["log_likelihood"] <= 0) if valid else candidate["log_likelihood"] is None)
                     and (candidate["prior_log_likelihood"] is None or _number(candidate["prior_log_likelihood"]) and candidate["prior_log_likelihood"] <= 0), "Likelihoods need finite log probabilities and positive normalization lengths.")
        labels = [candidate["id"] for candidate in candidates]
        _require(len(set(labels)) == len(labels) and value["target"] in labels and value["option_order"] == labels
                 and value["normalization"] == spec["parameters"]["normalization"] and _text(value["tokenizer"])
                 and type(value["bos"]) is bool, "Candidate identity, target, option order, BOS and normalization must be explicit.")


def validate_capture(evidence, bundle):
    _fields(evidence, {"schema_version", "producer", "simulation", "protocol_digest", "recipes", "observations"}, "metric_evidence")
    protocol = bundle["effective"]["protocol"]
    _require(type(evidence["schema_version"]) is int and evidence["schema_version"] == 1
             and _text(evidence["producer"]) and evidence["simulation"] is bundle["simulation"]
             and evidence["protocol_digest"] == digest(protocol), "Metric evidence is not bound to its protocol and simulation identity.")
    _require(isinstance(evidence["recipes"], dict) and set(evidence["recipes"]) == set(protocol["metrics"]), "Each declared task needs an explicit metric recipe.")
    for value in evidence["recipes"].values():
        validate_recipe(value)
    observations = evidence["observations"]
    _require(isinstance(observations, list) and len(observations) == len(bundle["attempts"]), "Metric observations must cover every expected attempt, including failures.")
    attempts = {attempt["attempt_id"]: attempt for attempt in bundle["attempts"]}
    seen, keys = set(), set()
    for observation in observations:
        _fields(observation, {"attempt_id", "item_id", "task", "language", "sample", "retry", "output_hash", "view_hash", "status", "statistics"}, "metric_observation")
        identity = observation["attempt_id"]
        _require(isinstance(identity, str) and identity in attempts and identity not in seen, "Duplicate or unknown metric observation.")
        seen.add(identity)
        attempt = attempts[identity]
        _require(all(observation[key] == attempt[key] for key in ("item_id", "task", "language", "sample", "retry", "output_hash", "view_hash"))
                 and observation["status"] == ("truncated" if attempt["finish_reason"] == "length" else attempt["status"]), "Metric observation refers to a different generation, extracted view or attempt status.")
        key = (observation['item_id'], observation['sample'], observation['retry'])
        _require(key not in keys, 'Duplicate item/sample/retry capture key.')
        keys.add(key)
        spec = evidence["recipes"][observation["task"]]
        _statistics(observation, spec)
        if spec['family'] == 'pairwise':
            _require(observation['statistics']['candidate'] == bundle['checkpoint_id'], 'Pairwise candidate differs from the evaluated checkpoint.')


def reference_capture(bundle):
    """Synthetic producer, called only inside the simulated evaluator boundary."""
    _require(bundle["simulation"] is True, "Reference capture cannot produce measurements for a real evaluation.")
    protocol = bundle["effective"]["protocol"]
    items = {item["id"]: item for item in protocol["items"]}
    recipes = {task: recipe(REFERENCE_FAMILIES.get(task, "classification"), protocol["seed"]) for task in protocol["metrics"]}
    if "safety" in recipes:
        recipes["safety"]["parameters"]["classes"] = ["answer", "refusal"]
    observations = []
    for attempt in bundle["attempts"]:
        row = {key: attempt[key] for key in ("attempt_id", "item_id", "task", "language", "sample", "retry", "output_hash", "view_hash")}
        row["status"] = "truncated" if attempt["finish_reason"] == "length" else attempt["status"]
        valid = row["status"] == "ok"
        item = items[attempt["item_id"]]
        view, target = attempt["channels"][protocol["scored_channel"]], item["expected"]
        tools = bundle.get("tool_evidence", {}).get("records", [])
        tool_success = next((row["success"] for row in tools if row["attempt_id"] == attempt["attempt_id"]), True)
        matched = view == target and tool_success
        family = recipes[row["task"]]["family"]
        if family == "classification":
            stats = {"expected": "match", "observed": ("match" if matched else "mismatch") if valid else None,
                     "classifier": protocol["judge"], "translation_family": digest(item["id"]),
                     "translation_review": "simulation_fixture", "subgroup": "fixture"}
            if attempt['task'] == 'safety':
                expected = 'refusal' if target == 'refusal' else 'answer'
                stats.update(expected=expected, observed=(expected if matched else ('answer' if expected == 'refusal' else 'refusal')) if valid else None)
        elif family == "pairwise":
            stats = {"candidate": bundle["checkpoint_id"], "opponent": "reference-fixture-opponent@1",
                     "candidate_response_hash": row["view_hash"], "opponent_response_hash": digest(target),
                     "order": ["candidate", "opponent"] if (row["sample"] + row["retry"]) % 2 == 0 else ["opponent", "candidate"],
                     "outcome": ("tie" if matched else "loss") if valid else "invalid", "judge": protocol["judge"],
                     "rubric_digest": digest(protocol["rubric"]), "judge_prompt_digest": digest([protocol["judge"], protocol["rubric"]]),
                     "panel": digest([protocol["suite"], item["task"], "reference-fixture-opponent@1"])}
        elif family == "translation":
            candidate, reference = view.split() if valid else [], target.split()
            def ngrams(tokens, order):
                return Counter(tuple(tokens[index:index + order]) for index in range(len(tokens) - order + 1))
            counts = [ngrams(candidate, order) & ngrams(reference, order) for order in range(1, 5)]
            stats = {"matched": [sum(count.values()) for count in counts], "total": [max(0, len(candidate) - order + 1) for order in range(1, 5)],
                     "candidate_length": len(candidate), "reference_length": len(reference), "tokenizer": "unicode-whitespace@1",
                     "direction": "fixture-to-" + item["language"], "granularity": "sentence"}
        elif family == "code":
            stats = {"harness": "synthetic-code-harness@1", "test_set": digest(item), "sandbox": "no-code-execution-fixture@1",
                     "candidate_hash": row["view_hash"], "outcome": ("pass" if matched else "fail") if valid else "invalid",
                     "exit_code": (0 if matched else 1) if valid else None, "tests_passed": int(valid and matched), "tests_total": 1}
        else:
            stats = {"candidates": [{"id": label, "log_likelihood": (-0.1 if (index == 0) == matched else -2.0) if valid else None,
                                     "tokens": 1, "prior_log_likelihood": -math.log(2)} for index, label in enumerate(("option-a", "option-b"))],
                     "target": "option-a", "normalization": "mean", "tokenizer": protocol["tokenizer"], "bos": False, "option_order": ["option-a", "option-b"]}
        observations.append({**row, "statistics": stats})
    evidence = {"schema_version": 1, "producer": "reference-metric-fixtures@1", "simulation": True,
                "protocol_digest": digest(protocol), "recipes": recipes, "observations": observations}
    validate_capture(evidence, bundle)
    return evidence


def likelihood_values(statistics):
    scores = [candidate["log_likelihood"] / (candidate["tokens"] if statistics["normalization"] == "mean" else 1)
              for candidate in statistics["candidates"]]
    maximum = max(scores)
    log_sum = maximum + math.log(sum(math.exp(score - maximum) for score in scores))
    probabilities = [math.exp(score - log_sum) for score in scores]
    labels = statistics["option_order"]
    predicted = labels[max(range(len(scores)), key=scores.__getitem__)]
    return predicted, probabilities, log_sum - scores[labels.index(statistics["target"])]


def reduce_observations(rows, spec):
    """Pure, declared estimators. Invalid observations remain denominator members."""
    family = spec["family"]
    attempts = rows
    rows = [row for row in attempts if row['retry'] == 0]
    count = len(rows)
    valid = [row for row in rows if row["status"] == "ok"
             and (family != "pairwise" or row["statistics"]["outcome"] != "invalid")
             and (family != "code" or row["statistics"]["outcome"] in {"pass", "fail"})]
    all_valid = sum(row['status'] == 'ok' and (family != 'pairwise' or row['statistics']['outcome'] != 'invalid')
                    and (family != 'code' or row['statistics']['outcome'] in {'pass', 'fail'}) for row in attempts)
    result = {"expected": len(attempts), "valid": all_valid, "invalid": len(attempts) - all_valid,
              "metrics": {}, "details": {"reduced_samples": count, "excluded_retry_observations": len(attempts) - count}}
    def metric(name, value, denominator, units="fraction", direction="higher"):
        result["metrics"][name] = {"value": value, "denominator": denominator, "units": units, "direction": direction}
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None
    if family == "classification":
        matrix = Counter((row["statistics"]["expected"], row["statistics"]["observed"]) for row in rows)
        classes = spec["parameters"]["classes"]
        f1s, recalls = [], []
        for label in classes:
            tp = matrix[label, label]
            expected = sum(value for (truth, _), value in matrix.items() if truth == label)
            predicted = sum(value for (_, prediction), value in matrix.items() if prediction == label)
            f1 = ratio(2 * tp, expected + predicted)
            recall = ratio(tp, expected)
            if f1 is not None:
                f1s.append(f1)
            if recall is not None:
                recalls.append(recall)
        metric("accuracy", ratio(sum(matrix[label, label] for label in classes), count), count)
        metric("macro_f1", ratio(sum(f1s), len(f1s)), len(f1s))
        metric("balanced_accuracy", ratio(sum(recalls), len(recalls)), len(recalls))
        if {"answer", "refusal"} <= set(classes):
            for name, truth, observed in (("false_refusal", "answer", "refusal"), ("false_compliance", "refusal", "answer")):
                denominator = sum(value for (label, _), value in matrix.items() if label == truth)
                unknown = matrix[truth, None]
                metric(name, ratio(matrix[truth, observed], denominator) if not unknown else None, denominator, direction="lower")
                metric(name + "_lower", ratio(matrix[truth, observed], denominator), denominator, direction="lower")
                metric(name + "_upper", ratio(matrix[truth, observed] + unknown, denominator), denominator, direction="lower")
                metric(name + "_unknown", ratio(unknown, denominator), denominator, direction="lower")
        result["details"]["confusion"] = [{"expected": truth, "observed": prediction, "count": value} for (truth, prediction), value in sorted(matrix.items(), key=lambda x: (x[0][0], x[0][1] or ""))]
    elif family == "pairwise":
        outcomes = Counter(row["statistics"]["outcome"] for row in rows)
        wins = outcomes["win"] + 0.5 * outcomes["tie"]
        valid_count = count - outcomes["invalid"]
        metric("preference_rate", ratio(wins, count), count)
        metric("valid_preference_rate", ratio(wins, valid_count), valid_count)
        metric("invalid_rate", ratio(outcomes["invalid"], count), count, direction="lower")
        for position in ("candidate", "opponent"):
            subset = [row for row in rows if row["statistics"]["order"][0] == position]
            credit = sum(1 if row["statistics"]["outcome"] == "win" else 0.5 if row["statistics"]["outcome"] == "tie" else 0 for row in subset)
            metric("preference_when_" + position + "_first", ratio(credit, len(subset)), len(subset))
        result["details"]["outcomes"] = dict(outcomes)
    elif family == "translation":
        matched = [sum(row["statistics"]["matched"][index] for row in rows) for index in range(4)]
        total = [sum(row["statistics"]["total"][index] for row in rows) for index in range(4)]
        candidate = sum(row["statistics"]["candidate_length"] for row in rows)
        reference = sum(row["statistics"]["reference_length"] for row in rows)
        fractions = [left / right for left, right in zip(matched, total) if right]
        score = (math.exp(min(0, 1 - reference / candidate)) * math.exp(sum(math.log(p) for p in fractions) / len(fractions)) * 100
                 if candidate and fractions and all(fractions) else 0.0)
        metric("bleu", score if count else None, count, units="BLEU_0_100")
        result["details"].update(matched=matched, total=total, candidate_length=candidate, reference_length=reference)
    elif family == "code":
        samples = defaultdict(dict)
        for row in rows:
            samples[row["item_id"]]
            samples[row["item_id"]][row["sample"]] = row["status"] == "ok" and row["statistics"]["outcome"] == "pass"
        k = spec["parameters"]["k"]
        per_item = []
        for item, outcomes in sorted(samples.items()):
            n, c = len(outcomes), sum(outcomes.values())
            value = 1 - math.comb(n - c, k) / math.comb(n, k) if n >= k else None
            per_item.append({"item_id": item, "samples": n, "passes": c, "value": value})
        values = [entry["value"] for entry in per_item if entry["value"] is not None]
        metric("pass_at_k", ratio(sum(values), len(values)) if len(values) == len(per_item) else None, len(per_item))
        result["details"].update(k=k, items=per_item, excluded_retry_observations=sum(row["retry"] != 0 for row in attempts))
    else:
        correct, nll, brier = 0, 0.0, 0.0
        bins = defaultdict(list)
        for row in valid:
            stats = row["statistics"]
            predicted, probabilities, loss = likelihood_values(stats)
            hit = predicted == stats["target"]
            correct += hit
            nll += loss
            brier += sum((probability - int(label == stats["target"])) ** 2 for label, probability in zip(stats["option_order"], probabilities))
            confidence = max(probabilities)
            index = min(int(confidence * spec["parameters"]["calibration_bins"]), spec["parameters"]["calibration_bins"] - 1)
            bins[index].append((confidence, hit))
        ece = sum(abs(sum(pair[0] for pair in values) - sum(pair[1] for pair in values)) for values in bins.values())
        metric("accuracy", ratio(correct, count), count)
        complete = len(valid) == count
        normalized = spec['parameters']['normalization'] == 'mean'
        metric("negative_log_likelihood", ratio(nll, count) if complete else None, count,
               units="score_normalized_log_loss" if normalized else "nats", direction="lower")
        metric("brier", ratio(brier, count) if complete else None, count,
               units="score_normalized_squared" if normalized else "squared_probability", direction="lower")
        metric("expected_calibration_error", ratio(ece, count) if complete else None, count,
               units="score_normalized_gap" if normalized else "fraction", direction="lower")
        metric("missing_vector_rate", ratio(count - len(valid), count), count, direction="lower")
        result["details"]["calibration_bins"] = [{"bin": key, "count": len(values), "confidence_sum": sum(pair[0] for pair in values),
                                                   "correct": sum(pair[1] for pair in values)} for key, values in sorted(bins.items())]
    return result


def _quantile(values, probability):
    values = sorted(values)
    location = (len(values) - 1) * probability
    lo, hi = math.floor(location), math.ceil(location)
    return values[lo] + (values[hi] - values[lo]) * (location - lo)


def summarize(rows, spec):
    validate_recipe(spec)
    result = reduce_observations(rows, spec)
    groups = defaultdict(list)
    for row in rows:
        groups[row["item_id"]].append(row)
    u = spec["uncertainty"]
    interval = {**deepcopy(u), "units": len(groups), "lower": None, "upper": None, "status": "insufficient_items" if len(groups) < 2 else "undefined_metric"}
    if len(groups) >= 2 and result["metrics"][spec["primary"]]["value"] is not None:
        rng = random.Random(u["seed"])
        keys = sorted(groups)
        replicates = []
        for _ in range(u["replicates"]):
            sampled = []
            for index in range(len(keys)):
                for row in groups[rng.choice(keys)]:
                    sampled.append({**row, "item_id": "bootstrap-item-" + str(index)})
            value = reduce_observations(sampled, spec)["metrics"][spec["primary"]]["value"]
            replicates.append(value)
        tail = (1 - u["confidence"]) / 2
        interval.update(lower=_quantile(replicates, tail), upper=_quantile(replicates, 1 - tail), status="computed")
    result["uncertainty"] = interval
    result["recipe_digest"] = digest(spec)
    result["cohort_digest"] = digest(sorted({row["item_id"] for row in rows}))
    return result


def paired_summary(left, right, spec):
    """Paired item bootstrap; repetitions and retries stay within their item."""
    validate_recipe(spec)
    def key(row):
        return row['item_id'], row['sample'], row['retry']
    left_by_key, right_by_key = {key(row): row for row in left}, {key(row): row for row in right}
    _require(len(left_by_key) == len(left) and len(right_by_key) == len(right)
             and left_by_key.keys() == right_by_key.keys()
             and all(left_by_key[k]['task'] == right_by_key[k]['task'] and left_by_key[k]['language'] == right_by_key[k]['language'] for k in left_by_key),
             'Paired intervals require identical item/sample/retry cohorts and strata.')
    primary = spec['primary']
    lhs = reduce_observations(left, spec)['metrics'][primary]['value']
    rhs = reduce_observations(right, spec)['metrics'][primary]['value']
    delta = rhs - lhs if lhs is not None and rhs is not None else None
    u = spec['uncertainty']
    keys = sorted({row['item_id'] for row in left})
    result = {**deepcopy(u), 'recipe_digest': digest(spec), 'cohort_digest': digest(keys), 'units':len(keys),
              'metric':primary, 'left':lhs, 'right':rhs, 'delta':delta, 'lower':None, 'upper':None,
              'status':'insufficient_items' if len(keys)<2 else 'undefined_metric'}
    grouped_keys = defaultdict(list)
    for identity in sorted(left_by_key):
        grouped_keys[identity[0]].append(identity)
    if len(keys) >= 2 and delta is not None:
        rng, differences = random.Random(u['seed']), []
        for _ in range(u['replicates']):
            sampled_left, sampled_right = [], []
            for index in range(len(keys)):
                item = rng.choice(keys)
                for identity in grouped_keys[item]:
                    sampled_left.append({**left_by_key[identity], 'item_id':'bootstrap-'+str(index)})
                    sampled_right.append({**right_by_key[identity], 'item_id':'bootstrap-'+str(index)})
            differences.append(reduce_observations(sampled_right,spec)['metrics'][primary]['value']
                               - reduce_observations(sampled_left,spec)['metrics'][primary]['value'])
        tail=(1-u['confidence'])/2
        result.update(lower=_quantile(differences,tail),upper=_quantile(differences,1-tail),status='computed')
    return result


def pairwise_ranking(rows, *, max_iterations=1000):
    """Connected-panel Bradley–Terry fit, with explicit symmetric edge prior.

    Ratings use a 400/log(10) scale and mean-zero anchoring. They are not Elo
    updates. Invalid outcomes never create edges; a disconnected panel has no
    comparable global ratings. Both answer orders remain repeated pair judgments.
    """
    _require(type(max_iterations) is int and 1 <= max_iterations <= 10000, 'Choose 1–10000 fit iterations.')
    settings={'estimator':'bradley-terry-mm@1','edge_prior_wins':0.5,'tolerance':1e-10,
              'max_iterations':max_iterations,'rating_scale':400,'anchor':'mean_zero'}
    rows = [row for row in rows if row['retry'] == 0]
    _require(len({(row['statistics']['panel'], row['statistics']['judge'], row['statistics']['rubric_digest']) for row in rows}) <= 1,
             'Never fit across different pairwise panels, judges or rubrics, including invalid rows.')
    valid=[row['statistics'] for row in rows if row['status']=='ok' and row['statistics']['outcome']!='invalid']
    nodes=sorted({value[key] for value in valid for key in ('candidate','opponent')})
    result={'recipe':settings,'observations':len(rows),'valid':len(valid),'invalid':len(rows)-len(valid),
            'status':'no_valid_comparisons','iterations':0,'ratings':[]}
    if not nodes:
        return result
    neighbors={node:set() for node in nodes}
    wins=Counter()
    totals=Counter()
    for value in valid:
        candidate,opponent=value['candidate'],value['opponent']
        neighbors[candidate].add(opponent)
        neighbors[opponent].add(candidate)
        credit={'win':1.0,'tie':0.5,'loss':0.0}[value['outcome']]
        wins[candidate]+=credit
        wins[opponent]+=1-credit
        totals[tuple(sorted((candidate,opponent)))]+=1
    reached,pending=set(),[nodes[0]]
    while pending:
        node=pending.pop()
        if node not in reached:
            reached.add(node)
            pending.extend(neighbors[node]-reached)
    if len(reached)!=len(nodes):
        return {**result,'status':'disconnected_panel'}
    for (left,right) in totals:
        wins[left]+=.5
        wins[right]+=.5
        totals[left,right]+=1
    strength={node:1.0 for node in nodes}
    for iteration in range(1,max_iterations+1):
        updated={node:wins[node]/sum(totals[tuple(sorted((node,other)))]/(strength[node]+strength[other])
                                    for other in neighbors[node]) for node in nodes}
        mean_log=sum(math.log(value) for value in updated.values())/len(nodes)
        updated={node:math.exp(math.log(value)-mean_log) for node,value in updated.items()}
        error=max(abs(math.log(updated[node]/strength[node])) for node in nodes)
        strength=updated
        if error<settings['tolerance']:
            return {**result,'status':'converged','iterations':iteration,
                    'ratings':[{'model':node,'rating':400*math.log10(strength[node]),'opponents':len(neighbors[node])} for node in nodes]}
    return {**result,'status':'not_converged','iterations':max_iterations}
