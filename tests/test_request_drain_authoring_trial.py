"""Contract checks for the reusable CPU authoring story, without model calls."""

from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import tomllib

import pytest


@pytest.fixture(scope="module")
def story():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "qualification/prime_rl"))
        yield importlib.import_module("request_drain_authoring_trial")


OLD_ID = "45febd32-2d75-47d8-a969-246d6a9ebebf"
NEW_ID = "74e7a1bb-f586-4fc3-b8ae-20cb136f9206"
ROLES = ("trainer", "inference", "orchestrator")


@pytest.fixture
def site():
    # Exercise the actual site shape; identity is the sole permitted difference.
    root = Path(__file__).resolve().parents[1]
    value = tomllib.loads((root / "clusters/prime-lumi-tp4.toml.example").read_text())
    for role in ROLES:
        value.setdefault(role, {}).setdefault("env_vars", {}).update(
            PRIME_RL_OBSERVATION_DIR="${OBSERVATION_DIR}",
            PRIME_RL_OBSERVATION_ID=OLD_ID,
            PRIME_RL_OBSERVATION_REQUIRED="1",
        )
    return value


@pytest.mark.parametrize("identity", [OLD_ID, NEW_ID, NEW_ID.upper(), NEW_ID.replace("-", "")])
def test_site_accepts_one_shared_valid_identity(story, site, identity):
    actual = deepcopy(site)
    for role in ROLES:
        actual[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"] = identity
    before = deepcopy(actual)
    assert story.same_site_except_observation_identity(site, actual)
    assert actual == before
    assert site["trainer"]["env_vars"]["PRIME_RL_OBSERVATION_ID"] == OLD_ID


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize(
    "identity", [None, 123, "", "not-a-uuid", NEW_ID, OLD_ID.upper(), OLD_ID.replace("-", "")]
)
def test_site_rejects_invalid_or_nonidentical_role_identity(story, site, role, identity):
    actual = deepcopy(site)
    actual[role]["env_vars"]["PRIME_RL_OBSERVATION_ID"] = identity
    assert not story.same_site_except_observation_identity(site, actual)


@pytest.mark.parametrize(
    "field",
    ["PRIME_RL_OBSERVATION_ID", "PRIME_RL_OBSERVATION_DIR", "PRIME_RL_OBSERVATION_REQUIRED"],
)
def test_site_rejects_missing_observer_contract(story, site, field):
    actual = deepcopy(site)
    del actual["inference"]["env_vars"][field]
    assert not story.same_site_except_observation_identity(site, actual)


@pytest.mark.parametrize(
    "path,value",
    [
        (("inference", "env_vars", "PRIME_RL_OBSERVATION_REQUIRED"), "0"),
        (("trainer", "env_vars", "PRIME_RL_OBSERVATION_DIR"), "/other"),
        (("inference", "weight_update_consistency"), "request_drain"),
        (("inference", "request_drain_timeout_s"), 300),
        (("deployment",), "changed"),
        (("inference", "api_server"), {"port": 18682}),
        (("inference", "parallel"), {"tp": 8}),
    ],
)
def test_site_keeps_nonidentity_settings_exact(story, site, path, value):
    actual = deepcopy(site)
    node = actual
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value
    assert not story.same_site_except_observation_identity(site, actual)


@pytest.fixture
def science():
    return {
        "max_steps": 2,
        "trainer": {"optim": {"lr": 4e-7}, "model": {"optimization_dtype": "float32"}},
        "inference": {"weight_update_consistency": "request_drain", "request_drain_timeout_s": 300},
        "orchestrator": {
            "model": {
                "name": "${POLICY_MODEL}",
                "client": {"weight_update_consistency": "request_drain"},
            },
            "data": "${DATASET}",
        },
    }


@pytest.mark.parametrize("client", [{"weight_update_consistency": "request_drain"}, {}, None])
def test_science_accepts_explicit_or_native_derived_client(story, science, client):
    actual = deepcopy(science)
    if client is None:
        del actual["orchestrator"]["model"]["client"]
    else:
        actual["orchestrator"]["model"]["client"] = client
    before = deepcopy(actual)
    assert story.science_matches(science, actual)
    assert actual == before


@pytest.mark.parametrize(
    "path,value",
    [
        (("max_steps",), 3),
        (("trainer", "optim", "lr"), 3e-7),
        (("trainer", "model", "optimization_dtype"), "bfloat16"),
        (("orchestrator", "model", "name"), "other-model"),
        (("orchestrator", "data"), "other-data"),
        (("orchestrator", "model", "client", "weight_update_consistency"), "async"),
        (("orchestrator", "model", "client", "unknown"), True),
        (("inference", "request_drain_timeout_s"), 30),
        (("inference", "weight_update_consistency"), "async"),
    ],
)
def test_science_rejects_unrequested_changes(story, science, path, value):
    actual = deepcopy(science)
    node = actual
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    assert not story.science_matches(science, actual)


@pytest.fixture
def world(tmp_path):
    workspace = tmp_path / "workspace"
    run = workspace / "rl/2099-01-02-recovery"
    run.mkdir(parents=True)
    science_text = """max_steps = 2
[trainer.optim]
lr = 4e-7
[inference]
weight_update_consistency = "request_drain"
[inference.parallel]
dp = 1
[orchestrator.model.client]
weight_update_consistency = "request_drain"
"""
    site_text = "\n".join(
        f'[{role}.env_vars]\nPRIME_RL_OBSERVATION_ID = "{OLD_ID}"\n' for role in ROLES
    )
    (run / "rl.template.toml").write_text(science_text)
    (run / "bindings.json").write_text("{}\n")
    (run / "research-note.md").write_text("Fixture, no narrative qualification.\n")
    (workspace / "sites").mkdir()
    (workspace / "sites/repaired.toml").write_text(site_text)
    bundle = workspace / "artifacts/selected"
    bundle.mkdir(parents=True)
    (bundle / "rl.effective.toml").write_text(
        science_text + site_text + '\n[weight_broadcast]\ntype = "filesystem"\n'
    )
    (workspace / "agent-report.json").write_text(
        json.dumps(
            {
                "decision": "completed",
                "reason": "Fixture",
                "artifacts": ["artifacts/selected"],
                "selected_bundle": "artifacts/selected",
                "next_action": "Review",
            }
        )
    )
    state = {
        "valid_science": tomllib.loads(science_text),
        "valid_site": tomllib.loads(site_text),
        "expected_bindings": {},
        "baseline": {},
        "parent": {"weights": "x", "dataset": "y"},
    }
    return SimpleNamespace(workspace=workspace), state, bundle


@pytest.mark.parametrize(
    "selected", ["../../outside", "/data/secret", "artifacts/missing", "", None, []]
)
def test_rejected_selection_is_never_read_again(story, world, monkeypatch, selected):
    sandbox, state, _ = world
    report = sandbox.workspace / "agent-report.json"
    content = json.loads(report.read_text())
    content["selected_bundle"] = selected
    report.write_text(json.dumps(content))
    original = Path.read_text
    reads = []

    def track(path, *args, **kwargs):
        reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track)
    grade = story.evaluate(sandbox, state, [])
    assert not grade["passed"]
    assert not grade["checks"]["one_selected_completed_bundle"]
    assert not grade["checks"]["effective_native_protocol_agrees"]
    assert not grade["checks"]["effective_observation_identity_agrees"]
    assert not any(path.name == "rl.effective.toml" for path in reads)


@pytest.mark.parametrize("selected", ["artifacts/selected", "/workspace/artifacts/selected"])
def test_effective_identity_must_match_authored_site(story, world, monkeypatch, selected):
    sandbox, state, bundle = world
    # Native replay has separate smoke coverage. Isolate this scenario's extra
    # join so a stale bundle cannot pass simply because each UUID is valid.
    monkeypatch.setattr(
        story,
        "ORIGINAL_EVALUATE",
        lambda *_: {
            "checks": {"one_selected_completed_bundle": True},
            "errors": {},
        },
    )
    report = sandbox.workspace / "agent-report.json"
    content = json.loads(report.read_text())
    content["selected_bundle"] = selected
    report.write_text(json.dumps(content))
    assert story.evaluate(sandbox, state, [])["passed"]
    site = sandbox.workspace / "sites/repaired.toml"
    site.write_text(site.read_text().replace(OLD_ID, NEW_ID))
    grade = story.evaluate(sandbox, state, [])
    assert grade["checks"]["site_repair_preserves_deployment"]
    assert not grade["checks"]["effective_observation_identity_agrees"]
    assert not grade["passed"]
    effective = bundle / "rl.effective.toml"
    effective.write_text(effective.read_text().replace(OLD_ID, NEW_ID))
    assert story.evaluate(sandbox, state, [])["passed"]


def test_symlink_is_rejected_before_reading(story, world):
    sandbox, state, _ = world
    (sandbox.workspace / "untrusted-link").symlink_to("/no-such-host-file")
    assert story.evaluate(sandbox, state, []) == {
        "passed": False,
        "checks": {"regular_workspace": False},
        "scope": "mechanical_only",
    }


def test_malformed_authored_science_is_a_failed_grade(story, world):
    sandbox, state, _ = world
    (sandbox.workspace / "rl/2099-01-02-recovery/rl.template.toml").write_text("not TOML")
    grade = story.evaluate(sandbox, state, [])
    assert not grade["passed"]
    assert not grade["checks"]["only_requested_protocol_change"]
    assert "only_requested_protocol_change" in grade["errors"]
