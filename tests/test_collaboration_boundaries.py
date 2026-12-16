"""Independent adversarial checks of author/reviewer admission propagation."""

from copy import deepcopy

import pytest

from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.review import prepare_review, verify_review
from prelude_hub.service import Hub, initialize


@pytest.fixture
def campaign(tmp_path):
    created = initialize(tmp_path / "author")
    hub = Hub(created["workspace"])
    frozen = hub.freeze(load_config(created["experiment"]))
    return hub, frozen


@pytest.mark.parametrize(
    "purpose,claimed_final",
    [
        ("final_training", True),
        ("final_training", False),
        ("ablation", True),
    ],
)
def test_imported_lock_cannot_promote_unreviewed_data_by_changing_frozen_flags(
    campaign, purpose, claimed_final
):
    hub, frozen = campaign
    lock = hub.store.get(frozen["locks"]["baseline"])["payload"]
    lock["purpose"] = purpose
    lock["data_admission"]["final_candidate"] = claimed_final
    imported = hub.store.put("lock", lock)
    with pytest.raises(HubError, match="ADMISSION_BINDING|ADMISSION_LOCK|FINAL_DATA_INELIGIBLE"):
        hub.run(imported)
    assert hub.store.list("run_request") == []


def test_legacy_packet_with_consistent_but_false_final_admission_claims_is_rejected(
    campaign, tmp_path, monkeypatch
):
    hub, frozen = campaign
    packet = tmp_path / "legacy-private-packet"
    # Model a prior producer that copied a lock's admission claims. Every worker,
    # checkpoint and evaluation still executes through the real CPU boundaries.
    # Independent comparison and packet readers must close that historical gap.
    with monkeypatch.context() as legacy:
        legacy.setattr(
            hub,
            "_lock_admission",
            lambda lock: deepcopy(lock["data_admission"]),
            raising=False,
        )
        # The prior producer also lacked the new full-plan input revalidation.
        legacy.setattr(hub, "_validate_lock_configuration", lambda lock: None)
        runs = []
        for arm in ("baseline", "treatment"):
            lock = hub.store.get(frozen["locks"][arm])["payload"]
            lock["purpose"] = "final_training"
            lock["data_admission"]["final_candidate"] = True
            runs.append(hub.run(hub.store.put("lock", lock)))
        compared = hub.compare(*(run["evaluation"] for run in runs))
        prepared = prepare_review(hub, compared["comparison"], packet)
        assert prepared["report"]["final_data_candidate"] == [True, True]
        assert hub.store.list("dataset_review") == []
    with pytest.raises(HubError, match="ADMISSION_BINDING|ADMISSION_LOCK|FINAL_DATA_INELIGIBLE"):
        hub.comparison_payload(*(run["evaluation"] for run in runs))
    with pytest.raises(HubError, match="ADMISSION_BINDING|ADMISSION_LOCK|FINAL_DATA_INELIGIBLE"):
        verify_review(packet)
