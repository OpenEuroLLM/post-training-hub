"""Independent checks of execution-port assumptions used by postrun assembly."""

import json
import sys

import pytest

from prelude_hub.execution import Site, SlurmAllocationBackend


@pytest.mark.parametrize("parent_timezone", ["Europe/Helsinki", "America/Chicago"])
def test_allocation_control_uses_utc_despite_parent_timezone(tmp_path, monkeypatch, parent_timezone):
    """EndTime is interpreted as UTC because the existing port requests UTC."""
    monkeypatch.setenv("TZ", parent_timezone)
    site = Site.from_dict({
        "schema_version": 1,
        "name": "cpu-control-test",
        "scheduler": "slurm",
        "work_root": str(tmp_path),
        "storage_root": str(tmp_path),
        "partition": "fixture",
        "account": "fixture",
    })
    backend = SlurmAllocationBackend(site, "42")
    observed = backend._control([
        sys.executable,
        "-c",
        "import json, os, time; print(json.dumps({'TZ': os.environ['TZ'], 'offset': time.strftime('%z')}))",
    ])
    assert observed.returncode == 0
    assert json.loads(observed.stdout) == {"TZ": "UTC", "offset": "+0000"}
