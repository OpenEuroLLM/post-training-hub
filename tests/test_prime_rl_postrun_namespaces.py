"""Selected Prime split namespaces through real CPU workers and retained proofs."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import subprocess
import venv
from unittest.mock import patch

import pytest

from prelude_hub import prime_rl_postrun_entrypoint as entry
from prelude_hub import prime_rl_postrun_runtime as runtime
from prelude_hub.errors import HubError
from prelude_hub.pinned_files import file_entry
from test_prime_rl_postrun_entrypoint import repin, run
from test_prime_rl_postrun_runtime import assembled as assembled, bound_runtime as bound_runtime


PRIMARY = '''[tool.uv.sources]
prime-rl-configs = {path = "packages/prime-rl-configs", editable = true}
[tool.hatch.build.targets.wheel]
packages = ["src/prime_rl"]
'''
COMPANION = '''[project]
name = "prime-rl-configs"
[tool.hatch.build.targets.wheel]
packages = ["src/prime_rl"]
'''


@pytest.fixture
def split_runtime(bound_runtime):
    native = bound_runtime["native"]
    source = native / "src"
    source.mkdir()
    (native / "prime_rl").rename(source / "prime_rl")
    for name in ("prime_rl", "prime_rl/utils"):
        (source / name / "__init__.py").unlink()
    companion = native / "packages/prime-rl-configs"
    (companion / "src/prime_rl/utils").mkdir(parents=True)
    (companion / "src/prime_rl/configs").mkdir()
    (native / "pyproject.toml").write_text(PRIMARY)
    (companion / "pyproject.toml").write_text(COMPANION)
    (companion / "src/prime_rl/utils/config.py").write_text("VALUE = 'selected config wheel'\n")
    (companion / "src/prime_rl/configs/__init__.py").write_text("SETTING = 17\n")
    (source / "prime_rl/utils/sampler_readback.py").write_text(
        "from prime_rl.utils.config import VALUE\nfrom prime_rl.configs import SETTING\nFLAG = (VALUE, SETTING)\n"
    )
    wrapper = native / "scripts/parity_diagnostics/sampler_readback.py"
    wrapper.write_text("from prime_rl.utils.sampler_readback import FLAG\nassert FLAG == ('selected config wheel', 17)\n" + wrapper.read_text())
    bound_runtime["profile"]["site"]["environment"]["PYTHONPATH"] = ":".join(map(str, (source, companion / "src", native)))
    # Keep synthetic namespace workers independent of runner and global installs.
    worker_environment = native.parent / "namespace-worker-python"
    venv.EnvBuilder(with_pip=False, system_site_packages=False, symlinks=True).create(worker_environment)
    python = str(worker_environment / "bin/python")
    for spec in bound_runtime["profile"]["stages"].values():
        spec["argv_prefix"] = [python if value == sys.executable else value for value in spec["argv_prefix"]]
    repin(bound_runtime)
    bound_runtime.update(namespace_source=source, namespace_companion=companion, namespace_worker=worker_environment)
    return bound_runtime


def manifest(case):
    native = case["native"]
    return {"pins": {}, "source_roots": deepcopy(case["profile"]["source_roots"]),
            "native_source_root": str(native), "owner_roots": {"readback": str(case["namespace_source"])}}


def origin(case, retained, monkeypatch, paths=None):
    paths = paths or [str(case["namespace_source"]), str(case["namespace_companion"] / "src")]
    monkeypatch.setattr(sys, "path", paths)
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "prime_rl" or name.startswith("prime_rl."):
                del sys.modules[name]
        return runtime._module_origin("prime_rl.utils.sampler_readback", retained)


def test_public_postrun_preserves_both_selected_namespace_contributions(split_runtime):
    result = run(split_runtime)
    assert result["status"] == "complete" and result["simulation"] is True
    directory = split_runtime["output"] / "execution/readback"
    proof = json.loads((directory / "runtime/runtime.json").read_text())
    for name in ("prime_rl", "prime_rl.utils"):
        expected = {str(root / name.replace(".", "/")) for root in
                    (split_runtime["namespace_source"], split_runtime["namespace_companion"] / "src")}
        assert set(proof["import_chain"][name]["namespace"]) == expected
    assert proof["owner_origins"]["prime_rl.utils.sampler_readback"]["path"] == str(split_runtime["namespace_source"] / "prime_rl/utils/sampler_readback.py")
    assert result["runtime_proofs"]["readback"][str(directory / "runtime/runtime.json")] == file_entry(directory / "runtime/runtime.json")


def test_synthetic_worker_isolated_but_foreign_pth_contribution_still_rejected(split_runtime, tmp_path):
    worker = split_runtime["namespace_worker"]
    observed = json.loads(subprocess.check_output(
        [str(worker / "bin/python"), "-c", "import json,site,sys; print(json.dumps({'paths':sys.path,'user_site':site.ENABLE_USER_SITE}))"], text=True))
    assert observed["user_site"] is False
    assert all(Path(value).is_relative_to(worker) for value in observed["paths"] if "site-packages" in value)
    foreign = tmp_path / "foreign-editable"
    (foreign / "prime_rl/utils").mkdir(parents=True)
    (foreign / "prime_rl/utils/foreign.py").write_text("raise AssertionError('must not import')\n")
    sites = list(worker.glob("lib/python*/site-packages"))
    assert len(sites) == 1
    (sites[0] / "foreign-prime.pth").write_text(str(foreign) + "\n")
    with pytest.raises(HubError, match="Runtime process for readback exited 2"):
        run(split_runtime)
    receipt = json.loads((split_runtime["output"] / "execution/readback/receipt.json").read_text())
    assert "Namespace package path lies outside the completely pinned source roots" in receipt["stderr"]
    assert not (split_runtime["output"] / "execution/evaluation/receipt.json").exists()


def test_native_readback_failure_blocks_evaluation_and_fresh_retry_preserves_failure(split_runtime):
    wrapper = split_runtime["native"] / "scripts/parity_diagnostics/sampler_readback.py"
    original = wrapper.read_text()
    wrapper.write_text("raise RuntimeError('original split namespace readback failure')\n" + original)
    repin(split_runtime)
    with pytest.raises(HubError, match="Runtime process for readback exited 1"):
        run(split_runtime)
    output = split_runtime["output"]
    before = entry._inventory(output)
    assert not (output / "result.json").exists()
    assert not (output / "execution/evaluation/receipt.json").exists()
    assert (output / "execution/readback/runtime/runtime.json").is_file()
    logs = (output / "execution/readback/receipt.json").read_text()
    assert "original split namespace readback failure" in logs
    wrapper.write_text(original)
    repin(split_runtime)
    result = run(split_runtime, output=output.with_name("retry"))
    assert result["status"] == "complete" and result["simulation"] is True
    assert entry._inventory(output) == before


def test_single_root_namespace_does_not_require_companion_declarations(split_runtime, monkeypatch):
    retained = manifest(split_runtime)
    (split_runtime["native"] / "pyproject.toml").unlink()
    selected, chain = origin(split_runtime, retained, monkeypatch, [str(split_runtime["namespace_source"])])
    assert selected == str(split_runtime["namespace_source"] / "prime_rl/utils/sampler_readback.py")
    assert chain["prime_rl"]["namespace"] == [str(split_runtime["namespace_source"] / "prime_rl")]


@pytest.mark.parametrize("fault", ["missing", "unretained", "mutated", "source_path", "not_editable", "nonboolean_editable", "primary_package", "companion_name", "companion_package", "missing_key", "wrong_type", "redirect_metadata", "redirect_root"])
def test_split_namespace_requires_pinned_selected_package_declarations(split_runtime, monkeypatch, fault):
    native, companion = split_runtime["native"], split_runtime["namespace_companion"]
    retained = manifest(split_runtime)
    path = companion / "pyproject.toml"
    expected = "declare.*split namespace"
    if fault == "missing":
        path.unlink()
        expected = "retained package declarations"
    elif fault == "unretained":
        retained["source_roots"][str(native)].pop(path.relative_to(native).as_posix())
        expected = "exact retained pin"
    elif fault == "mutated":
        path.write_text(COMPANION + "\n# changed after freeze\n")
        expected = "exact retained pin"
    elif fault == "redirect_metadata":
        alias = companion / "other.toml"
        path.rename(alias)
        path.symlink_to(alias.name)
        repin(split_runtime)
        retained = manifest(split_runtime)
        expected = "declaration redirects"
    elif fault == "redirect_root":
        (companion / "src").rename(companion / "redirected")
        (companion / "src").symlink_to("redirected")
        expected = "root redirects"
    else:
        if fault in {"source_path", "not_editable", "nonboolean_editable", "primary_package"}:
            path = native / "pyproject.toml"
            replacements = {"source_path": ('packages/prime-rl-configs', 'packages/unrelated'),
                            "not_editable": ('true', 'false'), "nonboolean_editable": ('true', '1'), "primary_package": ('src/prime_rl', 'other/prime_rl')}
            old, new = replacements[fault]
            path.write_text(PRIMARY.replace(old, new))
        else:
            value = {"companion_name": COMPANION.replace('name = "prime-rl-configs"', 'name = "foreign-owner"'),
                     "companion_package": COMPANION.replace('src/prime_rl', 'src/other'),
                     "missing_key": '[project]\nname = "prime-rl-configs"\n',
                     "wrong_type": 'project = 42\n'}[fault]
            path.write_text(value)
        repin(split_runtime)
        retained = manifest(split_runtime)
    with pytest.raises(ValueError, match=expected):
        runtime._prime_namespace_companion(native, split_runtime["namespace_source"], retained)


@pytest.mark.parametrize("pinned", [False, True])
def test_extra_foreign_namespace_is_rejected_even_when_completely_pinned(split_runtime, tmp_path, monkeypatch, pinned):
    foreign = tmp_path / "foreign"
    (foreign / "prime_rl/utils").mkdir(parents=True)
    (foreign / "prime_rl/utils/foreign.py").write_text("raise AssertionError('must not import')\n")
    retained = manifest(split_runtime)
    if pinned:
        retained["source_roots"][str(foreign)] = entry._inventory(foreign)
    with pytest.raises(ValueError, match="Native namespace differs" if pinned else "outside the completely pinned"):
        origin(split_runtime, retained, monkeypatch, [str(split_runtime["namespace_source"]), str(foreign), str(split_runtime["namespace_companion"] / "src")])


def test_companion_cannot_shadow_selected_native_leaf(split_runtime, monkeypatch):
    companion = split_runtime["namespace_companion"] / "src"
    (companion / "prime_rl/utils/sampler_readback.py").write_text("raise AssertionError('shadowed owner must not execute')\n")
    repin(split_runtime)
    with pytest.raises(ValueError, match="owner origins differ"):
        origin(split_runtime, manifest(split_runtime), monkeypatch, [str(companion), str(split_runtime["namespace_source"])])


def test_companion_regular_parent_initializer_cannot_replace_selected_owner(split_runtime, monkeypatch, tmp_path):
    marker = tmp_path / "initializer-ran"
    init = split_runtime["namespace_companion"] / "src/prime_rl/utils/__init__.py"
    init.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    leaf = init.with_name("sampler_readback.py")
    leaf.symlink_to(split_runtime["namespace_source"] / "prime_rl/utils/sampler_readback.py")
    repin(split_runtime)
    with pytest.raises(ValueError, match="package chain mixes"):
        origin(split_runtime, manifest(split_runtime), monkeypatch)
    assert not marker.exists()


def test_selected_namespace_path_cannot_be_omitted_from_replayed_proof(split_runtime, monkeypatch):
    retained = manifest(split_runtime)
    _, chain = origin(split_runtime, retained, monkeypatch)
    origins = {"prime_rl.utils.sampler_readback": chain["prime_rl.utils.sampler_readback"],
               "script": runtime._owned(split_runtime["native"] / "scripts/parity_diagnostics/sampler_readback.py", retained)}
    chain["prime_rl"]["namespace"] = [str(split_runtime["namespace_companion"] / "src/prime_rl")]
    with pytest.raises(ValueError, match="Native namespace differs"):
        runtime.verify_owner_origins("readback", origins, chain, retained)
