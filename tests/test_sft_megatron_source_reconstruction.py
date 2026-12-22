"""Optional real native reconstruction, with locally supplied immutable sources.

Set PRELUDE_NATIVE_OWNER_CHECKOUT and PRELUDE_MEGATRON_SOURCE_ARCHIVE. No
downloads, runtime imports, model files or GPUs are needed. The ordinary Hub
source boundary must retain packed boundaries, buffer initialization and post-load cache reclamation.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from prelude_hub.pinned_files import file_entry
from prelude_hub.sft_megatron import MEGATRON_OWNER, PATCHES, PATCH_ROOT, _source


@pytest.mark.parametrize("tamper", [None, "buffer", "post-load", "timing"])
def test_public_reconstruction_keeps_native_corrections(tmp_path, tamper):
    checkout = os.environ.get("PRELUDE_NATIVE_OWNER_CHECKOUT")
    archive = os.environ.get("PRELUDE_MEGATRON_SOURCE_ARCHIVE")
    if not checkout or not archive:
        pytest.skip("Bind the native owner checkout and pinned framework archive.")
    patch = PATCH_ROOT / "megatron-prelude-handoff.patch"
    assert file_entry(patch)["sha256"] == "sha256:" + PATCHES[patch.name]
    producer = tmp_path / "producer"
    _source(Path(checkout), MEGATRON_OWNER["revision"],
            ["workflows/third_party/sft-megatron"], producer, [patch])
    vendor = producer / "workflows/third_party/sft-megatron"
    low_memory = vendor / "remap-before-grad-buffer.patch"
    assert file_entry(low_memory)["sha256"] == (
        "sha256:b283ba5dc4b08ae0ae727cc44f4ae7284a5e915c56ccd54a351443212f44bf85")
    post_load = vendor / "post-load-memory-reclaim.patch"
    assert file_entry(post_load)["sha256"] == "sha256:14668166e2cf8ff061ec7cac6957150907bcc33a8f4827c9b19a1eb017cc5259"
    timing = vendor / "synchronized-timing-window.patch"
    assert file_entry(timing)["sha256"] == "sha256:f5a4cf31b2f73f8d2a0c93bdf3a451452b3a2c55296c2fbf131b663ef84101fe"
    if tamper:
        target = {"buffer": low_memory, "post-load": post_load, "timing": timing}[tamper]
        target.write_bytes(target.read_bytes() + b"\n")
    output = tmp_path / "native"
    output.mkdir()
    script = '''from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import prelude_sft_prepare as native
native.reconstruct(Path(sys.argv[2]), Path(sys.argv[3]))
'''
    result = subprocess.run(
        [sys.executable, "-B", "-c", script,
         str(producer / "workflows/components/workers"), archive, str(output)],
        capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if tamper:
        assert result.returncode != 0
        message = {"buffer": "parameter-buffer initialization", "post-load": "post-load memory-reclaim", "timing": "timing-window"}[tamper]
        assert message + " patch differs" in result.stderr
        assert not (output / "megatron").exists()
        return
    assert result.returncode == 0, result.stderr
    source = output / "megatron"
    expected = {
        "pretrain_gpt.py": "c90125c5a75a48b47aa2cc51ab6261523e4133db6c9cc03f467411d45da2d1e7",
        "megatron/core/distributed/param_and_grad_buffer.py":
            "870e06ca4d72162e9df9adb9b2c6c6b23fd1d848da0fc4f6d529b5053cfb89c8",
    }
    expected.update({'megatron/core/utils.py': 'f9578bf4f37aad5d72d21f8cfc194de8766fb6eaa2a05dceb4148429408680aa', 'megatron/training/training.py': '6af81125302cc2b60fa2f4a243c0d88e4c8211028c5965f422b3f5fe3de255aa', 'megatron/core/distributed/finalize_model_grads.py': 'dd5d1d93c9bbc6213b268dd7a7a1916d117df3c6fa1ba53ebe8dec2a51163539'})
    expected.update({
        "megatron/training/arguments.py": "fb742a9da2d05adec97154f3f0dc45d31f611d904df11f79614db07b3e7adb5f",
        "megatron/training/synchronized_timing.py": "bdeeab546ab4e72ffeb75f2da7913ab2d0c38f1ab724f2394979d183a4e7cea7",
    })
    receipt = json.loads((output / "native-source.json").read_text())
    assert receipt["runtime_qualified"] is False
    assert [item["name"] for item in receipt["patches"]] == [
        "fork.patch", "parsed-softmax-scale.patch", "unset-eval-interval.patch",
        "packed-pp-padded-boundaries.patch", "remap-before-grad-buffer.patch",
        "post-load-memory-reclaim.patch", "synchronized-timing-window.patch"]
    for relative, expected_sha in expected.items():
        actual = file_entry(source / relative)
        assert actual["sha256"] == "sha256:" + expected_sha
        assert receipt[Path(relative).name] == {
            "sha256": expected_sha, "bytes": actual["bytes"]}
