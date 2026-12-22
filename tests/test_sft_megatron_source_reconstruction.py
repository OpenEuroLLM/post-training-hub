"""Optional real native reconstruction, with locally supplied immutable sources.

Set PRELUDE_NATIVE_OWNER_CHECKOUT and PRELUDE_MEGATRON_SOURCE_ARCHIVE. No
downloads, runtime imports, model files or GPUs are needed. The ordinary Hub
source boundary must retain both packed-boundary and buffer-order corrections.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from prelude_hub.pinned_files import file_entry
from prelude_hub.sft_megatron import MEGATRON_OWNER, PATCHES, PATCH_ROOT, _source


@pytest.mark.parametrize("tamper", [False, True])
def test_public_reconstruction_keeps_both_native_corrections(tmp_path, tamper):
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
    if tamper:
        low_memory.write_bytes(low_memory.read_bytes() + b"\n")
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
        assert "parameter-buffer initialization patch differs" in result.stderr
        assert not (output / "megatron").exists()
        return
    assert result.returncode == 0, result.stderr
    source = output / "megatron"
    expected = {
        "pretrain_gpt.py": "a2359fc18c496316db183b3f5e1f3478f85bbbb9de3ac33a12deb7f4d275b855",
        "megatron/core/distributed/param_and_grad_buffer.py":
            "870e06ca4d72162e9df9adb9b2c6c6b23fd1d848da0fc4f6d529b5053cfb89c8",
    }
    receipt = json.loads((output / "native-source.json").read_text())
    assert receipt["runtime_qualified"] is False
    assert [item["name"] for item in receipt["patches"]] == [
        "fork.patch", "parsed-softmax-scale.patch", "unset-eval-interval.patch",
        "packed-pp-padded-boundaries.patch", "remap-before-grad-buffer.patch"]
    for relative, expected_sha in expected.items():
        actual = file_entry(source / relative)
        assert actual["sha256"] == "sha256:" + expected_sha
        assert receipt[Path(relative).name] == {
            "sha256": expected_sha, "bytes": actual["bytes"]}
