"""Exercise actual producer export code, including a real CPU HF save/load."""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

from prelude_hub.campaign import REVISION
from prelude_hub.native_handoff import _source
from test_campaign_native import ROOT, upstream as upstream


def test_shipped_native_inference_export_uses_consolidated_weights(upstream, tmp_path):
    source = _source(upstream, tmp_path, ROOT / "src/prelude_hub/integration_patches/post-training-native-handoff.patch")
    tests = source / "tests"
    tests.mkdir()
    original = subprocess.check_output(["git", "-C", str(upstream), "show", REVISION + ":tests/test_inference_checkpoint.py"])
    (tests / "test_inference_checkpoint.py").write_bytes(original)
    subprocess.run(["git", "apply", "--unsafe-paths", "--directory=" + str(source),
                    "--include=*/test_zero3_inference_checkpoint.py",
                    str(ROOT / "qualification/native/post-training-tests.patch")], check=True, capture_output=True)
    result = subprocess.run([sys.executable, "-m", "pytest", str(tests), "-q",
                             "--junitxml=" + str(source / "export-junit.xml")],
                            cwd=source, env={**os.environ, "PYTHONPATH": str(source / "src"),
                                             "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    suite = ET.parse(source / "export-junit.xml").getroot().find("testsuite")
    assert int(suite.attrib["tests"]) >= 21
    assert all(int(suite.attrib[key]) == 0 for key in ("failures", "errors", "skipped"))
