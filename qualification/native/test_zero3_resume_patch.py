"""Run the producer's callback tests from the exact shipped patches on CPU."""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

from prelude_hub.campaign import REVISION
from prelude_hub.native_handoff import _source
from test_campaign_native import ROOT, upstream as upstream


def test_shipped_native_resume_callback_and_actual_adam_state(upstream, tmp_path):
    source = _source(upstream, tmp_path, ROOT / "src/prelude_hub/integration_patches/post-training-native-handoff.patch")
    tests = source / "tests"
    tests.mkdir()
    original = subprocess.check_output(["git", "-C", str(upstream), "show", REVISION + ":tests/test_resume_check.py"])
    (tests / "test_resume_check.py").write_bytes(original)
    subprocess.run(["git", "apply", "--unsafe-paths", "--directory=" + str(source),
                    "--include=*/test_zero3_resume_check.py",
                    str(ROOT / "qualification/native/post-training-tests.patch")], check=True, capture_output=True)
    result = subprocess.run([sys.executable, "-m", "pytest", str(tests), "-q",
                             "--junitxml=" + str(source / "resume-junit.xml")],
                            cwd=source, env={**os.environ, "PYTHONPATH": str(source / "src"),
                                             "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    suite = ET.parse(source / "resume-junit.xml").getroot().find("testsuite")
    assert int(suite.attrib["tests"]) >= 31
    assert all(int(suite.attrib[key]) == 0 for key in ("failures", "errors", "skipped"))
