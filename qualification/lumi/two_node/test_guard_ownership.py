import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

from guard_ownership_controller import write_fixture


class GuardFixtureTests(unittest.TestCase):
    def test_real_shell_guards_and_parent_loss_on_local_filesystem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            write_fixture(root)
            workers = []
            for rank in range(2):
                env = {**os.environ, "SLURM_JOB_ID": "42", "SLURM_STEP_ID": "1", "SLURM_NODEID": str(rank),
                       "SLURM_PROCID": str(rank), "SLURM_LOCALID": "0", "SLURM_STEP_NUM_NODES": "2",
                       "SLURM_STEP_NUM_TASKS": "2", "SLURMD_NODENAME": socket.gethostname(),
                       "SLURM_RESTART_COUNT": "0"}
                workers.append(subprocess.Popen([sys.executable, str(Path(__file__).with_name("guard_ownership_worker.py")), str(root)],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            try:
                for worker in workers:
                    stdout, stderr = worker.communicate(timeout=15)
                    self.assertEqual(worker.returncode, 0, stdout + stderr)
                for rank in range(2):
                    result = json.loads((root / f"result-{rank}.json").read_text())
                    self.assertEqual(result["observations"]["duplicate_guard"], 74)
                    self.assertEqual(result["observations"]["after_intermediate_parents_killed"], 73)
                    self.assertEqual(result["observations"]["after_both_guard_exits"], 0)
                    self.assertEqual(result["intermediate_parent_exit"], -9)
                    self.assertTrue(result["simulation"])
                    self.assertFalse((root / f"forbidden-{rank}").exists())
            finally:
                for rank in range(2):
                    (root / f"release-{rank}").touch()
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
