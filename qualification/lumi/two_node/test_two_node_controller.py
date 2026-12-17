"""CPU controller tests; no Slurm processes, credentials or GPUs are used."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from prelude_hub.errors import HubError

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "lumi_two_node_controller", Path(__file__).with_name("two_node_controller.py")
)
controller = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(controller)


class ControllerTests(unittest.TestCase):
    def test_delayed_accounting_retries_observation_only(self):
        class Backend:
            calls = 0

            def terminal_step(self, identifier):
                self.calls += 1
                if self.calls == 1:
                    raise HubError("execution_terminal", "Not yet visible")
                return {"state": "CANCELLED"}

        with tempfile.TemporaryDirectory() as tmp:
            backend = Backend()
            result = controller.observe_terminal(
                backend, "owned-step", Path(tmp), tries=2, interval=0
            )
            self.assertEqual(result["state"], "CANCELLED")
            self.assertEqual(backend.calls, 2)
            self.assertTrue((Path(tmp) / "terminal-observation-00.json").is_file())

    def test_missing_rank_or_partial_json_is_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "resume_check").mkdir()
            (root / "trainer_state.json").write_text('{"global_step":1000}')
            (root / "resume_check/rank0.json").write_text('[{"state":{"step":1000}}]')
            self.assertIsNone(controller.complete_fingerprints(root, 2))
            (root / "resume_check/rank1.json").write_text("[{")
            self.assertIsNone(controller.complete_fingerprints(root, 2))
            (root / "resume_check/rank1.json").write_text('[{"state":{"step":1000}}]')
            self.assertEqual(len(controller.complete_fingerprints(root, 2)["rank_fingerprints"]), 2)

    def run_workflow(self, *, collect_failure=False, terminal_failure=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site = root / "site.yaml"
            site.write_text(
                json.dumps(
                    {
                        "slurm": {
                            "num_nodes": 2,
                            "gpus_per_node": 1,
                            "partition": "dev-g",
                            "account": "test",
                        },
                        "container": {
                            "runtime": "singularity",
                            "image": "/fake/image.sif",
                            "gpu_flag": "--rocm",
                            "bind_mounts": [tmp],
                        },
                    }
                )
            )
            calls = []
            cancelled = threading.Event()
            target = root / "trial-01"
            run = target / "outputs/native-run"
            terminal = {"node_names": ["node0", "node1"]}

            class Backend:
                def __init__(self, *args):
                    pass

                def submit(self, job):
                    self.job = job
                    argv = list(job.argv)
                    calls.append(argv)
                    if "prepare_two_node.py" in argv[1]:
                        handoff = target / ("resume-handoff" if "--resume" in argv else "handoff")
                        handoff.mkdir(parents=True)
                        run.mkdir(parents=True, exist_ok=True)
                        (handoff / "manifest.json").write_text(
                            json.dumps({"run_directory": str(run), "handoff_id": "fake-handoff"})
                        )
                        (handoff / "command.json").write_text(
                            json.dumps(
                                {
                                    "argv": ["native", handoff.name],
                                    "cwd": str(run),
                                    "ownership_lock": str(run / "lock"),
                                }
                            )
                        )
                    elif argv[0] == "native" and argv[1] == "handoff":
                        checkpoint = run / "checkpoints/checkpoint-1000"
                        (checkpoint / "resume_check").mkdir(parents=True)
                        (checkpoint / "trainer_state.json").write_text('{"global_step":1000}')
                        for rank in range(2):
                            (checkpoint / "resume_check" / f"rank{rank}.json").write_text(
                                '[{"state":{"step":1000}}]'
                            )
                    elif "collect" in argv and not collect_failure:
                        output = Path(argv[argv.index("--output") + 1])
                        output.mkdir()
                        (output / "report.json").write_text(
                            json.dumps(
                                {
                                    "status": "completed",
                                    "native_frozen_source_matches": True,
                                    "attempt_workers": {"terminal_step_verified": True},
                                }
                            )
                        )
                    return "fake-step"

                def wait(self, identifier):
                    argv = list(self.job.argv)
                    if argv == ["native", "handoff"]:
                        if not cancelled.wait(timeout=5):
                            raise RuntimeError("Test controller failed to cancel")
                        return {"state": "cancelled", "exit_code": 143, "stdout": "", "stderr": ""}
                    failed = collect_failure and "collect" in argv
                    return {
                        "state": "failed" if failed else "completed",
                        "exit_code": 1 if failed else 0,
                        "stdout": "resume_check PASSED at step 1000: weights and optimizer state match on all 2 ranks.",
                        "stderr": "",
                    }

                def cancel(self, identifier):
                    cancelled.set()

                def terminal_step(self, identifier):
                    if terminal_failure:
                        raise HubError("execution_terminal", "No scheduler accounting")
                    return terminal

            argv = [
                "two_node_controller.py",
                "--root",
                tmp,
                "--hub",
                tmp,
                "--retained",
                tmp,
                "--site",
                str(site),
                "--allocation",
                "123",
            ]
            with (
                patch.object(controller, "SlurmAllocationBackend", Backend),
                patch.object(controller, "lock_exit", side_effect=[73, 0]),
                patch.object(controller.time, "sleep"),
                patch("sys.argv", argv),
            ):
                if collect_failure or terminal_failure:
                    with self.assertRaises((RuntimeError, HubError)):
                        controller.main()
                    self.assertFalse(any("--resume" in argv for argv in calls))
                    self.assertFalse((root / "evidence/trial-01/controller-result.json").exists())
                else:
                    controller.main()
                    result = json.loads(
                        (root / "evidence/trial-01/controller-result.json").read_text()
                    )
                    self.assertEqual(result["distinct_worker_hosts"], ["node0", "node1"])
                    process = json.loads(
                        (root / "evidence/trial-01/resume-process.json").read_text()
                    )
                    self.assertEqual(process["schema_version"], 3)
                    self.assertEqual(process["scheduler"], terminal)
                    self.assertTrue(result["simulation"])

    def test_happy_path_requires_collection_and_native_resume_log(self):
        self.run_workflow()

    def test_failed_collection_never_prepares_continuation(self):
        self.run_workflow(collect_failure=True)

    def test_missing_terminal_evidence_never_prepares_continuation(self):
        self.run_workflow(terminal_failure=True)


if __name__ == "__main__":
    unittest.main()
