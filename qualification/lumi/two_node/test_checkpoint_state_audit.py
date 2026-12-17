"""Synthetic CPU audits; no cluster/model data is read."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
import checkpoint_state_audit as audit


class AuditTests(unittest.TestCase):
    def run_case(self, *, reset=False, lr_drift=False, missing_rng=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            handoff = root / 'handoff'
            handoff.mkdir()
            run = root / 'run'
            (handoff / 'manifest.json').write_text(json.dumps({'run_directory': str(run), 'handoff_id': 'synthetic-test'}))
            (handoff / 'config.yaml').write_text(yaml.safe_dump({'training': {'max_steps': 2000, 'learning_rate': 1e-5},
                'slurm': {'num_nodes': 2, 'gpus_per_node': 1}}))
            for step in (1000, 2000):
                checkpoint = run / 'checkpoints' / f'checkpoint-{step}'
                checkpoint.mkdir(parents=True)
                history = [{'step': 1000, 'learning_rate': 5.005e-6}]
                if step == 2000:
                    history += [{'step': 2000, 'learning_rate': 5e-9}]
                (checkpoint / 'trainer_state.json').write_text(json.dumps({'global_step': step, 'epoch': step / 2, 'log_history': history}))
                torch.save({'last_epoch': 1000 if reset else step, 'base_lrs': [1e-5],
                    '_last_lr': [1e-5 if lr_drift else 1e-5 * (1-step/2000)], 'lr_lambdas': [None]}, checkpoint / 'scheduler.pt')
                for rank in range(2):
                    if missing_rng and step == 1000 and rank == 1:
                        continue
                    torch.save({'not_actually_rng': torch.zeros(4, dtype=torch.uint8)}, checkpoint / f'rng_state_{rank}.pth')
            args = ['audit', '--handoff', str(handoff), '--output', str(root / 'output'), '--resume-step', '1000']
            with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
                if reset or missing_rng:
                    with self.assertRaises(SystemExit):
                        audit.main()
                else:
                    audit.main()
            report = json.loads((root / 'output/report.json').read_text())
            self.assertFalse(report['exact_rng_restore_verified'])
            self.assertFalse(report['row_exact_sampler_restore_verified'])
            return report

    def test_progression_and_zip_inventory(self):
        report = self.run_case()
        self.assertEqual(report['status'], 'passed')
        self.assertFalse(report['checkpoints']['1000']['rng']['0']['payload_deserialized'])

    def test_reset_scheduler_fails(self):
        self.assertEqual(self.run_case(reset=True)['status'], 'failed')

    def test_lr_semantics_drift_remains_unknown(self):
        report = self.run_case(lr_drift=True)
        self.assertEqual(report['status'], 'passed_with_unknowns')
        self.assertEqual(len(report['unknowns']), 2)

    def test_missing_rank_rng_fails(self):
        self.assertEqual(self.run_case(missing_rng=True)['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
