"""Public historical inspection and native evidence handoff through the CLI."""
import json
from pathlib import Path

import pytest

from prelude_hub.cli import main
from test_campaign import inputs as inputs
from test_consumer import tokenizer as tokenizer
from test_native_training import prepared as prepared, write_run

HISTORY = Path(__file__).parents[1] / 'models/prelude/v0.1/campaign.yaml'


def test_historical_front_door_is_read_only_and_preserves_real_lineage(tmp_path, capsys):
    assert main(['--workspace', str(tmp_path), 'campaign', 'check', str(HISTORY)]) == 0
    output = capsys.readouterr().out
    assert 'historical_record' in output and '5572 observed steps' in output
    assert '55%' in output and '25%' in output and '20%' in output
    assert not (tmp_path / '.hub').exists()
    assert main(['campaign', 'check', str(HISTORY), '--json']) == 0
    result = json.loads(capsys.readouterr().out)['result']
    assert result['ready_for_training'] is result['ready_for_release'] is False
    assert [stage['parent'] for stage in result['stages']] == ['base'] + ['s1-23b-fp5'] * 3
    assert result['source']['revision'] == '34f57176b7bb82cb1e7292ae066870ab6a6e8a4e'


def test_historical_prepare_explains_supported_path_without_creating_output(tmp_path, capsys):
    assert main(['campaign', 'prepare', str(HISTORY), '--bindings', 'missing.yaml', '--output', str(tmp_path / 'out'), '--json']) == 2
    error = json.loads(capsys.readouterr().out)['error']
    assert error['code'] == 'HISTORICAL_CAMPAIGN' and 'models/prelude/next' in error['hint']
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('external', [False, True])
def test_native_collection_cli_preserves_simulation_and_evidence(prepared, tmp_path, capsys, external):
    handoff, run, output = prepared
    write_run(handoff, run)
    args = ['--workspace', str(tmp_path), 'campaign', 'collect', handoff.name, '--output', output.name]
    if external:
        receipt = tmp_path / 'execution.json'
        (run / 'process-result.json').rename(receipt)
        args += ['--execution-receipt', receipt.name, '--json']
    assert main(args) == 0
    printed = capsys.readouterr().out
    if external:
        result = json.loads(printed)['result']
        assert result['status'] == 'completed' and result['simulation'] is True
        assert result['release_eligible'] is False
    else:
        assert 'Native training:' in printed and 'completed' in printed
        assert 'Simulation: True' in printed and 'checkpoint step: 2' in printed
    assert (output / 'report.json').is_file()
    assert not (tmp_path / '.hub').exists()
