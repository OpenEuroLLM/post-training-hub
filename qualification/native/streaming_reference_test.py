"""Actual patched native verifier, with generated CPU dataset/collator fixtures."""
from contextlib import contextmanager
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / 'src/prelude_hub/integration_patches/post-training-native-handoff.patch'


@pytest.fixture(scope='module')
def verifier(tmp_path_factory):
    source = tmp_path_factory.mktemp('native_streaming_verifier') / 'native'
    source.mkdir()
    subprocess.run(['git', 'apply', '--unsafe-paths', '--directory=' + str(source),
                    '--include=*/preparation_check.py', str(PATCH)], check=True, capture_output=True)
    module_path = source / 'src/post_training/data/preparation_check.py'
    spec = importlib.util.spec_from_file_location('native_preparation_streaming', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example(index=0):
    return {'input_ids': [index + 1, 2], 'assistant_masks': [0, 1], 'record_id': f'fixture-{index}'}


def reference(tmp_path, rows, *, legacy=False):
    path = tmp_path / 'preparation.json'
    if legacy:
        body = {'examples': list(rows), 'receipt': {'policy': 'fixture'}}
    else:
        target = tmp_path / 'preparation-examples.jsonl'
        h, size, count = hashlib.sha256(), 0, 0
        with target.open('wb') as stream:
            for row in rows:
                raw = json.dumps(row, separators=(',', ':')).encode() + b'\n'
                stream.write(raw)
                h.update(raw)
                size += len(raw)
                count += 1
        body = {'schema_version': 2, 'kind': 'native_preparation_reference',
            'examples_file': target.name, 'examples_pin': {'bytes': size, 'sha256': 'sha256:' + h.hexdigest()},
            'example_count': count, 'receipt': {'policy': 'fixture'}}
    path.write_text(json.dumps(body))
    return SimpleNamespace(preparation_reference=str(path), preparation_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def rewrite(config, modify):
    path = Path(config.preparation_reference)
    body = json.loads(path.read_text())
    modify(body)
    path.write_text(json.dumps(body))
    config.preparation_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()


class Array:
    def __init__(self, value):
        self.value = value

    def tolist(self):
        return self.value


class Trainer:
    def __init__(self, rows, *, corrupt=False, main=True):
        self.rows, self.corrupt = rows, corrupt
        self.accelerator = SimpleNamespace(is_main_process=main)
        self.iterated = False
        self.collated = 0

    @property
    def train_dataset(self):
        self.iterated = True
        return self.rows

    def data_collator(self, rows):
        assert len(rows) == 1
        self.collated += 1
        row = rows[0]
        labels = [token if mask else -100 for token, mask in zip(row['input_ids'], row['assistant_masks'])]
        if self.corrupt:
            labels[-1] = -100
        return {'input_ids': Array([row['input_ids']]), 'labels': Array([labels])}


@pytest.fixture
def scratch_guard(verifier, tmp_path, monkeypatch):
    original_temp = verifier.TemporaryDirectory
    original_connect = verifier.sqlite3.connect
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    seen = {'directories': [], 'databases': []}

    @contextmanager
    def directory(**kwargs):
        with original_temp(dir=scratch, **kwargs) as path:
            seen['directories'].append(Path(path))
            yield path

    def connect(path):
        assert str(path).startswith(str(scratch)) and path != ':memory:'
        database = original_connect(path)
        seen['databases'].append(database)
        return database

    monkeypatch.setattr(verifier, 'TemporaryDirectory', directory)
    monkeypatch.setattr(verifier.sqlite3, 'connect', connect)
    yield seen
    assert seen['directories'] and all(not path.exists() for path in seen['directories'])
    for database in seen['databases']:
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            database.execute('SELECT 1')


@pytest.mark.parametrize('legacy', [False, True])
def test_more_than_ten_thousand_examples_and_exact_duplicates(verifier, tmp_path, scratch_guard, monkeypatch, legacy):
    count = 10003
    config = reference(tmp_path, (example(index % 5001) for index in range(count)), legacy=legacy)
    if not legacy:
        original = Path.read_bytes
        def read_bytes(path):
            assert path.name != 'preparation-examples.jsonl', 'Stream dataset-sized references.'
            return original(path)
        monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    trainer = Trainer(example(index % 5001) for index in range(count))
    result = verifier.verify_preparation(trainer, config, tmp_path)
    assert result['examples'] == count and result['exact_tokens_masks_and_labels']
    assert trainer.collated == count
    assert json.loads((tmp_path / 'preparation-check.json').read_text()) == result


@pytest.mark.parametrize('change', ['late_token', 'late_mask', 'missing', 'extra_duplicate', 'missing_duplicate'])
def test_late_and_duplicate_population_mismatches_fail(verifier, tmp_path, scratch_guard, change):
    count = 10003
    config = reference(tmp_path, (example(index % 2) for index in range(count)))
    def rows():
        yield from (example(index % 2) for index in range(count - 1))
        last = example((count - 1) % 2)
        if change == 'late_token':
            last['input_ids'][-1] = 999
        elif change == 'late_mask':
            last['assistant_masks'] = [1, 0]
        elif change == 'missing':
            return
        elif change == 'missing_duplicate':
            last = example(1)
        yield last
        if change == 'extra_duplicate':
            yield example(0)
    with pytest.raises(ValueError, match='population differs'):
        verifier.verify_preparation(Trainer(rows()), config, tmp_path)
    assert not (tmp_path / 'preparation-check.json').exists()


@pytest.mark.parametrize('change', ['hash', 'size', 'truncate', 'count', 'duplicate_key', 'invalid_json', 'nonfinite', 'not_object'])
def test_bad_reference_stops_before_dataset_or_collator(verifier, tmp_path, scratch_guard, change):
    config = reference(tmp_path, [example()])
    path = tmp_path / 'preparation-examples.jsonl'
    if change == 'hash':
        rewrite(config, lambda body: body['examples_pin'].update(sha256='sha256:' + '0' * 64))
    elif change == 'size':
        rewrite(config, lambda body: body['examples_pin'].update(bytes=1))
    elif change == 'count':
        rewrite(config, lambda body: body.update(example_count=2))
    else:
        path.write_bytes({'truncate': b'{', 'duplicate_key': b'{"input_ids":[1],"input_ids":[2],"assistant_masks":[1]}\n',
            'invalid_json': b'{broken}\n', 'nonfinite': b'{"input_ids":[NaN],"assistant_masks":[1]}\n',
            'not_object': b'[]\n'}[change])
    trainer = Trainer([example()])
    with pytest.raises(ValueError):
        verifier.verify_preparation(trainer, config, tmp_path)
    assert not trainer.iterated and trainer.collated == 0
    assert not (tmp_path / 'preparation-check.json').exists()


@pytest.mark.parametrize('path', ['/tmp/escape', '../escape', 'a/../../escape', './preparation-examples.jsonl', 'a//b', '.', 'a\\b', 'bad\x00name'])
def test_example_paths_cannot_escape(verifier, tmp_path, scratch_guard, path):
    config = reference(tmp_path, [example()])
    rewrite(config, lambda body: body.update(examples_file=path))
    with pytest.raises(ValueError, match='normalized relative'):
        verifier.verify_preparation(Trainer([example()]), config, tmp_path)


@pytest.mark.parametrize('kind', ['leaf', 'ancestor', 'fifo'])
def test_example_path_refuses_links_and_nonregular_files(verifier, tmp_path, scratch_guard, kind):
    config = reference(tmp_path, [example()])
    path = tmp_path / 'preparation-examples.jsonl'
    if kind == 'leaf':
        original = tmp_path / 'retained.jsonl'
        path.rename(original)
        path.symlink_to(original)
    elif kind == 'ancestor':
        (tmp_path / 'real').mkdir()
        path.rename(tmp_path / 'real/records.jsonl')
        (tmp_path / 'alias').symlink_to(tmp_path / 'real', target_is_directory=True)
        rewrite(config, lambda body: body.update(examples_file='alias/records.jsonl'))
    else:
        path.unlink()
        os.mkfifo(path)
    with pytest.raises(ValueError, match='symbolic links|regular file'):
        verifier.verify_preparation(Trainer([example()]), config, tmp_path)


def test_packed_rows_preserve_boundaries_and_collator_labels(verifier, tmp_path, scratch_guard):
    config = reference(tmp_path, [example(), example(1), example()])
    packed = {'input_ids': [1, 2, 2, 2, 1, 2], 'assistant_masks': [0, 1, 0, 1, 0, 1], 'seq_lengths': [2, 2, 2]}
    trainer = Trainer(iter([packed]))
    assert verifier.verify_preparation(trainer, config, tmp_path)['examples'] == 3
    assert trainer.collated == 1
    with pytest.raises(ValueError, match='collator'):
        verifier.verify_preparation(Trainer([packed], corrupt=True), config, tmp_path)
    for lengths in ([2, 4], [2, 2], [0, 6], [True, 5]):
        with pytest.raises(ValueError, match='population|boundaries'):
            verifier.verify_preparation(Trainer([{**packed, 'seq_lengths': lengths}]), config, tmp_path)


def test_per_rank_scratch_but_only_main_process_writes_receipt(verifier, tmp_path, scratch_guard):
    config = reference(tmp_path, [example()])
    trainer = Trainer(itertools.repeat(example(), 1), main=False)
    assert verifier.verify_preparation(trainer, config, tmp_path)['examples'] == 1
    assert not (tmp_path / 'preparation-check.json').exists()


@pytest.mark.parametrize('change', [
    {'schema_version': True}, {'kind': 'guess'}, {'extra': 1}, {'example_count': 0},
    {'example_count': True}, {'receipt': None}, {'examples_pin': {}},
    {'examples_pin': {'bytes': True, 'sha256': 'sha256:' + 'a' * 64}},
    {'examples_pin': {'bytes': 10, 'sha256': 'a' * 64}}, {'examples_file': None},
])
def test_manifest_contract_rejects_ambiguous_shapes(verifier, tmp_path, scratch_guard, change):
    config = reference(tmp_path, [example()])
    rewrite(config, lambda body: body.update(change))
    with pytest.raises(ValueError):
        verifier.verify_preparation(Trainer([example()]), config, tmp_path)


@pytest.mark.parametrize('row', [
    {'input_ids': [], 'assistant_masks': []},
    {'input_ids': [True], 'assistant_masks': [1]},
    {'input_ids': [1, 2], 'assistant_masks': [1]},
    {'input_ids': [1], 'assistant_masks': [0]},
    {'input_ids': [1], 'assistant_masks': [2]},
    {'input_ids': [1], 'assistant_masks': [True]},
])
def test_invalid_token_or_mask_reference_prevents_dataset_access(verifier, tmp_path, scratch_guard, row):
    config = reference(tmp_path, [row])
    trainer = Trainer([row])
    with pytest.raises(ValueError, match='Preparation requires'):
        verifier.verify_preparation(trainer, config, tmp_path)
    assert not trainer.iterated


def test_manifest_pin_nonmapping_and_empty_legacy_fail(verifier, tmp_path):
    config = reference(tmp_path, [example()], legacy=True)
    config.preparation_sha256 = '0' * 64
    with pytest.raises(ValueError, match='digest changed'):
        verifier.verify_preparation(Trainer([example()]), config, tmp_path)
    path = Path(config.preparation_reference)
    path.write_text('[]')
    config.preparation_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='JSON object'):
        verifier.verify_preparation(Trainer([example()]), config, tmp_path)
    for examples in ([], None):
        path.write_text(json.dumps({'examples': examples}))
        config.preparation_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match='nonempty examples'):
            verifier.verify_preparation(Trainer([example()]), config, tmp_path)


def test_reference_change_during_streaming_is_rejected(verifier, tmp_path, scratch_guard, monkeypatch):
    config = reference(tmp_path, [example()])
    path = tmp_path / 'preparation-examples.jsonl'
    encoded = verifier._encoded
    def mutate(ids, mask):
        with path.open('ab') as stream:
            stream.write(b'\n')
        return encoded(ids, mask)
    monkeypatch.setattr(verifier, '_encoded', mutate)
    trainer = Trainer([example()])
    with pytest.raises(ValueError, match='changed or differ'):
        verifier.verify_preparation(trainer, config, tmp_path)
    assert not trainer.iterated


def test_duplicate_multiset_allows_reordering_and_blank_lines(verifier, tmp_path, scratch_guard):
    config = reference(tmp_path, [example(), example(1), example()])
    path = tmp_path / 'preparation-examples.jsonl'
    path.write_bytes(b'\n' + path.read_bytes() + b'\n')
    rewrite(config, lambda body: body.update(examples_pin={
        'bytes': path.stat().st_size, 'sha256': 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()}))
    assert verifier.verify_preparation(Trainer([example(1), example(), example()]), config, tmp_path)['examples'] == 3


def test_native_iterator_failure_closes_and_removes_scratch(verifier, tmp_path, scratch_guard):
    config = reference(tmp_path, [example()])
    def fail():
        yield example()
        raise RuntimeError('Native dataset failed')
    with pytest.raises(RuntimeError, match='dataset failed'):
        verifier.verify_preparation(Trainer(fail()), config, tmp_path)
    assert not (tmp_path / 'preparation-check.json').exists()
