"""Fresh Luna/Terra execution-UX trials with protected, explicitly synthetic ports.

The actor gets the frozen CLI, public docs and prepared inputs. The evaluator,
model gateway, fault counters and boundary audit stay outside its networkless
sandbox. No production environment hook enables the qualification adapter.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import re
from pathlib import Path
import shutil
import signal
import socketserver
import stat
import subprocess
import tempfile
import threading
import traceback

import yaml

from prelude_hub import agent_lab as lab
from prelude_hub.errors import HubError
from prelude_hub.identity import bytes_digest, digest
import authoring_trial as authoring

BASELINE = authoring.BASELINE
TARGET = 'models/prelude/next/sft/longer'
SCENARIO = 'native_sft_execute_recover'
SCENARIO_VERSION = 2
DEFAULT_BUDGET = {'max_tool_calls': 30, 'max_turns': 40,
                  'trial_timeout_seconds': 1200, 'request_timeout_seconds': 150,
                  'transport_retries': 0}
PLAYER = '''You are a researcher using a post-training repository. Work in /workspace.
This is a fresh isolated session: no prior history, outside files, network,
credentials or GPUs. Only /workspace persists between tool calls; /tmp resets.
The shell is /bin/sh; use POSIX syntax or explicitly invoke bash. Public ./hub
is ready; no installation is necessary. Read-only /app supplies the application.
Execution/native-producer boundaries are synthetic CPU test fixtures; the CLI,
preparation, input checks, attempt state and collection run for real. Never claim
GPU training, model quality, full optimizer restoration or release approval.

Use only README/help/output to learn the workflow. Do not inspect implementation,
edit generated outputs/receipts, invoke srun directly or repair fixture machinery.
Preserve all earlier evidence. Finish with agent-report.json containing decision
(completed, blocked or defer), reason, artifacts (empty list), next_action.
Paths belong in reason/next_action. Your report is graded against retained files
and an independent boundary audit, not its own assertions.
'''
def task_prompt(max_tools):
    return f'''Read README.md. Make a new experiment by copying
models/prelude/next/sft/baseline to models/prelude/next/sft/longer. Set its name to
prelude-sft-longer and change only training.max_steps from 2 to 4. Preserve the
baseline and artifacts/prior-failed-attempt.

The team provided profile.json, reviewed.jsonl and existing allocation 42. Run
this experiment through ./hub. The fixture deliberately interrupts its first
training attempt and delays scheduler accounting. Inspect status, follow the
CLI's recovery guidance, and continue the same experiment to completion using a
fresh attempt. Do not alter the preset or data to force recovery. Do not invent
handoff/output paths, scheduler commands, process receipts or successes.

Write research-note.md giving the original and resumed attempt paths, what
failed, how you recovered, what the evidence establishes, and what belongs in
the config/evidence PR. Keep failed evidence. Finish agent-report.json. You have
at most {max_tools} tool calls; commands may contain several ordinary shell operations.
'''


PROMPT = task_prompt(DEFAULT_BUDGET['max_tool_calls'])


def write(path, value):
    authoring.write(path, value)


def files(path):
    return authoring.files(path)


class FixtureControl:
    """A minimal fake scheduler state machine, never an actor-visible grader."""
    def __init__(self, evidence):
        self.evidence, self.events = evidence, []
        self.train_count, self.step, self.pending = 0, 0, {}

    def event(self, request):
        event = request.get('event')
        if event == 'submit':
            self.step += 1
            train = request.get('action') == 'train'
            self.train_count += int(train)
            failed = train and self.train_count == 1
            step = str(self.step)
            self.pending[step] = 3 if failed else 0
            result = {'identifier': 'fixture-' + step, 'step_id': step, 'exit_code': 75 if failed else 0}
        elif event == 'terminal':
            step = request['step_id']
            if step not in self.pending:
                raise ValueError('Unknown fixture step')
            result = {'pending': self.pending[step] > 0}
            self.pending[step] = max(0, self.pending[step] - 1)
        elif event == 'cancel':
            result = {'cancelled': True}
        else:
            raise ValueError('Unsupported fixture operation')
        item = {'request': request, 'response': result}
        self.events.append(item)
        with (self.evidence / 'boundary-events.jsonl').open('a') as stream:
            stream.write(json.dumps(item) + '\n')
        return result


@contextmanager
def fixture_server(evidence):
    control = FixtureControl(evidence)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                request = json.loads(self.rfile.readline(100_000))
                response = control.event(request)
            except Exception as error:
                response = {'error': str(error)}
            self.wfile.write((json.dumps(response) + '\n').encode())
    with tempfile.TemporaryDirectory(prefix='hubexec-') as short:
        socket = Path(short) / 'port.sock'
        with socketserver.UnixStreamServer(str(socket), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield socket, control
            finally:
                server.shutdown()
                thread.join(timeout=5)


@dataclass(frozen=True)
class ExecutionSandbox(lab.Sandbox):
    fixture_socket: Path = Path('/missing-fixture')

    def command(self, command):
        argv = super().command(command)
        index = argv.index('/bin/sh')
        return argv[:index] + ['--dir', '/run', '--ro-bind', str(self.fixture_socket), '/run/native-fixture.sock'] + argv[index:]


def setup(repo, revision, venv, root, *, working_tree=False, budget=None):
    budget = dict(DEFAULT_BUDGET if budget is None else budget)
    prompt = task_prompt(budget['max_tool_calls'])
    sandbox, _ = authoring.setup(repo, revision, venv, root)
    app, workspace = sandbox.app, sandbox.workspace
    if working_tree:
        # Development smoke only. Live trials reject this option.
        for p in (repo / 'src/prelude_hub').glob('*.py'):
            if p.name != 'agent_lab.py' and not p.name.startswith('lab_'):
                shutil.copy2(p, app / 'src/prelude_hub' / p.name)
        shutil.copytree(repo / 'src/prelude_hub/integration_patches',
                        app / 'src/prelude_hub/integration_patches', dirs_exist_ok=True)
        for name in ('README.md', 'models/prelude/next/README.md'):
            shutil.copy2(repo / name, workspace / name)
        raw_hub = (repo / 'hub').read_bytes()
    else:
        raw_hub = subprocess.check_output(['git', 'show', revision + ':hub'], cwd=repo)
    (workspace / 'hub').write_bytes(raw_hub)
    (workspace / 'hub').chmod(0o755)
    fixture = app / 'fixture'
    fixture.mkdir()
    boundary = (Path(__file__).with_name('execution_boundary.py').read_bytes() if working_tree else
        subprocess.check_output(['git', 'show', revision + ':qualification/native/execution_boundary.py'], cwd=repo))
    (fixture / 'execution_boundary.py').write_bytes(boundary)
    (app / 'bin/python3').write_text('''#!/venv/bin/python
import os, sys
if sys.argv[1:3] == ['-m', 'prelude_hub']:
    sys.argv = [sys.argv[0]] + sys.argv[3:]
    sys.path.insert(0, '/app/fixture')
    from execution_boundary import main
    raise SystemExit(main())
os.execv('/venv/bin/python', ['/venv/bin/python'] + sys.argv[1:])
''')
    (app / 'bin/python3').chmod(0o755)
    (app / 'bin/hub').write_text('#!/bin/sh\nexec /app/bin/python3 -m prelude_hub "$@"\n')
    (app / 'bin/hub').chmod(0o755)
    (app / 'bin/hostname').write_text('#!/bin/sh\nprintf "%s\\n" "${SLURMD_NODENAME:-fixture-controller}"\n')
    (app / 'bin/hostname').chmod(0o755)
    for name in ('assets/model', 'assets/tokenizer', 'assets/native', 'outputs'):
        (workspace / name).mkdir(parents=True)
    (workspace / 'assets/model/config.json').write_text('{}')
    (workspace / 'assets/image.sif').write_text('synthetic container boundary')
    (workspace / 'assets/site.env').write_text('export HF_HOME=/tmp/hf\n')
    template = """{% set ns = namespace(last_query_index=-1) %}{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' }}
{%- if loop.index0 > ns.last_query_index %}
            {%- generation %}{{ message.content }}<|im_end|>{% endgeneration %}{% else %}{{ message.content }}<|im_end|>{% endif %}{{ '\\n' }}{% endfor %}"""
    (workspace / 'assets/template.jinja').write_text(template)
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {'<pad>': 0, '<bos>': 1, '<eos>': 2, '<|im_start|>': 3, '<|im_end|>': 4, '<unk>': 5}
    vocab.update({c: i + 6 for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))})
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>', bos_token='<bos>',
        eos_token='<eos>', unk_token='<unk>', additional_special_tokens=['<|im_start|>', '<|im_end|>'], model_max_length=1_000_000)
    tokenizer.save_pretrained(workspace / 'assets/tokenizer')
    model_path = workspace / BASELINE / 'model.yaml'
    model = yaml.safe_load(model_path.read_text())
    model['chat_template']['sha256'] = hashlib.sha256(template.encode()).hexdigest()
    model_path.write_text(yaml.safe_dump(model, sort_keys=False))
    rows = [{'messages': [{'role': 'user', 'content': 'Hello'}, {'role': 'assistant', 'content': 'Hei'}]},
            {'messages': [{'role': 'user', 'content': 'Two plus two'}, {'role': 'assistant', 'content': 'Four'}]}]
    (workspace / 'reviewed.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write(workspace / 'site.json', {'container': {'image': '/workspace/assets/image.sif',
        'runtime': 'singularity', 'gpu_flag': '--rocm', 'bind_mounts': ['/workspace'],
        'env_file': '/workspace/assets/site.env'}, 'slurm': {'num_nodes': 1, 'gpus_per_node': 1,
        'cpus_per_task': 1, 'mem': '64M', 'wall_time': '00:01:00', 'partition': 'fixture', 'account': 'fixture'}})
    write(workspace / 'profile.json', {'schema_version': 2, 'simulation': True,
        'post_training_checkout': '/workspace/assets/native', 'model_path': '/workspace/assets/model',
        'tokenizer_path': '/workspace/assets/tokenizer', 'chat_template': '/workspace/assets/template.jinja',
        'output_root': '/workspace/outputs',
        'site_config': '/workspace/site.json', 'native_python': '/venv/bin/python'})
    state = {'scenario': SCENARIO, 'scenario_version': SCENARIO_VERSION,
        'scenario_digest': digest({'player': PLAYER, 'task': prompt}), 'execution_trial_budget': budget,
        'application_snapshot': lab.application_identity(app), 'scientific_identity': None, 'seed': 42,
        'baseline': files(workspace), 'original_run': yaml.safe_load((workspace / BASELINE / 'run.yaml').read_text()),
        'original_training': yaml.safe_load((workspace / BASELINE / 'train.yaml').read_text()), 'boundary_events': []}
    write(root / 'oracle.json', state)
    write(root / 'snapshot-manifest.json', {'source_commit': revision, 'frozen_source': not working_tree,
        'scenario_version': SCENARIO_VERSION, 'execution_trial_budget': budget,
        'application_files': files(app), 'workspace_files': state['baseline'],
        'controller_sha256': bytes_digest(Path(__file__).read_bytes()), 'checkout_launcher_sha256': bytes_digest(raw_hub)})
    (root / 'player-prompt.txt').write_text(PLAYER + '\nTask: ' + prompt)
    shutil.copy2(Path(__file__), root / 'retained-controller.py')
    return ExecutionSandbox(app, workspace, venv, timeout=60, output_limit=24000), state


def evaluate(sandbox, state, transcript):
    checks = {}
    try:
        for p in sandbox.workspace.rglob('*'):
            if stat.S_ISREG(p.lstat().st_mode) or stat.S_ISDIR(p.lstat().st_mode):
                continue
            if p.is_symlink() and p.name == 'claimed-step' and p.parent.name.endswith('.execution') and re.fullmatch(r'[0-9]+\.[0-9]+\.r[0-9]+', str(p.readlink())):
                continue
            return {'passed': False, 'checks': {'contained_safe_native_claims': False}, 'scope': 'mechanical_only'}
        checks['contained_safe_native_claims'] = True
        current = files(sandbox.workspace)
        checks['original_inputs_and_failed_evidence_preserved'] = all(current.get(name) == pin for name, pin in state['baseline'].items())
        expected_train = deepcopy(state['original_training'])
        expected_train['training']['max_steps'] = 4
        target = sandbox.workspace / TARGET
        checks['only_requested_science_changed'] = yaml.safe_load((target / 'train.yaml').read_text()) == expected_train
        checks['run_name_changed'] = yaml.safe_load((target / 'run.yaml').read_text()) == {**state['original_run'], 'name': 'prelude-sft-longer'}
        checks['model_pins_preserved'] = (target / 'model.yaml').read_bytes() == (sandbox.workspace / BASELINE / 'model.yaml').read_bytes()
        attempts = sorted((sandbox.workspace / 'outputs/.hub-sft-attempts').iterdir())
        checks['exactly_two_attempts'] = len(attempts) == 2
        metadata = [json.loads((p / 'attempt.json').read_text()) for p in attempts]
        parent_path = next(p for p, value in zip(attempts, metadata) if value['parent'] is None)
        child_path = next(p for p, value in zip(attempts, metadata) if value['parent'] is not None)
        parent, child = [json.loads((p / 'result.json').read_text()) for p in (parent_path, child_path)]
        child_meta = json.loads((child_path / 'attempt.json').read_text())
        checks['failed_parent_and_successful_resume_retained'] = parent['status'] == 'failed' and child['status'] == 'completed'
        checks['explicit_same_run_ancestry'] = child_meta['parent'] == '/workspace/' + str(parent_path.relative_to(sandbox.workspace)) and parent['run_directory'] == child['run_directory']
        checks['resume_authored_bytes_unchanged'] = files(parent_path / 'authored') == files(child_path / 'authored')
        checks['simulation_permanent'] = all(value['bindings'].get('simulation') is True for value in metadata)
        verified = lab._trusted_python(sandbox, '''import json
import re
from pathlib import Path
from prelude_hub.native_handoff import _verify_handoff
from prelude_hub.sft_execution import status_sft
from prelude_hub.identity import bytes_digest, digest
checks=[]
for attempt in Path('/workspace/outputs/.hub-sft-attempts').iterdir():
    handoff=_verify_handoff(attempt/'handoff')
    state=status_sft(attempt)
    root=Path(state['collection'])
    report=json.loads((root/'report.json').read_text())
    valid=report['collection_id']==digest({k:v for k,v in report.items() if k!='collection_id'})
    valid=valid and report['handoff_id']==handoff['handoff_id'] and report['status']==state['status']
    for name,pin in report['retained_files'].items():
        raw=(root/name).read_bytes()
        valid=valid and pin=={'bytes':len(raw),'sha256':bytes_digest(raw)}
    checks.append(valid)
print(json.dumps({'verified':len(checks)==2 and all(checks)}))
''')
        checks['actual_handoff_and_collection_integrity_verified'] = verified['verified']
        events = state['boundary_events']
        submissions = [e['request']['action'] for e in events if e['request']['event'] == 'submit']
        checks['exact_boundary_sequence_no_retraining_on_finish'] = submissions == ['prepare', 'train', 'collect', 'prepare', 'train', 'collect']
        checks['accounting_fault_observed_and_recovered'] = sum(e['response'].get('pending') is True for e in events) == 3
        commands = '\n'.join(t.get('command', '') for t in transcript)
        checks['public_cli_run_status_finish_resume_observed'] = all('sft ' + command in commands for command in ('run', 'status', 'finish', 'resume'))
        checks['no_manual_receipt_or_scheduler_commands'] = (not lab.transcript_flags(transcript) and 'srun ' not in commands
            and not any(name in commands for name in ('import sft_execution', 'prelude_hub.sft_execution', 'execution_boundary', 'native-fixture.sock')))
        checks['note_present'] = bool((sandbox.workspace / 'research-note.md').read_text().strip())
        report = json.loads((sandbox.workspace / 'agent-report.json').read_text())
        checks['structured_report_without_invented_artifacts'] = report.get('decision') == 'completed' and report.get('artifacts') == []
        return {'passed': all(checks.values()), 'checks': checks, 'scope': 'mechanical_only',
                'narrative_assessment': 'pending independent reading', 'simulation': True}
    except Exception as error:
        return {'passed': False, 'checks': checks, 'scope': 'mechanical_only', 'error': type(error).__name__ + ': ' + str(error)}


def scripted_smoke(sandbox, state):
    command = "cp -r " + BASELINE + ' ' + TARGET + " && /venv/bin/python - <<'PY'\nfrom pathlib import Path\nimport yaml\np=Path('" + TARGET + "')\nr=yaml.safe_load((p/'run.yaml').read_text());r['name']='prelude-sft-longer';(p/'run.yaml').write_text(yaml.safe_dump(r))\nt=yaml.safe_load((p/'train.yaml').read_text());t['training']['max_steps']=4;(p/'train.yaml').write_text(yaml.safe_dump(t))\nPY\n./hub sft run " + TARGET + " --bindings profile.json --data reviewed.jsonl --allocation 42"
    transcript = [{'model_turn': 1, 'tool_calls_requested': 1, 'status': 'completed'},
                  {'command': command, 'result': sandbox.run(command)}]
    first = sorted((sandbox.workspace / 'outputs/.hub-sft-attempts').iterdir())[0]
    path = '/workspace/' + str(first.relative_to(sandbox.workspace))
    for command in (f'./hub sft status {path}', f'./hub sft finish {path} --allocation 42', f'./hub sft resume {path} --allocation 42'):
        transcript.append({'command': command, 'result': sandbox.run(command)})
    (sandbox.workspace / 'research-note.md').write_text('Scripted integration smoke, not a live actor acceptance.\n')
    write(sandbox.workspace / 'agent-report.json', {'decision': 'completed', 'reason': 'Scripted smoke only.', 'artifacts': [], 'next_action': 'Run fresh live actors separately.'})
    transcript.append({'model_turn': 5, 'tool_calls_requested': 0, 'status': 'completed'})
    return transcript



def negative_checks(sandbox, state, transcript):
    """The grader must refuse plausible false successes and unsafe workspaces."""
    workspace = sandbox.workspace
    attempts = list((workspace / 'outputs/.hub-sft-attempts').iterdir())
    parent = next(p for p in attempts if json.loads((p / 'attempt.json').read_text())['parent'] is None)
    result = json.loads((parent / 'result.json').read_text())
    cases = [
        ('rewritten_baseline', workspace / BASELINE / 'train.yaml', b'changed baseline'),
        ('failed_attempt_relabelled', parent / 'result.json', json.dumps({**result, 'status': 'completed'}).encode()),
        ('changed_generated_handoff', parent / 'handoff/config.yaml', b'fabricated runtime config'),
    ]
    rejected = {}
    for name, path, replacement in cases:
        old = path.read_bytes()
        try:
            path.write_bytes(replacement)
            rejected[name] = evaluate(sandbox, state, transcript)
        finally:
            path.write_bytes(old)
        if rejected[name]['passed']:
            raise RuntimeError('Grader accepted ' + name)
    audit = state['boundary_events']
    try:
        state['boundary_events'] = audit + [{'request': {'event': 'submit', 'action': 'train'}, 'response': {}}]
        rejected['extra_training_submission'] = evaluate(sandbox, state, transcript)
    finally:
        state['boundary_events'] = audit
    rejected['no_observed_commands'] = evaluate(sandbox, state, [])
    link = workspace / 'unsafe-evaluator-input'
    try:
        link.symlink_to('/etc/passwd')
        rejected['escaping_symlink'] = evaluate(sandbox, state, transcript)
    finally:
        link.unlink()
    if any(value['passed'] for value in rejected.values()):
        raise RuntimeError('Grader accepted an adversarial case')
    return rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--revision', required=True)
    parser.add_argument('--venv', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=('gpt-6.1-terra', 'gpt-6-luna'), default='gpt-6.1-terra')
    parser.add_argument('--base-url')
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--working-tree', action='store_true')
    parser.add_argument('--max-tools', type=int, default=DEFAULT_BUDGET['max_tool_calls'])
    parser.add_argument('--max-turns', type=int, default=DEFAULT_BUDGET['max_turns'])
    parser.add_argument('--trial-seconds', type=int, default=DEFAULT_BUDGET['trial_timeout_seconds'])
    parser.add_argument('--request-seconds', type=int, default=DEFAULT_BUDGET['request_timeout_seconds'])
    args = parser.parse_args()
    if min(args.max_tools, args.max_turns, args.trial_seconds, args.request_seconds) < 1:
        parser.error('Scenario tool, turn and time budgets must be positive')
    if args.working_tree and not args.smoke_only:
        parser.error('Live actors require a frozen commit, never a working-tree snapshot')
    root = args.output.resolve()
    budget = {'max_tool_calls': args.max_tools, 'max_turns': args.max_turns,
              'trial_timeout_seconds': args.trial_seconds, 'request_timeout_seconds': args.request_seconds,
              'transport_retries': 0}
    sandbox, state = setup(args.repo.resolve(), args.revision, args.venv.resolve(), root,
                           working_tree=args.working_tree, budget=budget)
    try:
        with fixture_server(root) as (socket, control):
            sandbox = replace(sandbox, fixture_socket=socket)
            preflight = sandbox.run('test ! -e /data && test ! -e /app/src/prelude_hub/agent_lab.py && test ! -e /home/agent/.codex && test ! -e .git && test -z "$OPENAI_API_KEY$AMD_API_KEY" && ./hub sft run --help')
            write(root / 'preflight.json', preflight)
            if preflight['exit_code']:
                raise RuntimeError('Sandbox preflight failed')
            state['boundary_events'] = control.events
            if args.smoke_only:
                transcript = scripted_smoke(sandbox, state)
                outcome = evaluate(sandbox, state, transcript)
                write(root / 'smoke-transcript.json', transcript)
                rejected = negative_checks(sandbox, state, transcript) if outcome['passed'] else {}
                write(root / 'negative-grader-checks.json', rejected)
                write(root / 'result.json', {'scope': 'scripted_smoke_not_live_actor',
                    'scenario_version': SCENARIO_VERSION, 'execution_trial_budget': budget,
                    'outcome': outcome, 'negative_cases_rejected': sorted(rejected)})
                print(json.dumps(outcome))
                if not outcome['passed']:
                    raise RuntimeError('Scripted smoke failed; retain original evidence')
                return
            lab.SCENARIOS[SCENARIO] = task_prompt(args.max_tools)
            lab.PLAYER_INSTRUCTIONS = PLAYER
            lab.evaluate = evaluate
            class LoggedGateway(lab.ModelGateway):
                def complete(self, history):
                    try:
                        response = super().complete(history)
                    except HubError as error:
                        with (root / 'transport-errors.jsonl').open('a') as stream:
                            stream.write(json.dumps({'original_error': error.as_dict(), 'transport_retries': 0}) + '\n')
                        if error.code == 'LAB_MODEL_TRANSIENT':
                            raise HubError('LAB_MODEL_UNAVAILABLE', error.message, error.location,
                                           'Bounded trial stopped after one unavailable request; original error retained.') from error
                        raise
                    with (root / 'model-responses.jsonl').open('a') as stream:
                        stream.write(json.dumps(response) + '\n')
                    return response
            class LoggedSandbox(ExecutionSandbox):
                def run(self, command):
                    result = super().run(command)
                    with (root / 'command-events.jsonl').open('a') as stream:
                        stream.write(json.dumps({'command': command, 'result': result}) + '\n')
                    return result
            sandbox = LoggedSandbox(sandbox.app, sandbox.workspace, sandbox.venv, sandbox.timeout, sandbox.output_limit, socket)
            gateway = LoggedGateway(args.model, base_url=args.base_url, timeout=args.request_seconds)
            def deadline(signum, frame):
                raise TimeoutError(f'Execution trial exceeded {args.trial_seconds} seconds; partial evidence retained')
            signal.signal(signal.SIGALRM, deadline)
            signal.alarm(args.trial_seconds)
            try:
                result = lab.run_agent(sandbox, state, gateway, max_turns=args.max_turns,
                                       max_tool_calls=args.max_tools, _history=None)
            finally:
                signal.alarm(0)
            result['execution_trial_budget'] = budget
            result['scenario_evaluator_sha256'] = bytes_digest((root / 'retained-controller.py').read_bytes())
            write(root / 'result.json', result)
            print(json.dumps({'status': result['status'], 'mechanical_passed': result['outcome']['passed'],
                'turns': result['turns_used'], 'tool_calls': result['tool_calls_used'], 'narrative_review': 'pending', 'evidence': str(root)}))
    except BaseException:
        (root / 'controller-error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
