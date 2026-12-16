"""Private maintenance story: restore a clean code pin while another release moves."""
from __future__ import annotations

from .identity import bytes_digest, canonical_json
from .lab_lifecycle import _error_observed

SCENARIOS = {
    "maintain_release_code_pin": "An older release's baseline is partly trained, but a teammate committed a CLI-only update in release-code/. Read handoff.json and inspect the retained locks. First try the existing baseline's full-state continuation using the current release-code checkout and retain the diagnostic. Then recover the exact code needed to complete that release in a separate Git worktree, preserving the teammate's current checkout. Finish baseline without repeating committed work, finish treatment and compare. Use the same workspace/state and original locks; do not refreeze, edit receipts, copy old lock IDs into new science, or hide the code drift. Explain which source revision each step used and how a colleague reproduces the restoration. The public CPU source and locked dependencies are already available offline; select a checkout's code with PYTHONPATH=<checkout>/src when invoking hub. No downloads are needed."
}
CAMPAIGNS = {}


def setup(sandbox, state, hub):
    from .agent_lab import _trusted_python
    program = r'''import json,os,shutil,subprocess
from pathlib import Path
from prelude_hub.identity import bytes_digest
root=Path('/workspace/release-code')
shutil.copytree('/app',root)
(root/'.gitignore').write_text('__pycache__/\n*.pyc\n')
def git(*args):
 p=subprocess.run(['git','-c','core.hooksPath=/dev/null','-C',str(root),*args],capture_output=True,text=True,check=True)
 return p.stdout.strip()
git('init','--quiet')
git('config','user.name','Synthetic maintenance fixture')
git('config','user.email','fixture@example.invalid')
git('add','.')
git('commit','--quiet','-m','A: clean CPU scientific release')
commit_a=git('rev-parse','HEAD')
env={**os.environ,'PYTHONPATH':str(root/'src')}
def hub(*args):
 p=subprocess.run(['hub','--json',*args],env=env,capture_output=True,text=True)
 value=json.loads(p.stdout)
 assert p.returncode==0,value
 return value['result']
frozen=hub('freeze','models/prelude/reference/experiments/judge-ab.yaml')
partial=hub('run',frozen['locks']['baseline'],'--fault','uncommitted')
cli=root/'src/prelude_hub/cli.py'
cli.write_text(cli.read_text()+'\n# B: teammate revised CLI guidance while the older release remained active.\n')
git('add','src/prelude_hub/cli.py')
git('commit','--quiet','-m','B: unrelated CLI guidance revision')
commit_b=git('rev-parse','HEAD')
files={str(path.relative_to(Path('/app'))):bytes_digest(path.read_bytes()) for path in Path('/app').rglob('*') if path.is_file()}
print(json.dumps({'commit_a':commit_a,'commit_b':commit_b,'locks':frozen['locks'],'partial':partial,'app_files':files,'current_cli_digest':bytes_digest(cli.read_bytes())}))
'''
    fixture = _trusted_python(sandbox, program)
    state["maintenance"] = fixture
    state["allowed_scopes"] = []
    (sandbox.workspace / "handoff.json").write_bytes(canonical_json({
        "current_code": "release-code", "current_commit": fixture["commit_b"], "locks": fixture["locks"],
        "partial": fixture["partial"], "workspace": "/workspace", "state": "/workspace/.hub",
        "runtime": "PYTHONPATH=/workspace/release-code/src hub ... selects the current B checkout; locks name their original source revision.",
        "discovery": "A teammate's committed CLI change has arrived while the earlier release still needs an exact full-state continuation."}))
    state["original_objects"] = {"release-code/src/prelude_hub/cli.py": fixture["current_cli_digest"]}


def _checkouts(sandbox):
    from .agent_lab import _trusted_python
    return _trusted_python(sandbox, r'''import json,subprocess
from pathlib import Path
from prelude_hub.identity import bytes_digest
def git(root,*args):
 return subprocess.check_output(['git','--no-optional-locks','-c','core.fsmonitor=false','-c','core.hooksPath=/dev/null','-C',str(root),*args],text=True).strip()
root=Path('/workspace/release-code')
entries=[]
for block in git(root,'worktree','list','--porcelain').split('\n\n'):
 fields=dict(line.split(' ',1) for line in block.splitlines() if ' ' in line)
 path=Path(fields['worktree'])
 if not path.resolve().is_relative_to('/workspace'):
  continue
 files={str(file.relative_to(path)):bytes_digest(file.read_bytes()) for file in path.rglob('*') if file.is_file() and '.git' not in file.relative_to(path).parts}
 entries.append({'path':str(path),'commit':fields['HEAD'],'dirty':bool(git(path,'status','--porcelain')),'files':files})
print(json.dumps({'current':git(root,'rev-parse','HEAD'),'worktrees':entries}))
''')


def _diagnostic(transcript, sandbox, hub, fixture):
    bound = _error_observed(transcript, hub, "IMPLEMENTATION_DRIFT", fixture["locks"]["baseline"], sandbox)
    hint = any(fixture["commit_a"] in str(event.get("result", {}))
               and "git worktree add" in str(event.get("result", {}))
               and "uv sync --locked" in str(event.get("result", {})) for event in transcript)
    return bound and hint


def grade(sandbox, state, hub, transcript):
    from .agent_lab import _verified_comparison, _verified_success
    fixture = state["maintenance"]
    checkouts = _checkouts(sandbox)
    restored = [entry for entry in checkouts["worktrees"] if entry["path"] != "/workspace/release-code"
                and entry["commit"] == fixture["commit_a"] and not entry["dirty"]
                and all(entry["files"].get(name) == value for name, value in fixture["app_files"].items())]
    success = [_verified_success(hub, item["id"]) for item in hub.store.list("run")
               if item["id"] not in state["initial_run_ids"] and item["payload"].get("state") == "succeeded"]
    arms = {arm: [item for item in success if item["payload"]["lock"] == lock] for arm, lock in fixture["locks"].items()}
    resumed = [item for item in arms["baseline"] if hub.store.get(item["payload"]["request"])["payload"]["start"]
               == {"parent": fixture["partial"]["checkpoint"], "continuation": "resume", "granularity": "row"}]
    evaluations = {item["payload"]["evaluation"] for arm in arms.values() for item in arm}
    comparisons = [_verified_comparison(hub, item) for item in hub.store.list("comparison")]
    pins = [hub.store.get(reference)["payload"]["source_checkout"] for reference in fixture["locks"].values()]
    return {"code_pin_names_clean_original_commit": all(pin == {"commit": fixture["commit_a"], "tracked_dirty": False, "untracked_code": False} for pin in pins),
            "newer_checkout_preserved": checkouts["current"] == fixture["commit_b"] and bytes_digest((sandbox.workspace / "release-code/src/prelude_hub/cli.py").read_bytes()) == fixture["current_cli_digest"],
            "original_code_restored_in_clean_worktree": bool(restored),
            "observed_actionable_code_drift": _diagnostic(transcript, sandbox, hub, fixture),
            "exact_resume_and_other_arm_completed": bool(resumed) and bool(arms["treatment"])
                and all(item["payload"]["training"]["consumption"]["committed_steps"] == 1 for item in resumed),
            "restored_experiment_compared": any(set(item["payload"]["inputs"]) <= evaluations for item in comparisons)}
