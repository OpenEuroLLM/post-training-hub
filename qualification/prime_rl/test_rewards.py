"""Native CPU loader/reward contracts; only judge and LID inference are simulated."""

import importlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from aiohttp import web
from datasets import Dataset
import language_reward
import math_env
from rubric_judge_env import rubric as judge_module

FIXTURE = json.loads((Path(__file__).parent / "fixtures/manifest.json").read_text())
RECIPES = Path(__file__).resolve().parents[2] / "models/prelude/v0.1/rlvr"
ENVS = tomllib.loads((RECIPES / "run3d_j67615/orch_config.toml").read_text())["train"]["env"]
MODULES = {
    "math-env": math_env,
    "dolci-ifeval-env": importlib.import_module("dolci_ifeval_env.env"),
    "dolci-ifeval-env-fi": importlib.import_module("dolci_ifeval_env.env_fi"),
    "dolci-mtifeval-env": importlib.import_module("dolci_ifeval_env.mt_env"),
    "dolci-mtifeval-env-fi": importlib.import_module("dolci_ifeval_env.mt_env_fi"),
    "rubric-judge-env": importlib.import_module("rubric_judge_env.rubric_judge_env"),
}


@pytest.fixture(autouse=True)
def synthetic_tokenizer_resources(tmp_path, monkeypatch):
    import nltk
    from nltk.tokenize.punkt import PunktParameters, save_punkt_params
    from ifeval_env.IFEvalG import instructions_util

    resource = tmp_path / "nltk/tokenizers/punkt_tab/english"
    resource.mkdir(parents=True)
    for directory in (resource, resource.parent, resource.parent.parent, resource.parent.parent.parent):
        directory.chmod(0o700)
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path / "nltk")])
    save_punkt_params(PunktParameters(), dir=str(resource))
    nltk.data.clear_cache()
    nltk.tokenize._get_punkt_tokenizer.cache_clear()
    instructions_util._get_sentence_tokenizer.cache_clear()
    yield
    nltk.data.clear_cache()
    nltk.tokenize._get_punkt_tokenizer.cache_clear()
    instructions_util._get_sentence_tokenizer.cache_clear()


@pytest.fixture
def simulated_lid(monkeypatch):
    observed = []

    def predict(text, k):
        observed.append(text)
        language = "fi" if any(word in text.lower() for word in ("omena", "kirjoita")) else "en"
        return ["__label__" + language], [0.9]

    monkeypatch.setattr(language_reward, "_load_model", lambda *_: SimpleNamespace(predict=predict))
    return observed


@pytest_asyncio.fixture
async def judge_server():
    replies = [(200, "Score: 80")]
    requests = []

    async def respond(request):
        requests.append(await request.json())
        status, content = replies.pop(0) if len(replies) > 1 else replies[0]
        if status != 200:
            return web.Response(status=status, text=content)
        return web.json_response({"choices": [{"message": {"content": content}}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", respond)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{port}", replies=replies, requests=requests)
    finally:
        await runner.cleanup()


def constraints(word):
    return [{"instruction_id": ["keywords:existence"], "kwargs": [{"keywords": [word]}]}]


def write_input(root, name):
    root.mkdir()
    language = "finnish" if name.endswith("fi") else "english"
    prompt = FIXTURE[language + "_prompt"]
    word = "omena" if language == "finnish" else "apple"
    if "math" in name:
        Dataset.from_list([FIXTURE["math"]] * 2).to_parquet(str(root / "train.parquet"))
        return root
    if name.startswith("mtifeval"):
        rounds = constraints(word) + [
            dict(constraints(word)[0], turn_instruction="Keep the keyword; revise your answer.")
        ]
        rows = [
            {
                "prompt": json.dumps([{"role": "user", "content": prompt}]),
                "answer": json.dumps(rounds),
            }
        ] * 2
        path = root / "input.jsonl"
    elif name.startswith("ifeval"):
        rows = [
            {
                "prompt": "user: " + prompt,
                "ground_truth": json.dumps(constraints(word)),
                "dataset": ["ifeval"],
            }
        ] * 2
        if language == "english":
            Dataset.from_list(
                rows + [{"prompt": "Excluded category", "ground_truth": "[]", "dataset": ["math"]}]
            ).save_to_disk(str(root))
            return root
        path = root / "input.jsonl"
    else:
        rows = [
            {
                "prompt": "user: " + prompt,
                "ground_truth": "A useful reference answer.",
                "dataset": ["general-quality_ref"],
                "passrate": 0.5,
            }
        ] * 2
        path = root / "input.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def load_recipe_env(root, entry, judge_url):
    args = dict(entry["args"])
    path = write_input(root, entry["name"])
    args["dataset_path" if "dataset_path" in args else "dataset_name"] = str(path)
    if "judge_model_path" in args:
        args.update(
            judge_model_path="synthetic-judge", rm_server_url=judge_url, dataset_shuffle=False
        )
    return MODULES[entry["id"]].load_environment(**args)


def reward_function(env, name_fragment):
    return next(func for func in env.rubric._get_reward_funcs() if name_fragment in func.__name__)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ENVS, ids=lambda entry: entry["name"])
async def test_all_nine_native_loaders_and_rewards(entry, tmp_path, simulated_lid, judge_server):
    env = load_recipe_env(tmp_path / "input", entry, judge_server.url)
    try:
        dataset = env.get_dataset()
        assert len(dataset) == 2
        assert len(env.get_dataset(n=1)) == 1
        row = dataset[0]
        state = {"simulation": True}
        name = entry["name"]
        if "math" in name:
            reward = reward_function(env, "math_verify_score")
            assert (
                await reward(
                    completion=[
                        {"role": "assistant", "content": r"<think>Compute.</think>\boxed{1}"}
                    ],
                    answer=row["answer"],
                    state=state,
                )
                == 1.0
            )
            assert (
                await reward(
                    completion=[
                        {"role": "assistant", "content": r"<think>Compute.</think>\boxed{2}"}
                    ],
                    answer=row["answer"],
                    state=state,
                )
                == 0.0
            )
            assert (
                await reward(
                    completion=[{"role": "assistant", "content": r"<think>Unfinished \boxed{1}"}],
                    answer=row["answer"],
                    state=state,
                )
                == 0.0
            )
        elif "ifeval" in name:
            language = "finnish" if name.endswith("fi") else "english"
            response = (
                "<think>Reasoning in another language is outside answer-scope LID.</think>"
                + FIXTURE[language + "_answer"]
            )
            reward = reward_function(env, "ifeval_reward_func")
            assert reward(
                completion=[{"role": "assistant", "content": response}],
                answer=row["answer"],
                state=state,
                prompt=row["prompt"],
            ) == pytest.approx(0.975)
            assert (
                reward(
                    completion=[{"role": "assistant", "content": response}],
                    answer=row["answer"],
                    state={"is_truncated": True},
                    prompt=row["prompt"],
                )
                == 0
            )
            assert (
                reward(
                    completion=[{"role": "assistant", "content": "<think>apple omena"}],
                    answer=row["answer"],
                    state={},
                    prompt=row["prompt"],
                )
                == 0
            )
            if name.startswith("mtifeval"):
                conversation = {"answer": row["answer"], "trajectory": [{}]}
                await env.setup_state(conversation)
                assert (await env.env_response([], conversation))[0]["role"] == "user"
                conversation["trajectory"].append({})
                assert await env.env_response([], conversation) == []
        else:
            reward = reward_function(env, "llm_judge_score")
            score = await reward(
                completion=[
                    {
                        "role": "assistant",
                        "content": "<think>Private reasoning.</think>" + FIXTURE["english_answer"],
                    }
                ],
                answer=None,
                info=row["info"],
                state=state,
            )
            assert score == pytest.approx(0.8 * (1 - entry["args"]["language_reward_weight"] * 0.1))
            request = judge_server.requests[-1]
            assert request["model"] == "synthetic-judge"
            assert request["chat_template_kwargs"] == {"enable_thinking": False}
            assert "Private reasoning" not in request["messages"][0]["content"]
            assert "A useful reference answer" in request["messages"][0]["content"]
            assert "error" not in state
        assert state["simulation"] is True
    finally:
        for rubric in getattr(env.rubric, "rubrics", [env.rubric]):
            session = getattr(rubric, "_session", None)
            if session is not None:
                await session.close()
        await env.rubric.teardown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replies,error",
    [
        ([(429, "overloaded"), (200, "Score: 75")], None),
        ([(400, "bad request")], judge_module.JudgeRequestError),
        ([(200, "not a score")], judge_module.JudgeParseFailure),
    ],
)
async def test_judge_transport_and_format_failure_are_not_quality_scores(
    judge_server, replies, error, monkeypatch
):
    judge_server.replies[:] = replies
    monkeypatch.setattr(judge_module, "_JUDGE_RETRY_DELAY_S", 0)
    rubric = judge_module.LLMJudgeRubric("synthetic-judge", judge_server.url)
    state = {"simulation": True}
    try:
        score = await rubric.llm_judge_score(
            completion=[{"role": "assistant", "content": "An answer."}],
            answer=None,
            info={"prompt_text": "Question?"},
            state=state,
        )
        if error is None:
            assert score == 0.75 and "error" not in state
            assert len(judge_server.requests) == 2
        else:
            assert score == 0 and isinstance(state["error"], error)
            assert len(judge_server.requests) == (
                1 if error is judge_module.JudgeRequestError else 3
            )
    finally:
        await rubric._session.close()


def test_language_shaping_uses_answer_scope(simulated_lid):
    state = {"simulation": True}
    assert language_reward.apply_language_reward(
        0.8, "Kirjoita omena.", "An English answer here.", 0.25, state
    ) == pytest.approx(0.6)
    assert state["language_score"] == 0.0
    assert language_reward.apply_language_reward(
        0.8, "Kirjoita omena.", "Omena on tuttu hedelmä.", 0.25, state
    ) == pytest.approx(0.78)
    assert state["language_score"] == 0.9
    assert language_reward.select_text("answer", "visible", "reasoning and visible") == "visible"


def test_missing_language_model_fails_before_environment_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(language_reward, "DEFAULT_MODEL_PATH", str(tmp_path / "absent.bin"))
    with pytest.raises(RuntimeError, match="fastText LID model is missing"):
        language_reward.resolve_language_reward(0.25, "answer")


@pytest.mark.parametrize("language", ["en", "fi"])
def test_missing_sentence_tokenizer_is_an_infrastructure_error(language, monkeypatch):
    import nltk
    from ifeval_env.env import _check_constraints
    from ifeval_env.IFEvalG import instructions_util
    from dolci_ifeval_env.env_fi import _check_constraints_fi
    from dolci_ifeval_env.IFEvalG_fi import instructions_util_fi

    monkeypatch.setattr(nltk.data, "path", [])
    nltk.data.clear_cache()
    for module in (instructions_util, instructions_util_fi):
        module._get_sentence_tokenizer.cache_clear()
    label = json.dumps(
        [
            {
                "instruction_id": ["length_constraints:number_sentences"],
                "kwargs": [{"num_sentences": 2, "relation": "at least"}],
            }
        ]
    )
    check = _check_constraints if language == "en" else _check_constraints_fi
    with pytest.raises(LookupError, match="punkt"):
        check("One sentence. Another sentence.", label)
