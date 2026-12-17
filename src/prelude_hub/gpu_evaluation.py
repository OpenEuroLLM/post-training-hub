"""Real greedy generation on a bounded screen; this is not benchmark qualification.

The existing evaluation validator owns coverage, trace hashes and accounting.
This adapter accepts a deliberately narrow protocol and never echoes references
as generated text. Tokenization and model execution remain separate operations.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from importlib.metadata import version
from inspect import signature
import json
from pathlib import Path

from .errors import HubError
from .evaluation import _schedule, _seal, _trace_hashes, validate_bundle, validate_protocol
from .gpu_training import verify_checkpoint_files, verify_files
from .identity import bytes_digest, canonical_json, digest


ADAPTER = "transformers-greedy-screen@1"


def runtime_revision() -> str:
    return digest({name: version(name) for name in ("torch", "transformers", "accelerate")})


def code_revision() -> str:
    return bytes_digest(Path(__file__).read_bytes())


def validate_profile(protocol: dict, tokenizer, *, observed_runtime: str) -> None:
    validate_protocol(protocol)
    controls = {"schema_version": 1, "suite_role": "screen", "adapter": ADAPTER,
        "code_revision": code_revision(), "runtime_revision": observed_runtime,
        "mode": "no_think", "scored_channel": "final", "prompt_prefilled_reasoning": False,
        "sampling": {"temperature": 0.0, "top_p": 1.0}, "samples_per_item": 1,
        "retries_per_sample": 0, "serving_replicas": 1, "fewshot": 0, "max_reasoning_tokens": 0,
        "extractor": "literal-final-with-terminal-eos-removed@1", "scorer": "exact-match@1",
        "judge": "none", "sandbox": "no-tools", "uncertainty": "none-bounded-screen"}
    different = [key for key, value in controls.items() if protocol[key] != value]
    if different or any(metric != {"name": "exact_match", "units": "fraction"} for metric in protocol["metrics"].values()):
        raise HubError("GPU_EVAL_PROFILE", "Unsupported or unpinned greedy screen controls.", ",".join(different))
    template_matches = protocol["template"] == "raw-prompt@1" or (
        isinstance(tokenizer.chat_template, str) and bool(tokenizer.chat_template)
        and protocol["template"] == digest(tokenizer.chat_template))
    if protocol["tokenizer"] != digest(tokenizer.backend_tokenizer.to_str()) or not template_matches:
        raise HubError("GPU_EVAL_TOKENIZER", "The actual tokenizer/template differs from the frozen protocol.")
    if (len(protocol["stops"]) != 1 or tokenizer.convert_tokens_to_ids(protocol["stops"][0]) is None
            or tokenizer.convert_tokens_to_ids(protocol["stops"][0]) == tokenizer.unk_token_id
            or tokenizer.pad_token_id is None):
        raise HubError("GPU_EVAL_STOPS", "Use one actual EOS vocabulary token and an explicit padding token.")


def evaluate(request: dict, checkpoint: dict, directory: Path, tokenizer, *, generator,
             observed_runtime: str, evidence_path: Path | None = None) -> dict:
    """Generate and independently score outputs; generator never receives answers."""
    verify_checkpoint_files(checkpoint, directory)
    if request.get("simulation") is not False or request.get("fault") is not None or request["checkpoint_id"] != checkpoint["checkpoint_id"]:
        raise HubError("GPU_EVAL_REQUEST", "Evaluation requires the real retained checkpoint and an unchanged request.")
    protocol = request["protocol"]
    validate_profile(protocol, tokenizer, observed_runtime=observed_runtime)
    eos = tokenizer.convert_tokens_to_ids(protocol["stops"][0])
    attempts, traces = [], []
    for item, sample, retry, identity in _schedule(protocol):
        prompt = item["prompt"] if protocol["template"] == "raw-prompt@1" else tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"], "body": item["prompt"], "supervise": False}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if not input_ids or len(input_ids) > protocol["max_input_tokens"]:
            raise HubError("GPU_EVAL_LENGTH", "Rendered prompt exceeds the frozen input budget; truncation is disabled.", item["id"])
        output_ids = generator(input_ids, max_new_tokens=protocol["max_output_tokens"], eos_token_id=eos,
                               pad_token_id=tokenizer.pad_token_id)
        if (not isinstance(output_ids, list) or not output_ids or len(output_ids) > protocol["max_output_tokens"]
                or any(type(token) is not int or token < 0 for token in output_ids)
                or (eos in output_ids and output_ids.index(eos) != len(output_ids) - 1)):
            raise HubError("GPU_EVAL_GENERATION", "Native output token sequence violates the explicit generation budget/stopping rule.")
        stopped = output_ids[-1] == eos
        if not stopped and len(output_ids) != protocol["max_output_tokens"]:
            raise HubError("GPU_EVAL_GENERATION", "A short output without EOS has an unknown stopping reason.")
        raw = tokenizer.decode(output_ids, skip_special_tokens=False)
        final = tokenizer.decode(output_ids[:-1] if stopped else output_ids, skip_special_tokens=False)
        unexpected = any(marker in final for marker in ("<think>", "</think>", "<tool_call>", "<|channel>"))
        score = float(stopped and final.strip() == item["expected"].strip())
        attempt = {"attempt_id": identity, "item_id": item["id"], "sample": sample, "retry": retry,
            "seed": protocol["seed"], "language": item["language"], "task": item["task"],
            "rendered_input": prompt, "raw_output": raw, "channels": {"reasoning": "", "final": final, "tools": []},
            "finish_reason": "stop" if stopped else "length", "token_counts": {"input": len(input_ids),
                "input_untruncated": len(input_ids), "output": len(output_ids), "reasoning": 0},
            "verdict": {"status": "ok", "value": score}, "score": score, "error": None, "status": "ok"}
        if unexpected:
            attempt.update(status="failed", finish_reason="error", score=None, verdict=None,
                           error={"code": "unsupported_reasoning_or_tool_output"})
        _trace_hashes(attempt, protocol)
        attempts.append(attempt)
        traces.append({"attempt_id": identity, "input_ids": input_ids, "output_ids": output_ids})
    layer = {"protocol": deepcopy(protocol), "checkpoint_id": request["checkpoint_id"], "lock_id": request["lock_id"]}
    result = _seal({"schema_version": 1, "kind": "eval_bundle", "lock_id": request["lock_id"],
        "checkpoint_id": request["checkpoint_id"], "data_build": request["data_build"], "simulation": False,
        "qualification_scope": "workflow",
        "submitted": deepcopy(layer), "resolved": deepcopy(layer),
        "effective": {**layer, "unknown_overrides": [], "expected_attempt_ids": [row["attempt_id"] for row in attempts],
                      "simulation": False, "emitted_by": "runtime"},
        "attempts": attempts, "parent_bundle_id": None, "repair": None})
    validate_bundle(result)
    if evidence_path is not None:
        evidence_path.write_bytes(canonical_json({"schema_version": 1, "simulation": False,
            "checkpoint_id": checkpoint["checkpoint_id"], "bundle_id": result["bundle_id"],
            "synthetic_model": checkpoint["runtime"]["synthetic_model"], "runtime_revision": observed_runtime,
            "qualification": "Bounded workflow screen; no benchmark or model-quality claim.", "traces": traces}))
    return result


def generation_options(model, config) -> dict:
    """Isolate both generations of Transformers' model-default merge behavior.

    This adapter owns a dedicated evaluation model. Replacing its in-memory
    default config leaves checkpoint bytes intact and closes the 5.x None-field
    fallback. 4.x additionally needs its explicit model-default opt-out.
    """
    model.generation_config = deepcopy(config)
    return {"use_model_defaults": False} if "use_model_defaults" in signature(model.generate).parameters else {}


class CheckpointGenerator:
    def __init__(self, checkpoint: dict, directory: Path):
        import torch
        from transformers import AutoModelForCausalLM
        verify_checkpoint_files(checkpoint, directory)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise HubError("GPU_DEVICE", "Expose exactly one CUDA/ROCm GPU for generation.")
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(str(directory), local_files_only=True,
            trust_remote_code=False, use_safetensors=True, torch_dtype=getattr(torch, checkpoint["runtime"]["dtype"]),
            attn_implementation="eager").to("cuda")
        self.model.eval()

    def __call__(self, input_ids, *, max_new_tokens, eos_token_id, pad_token_id):
        from transformers import GenerationConfig
        from .gpu_worker import model_preflight
        model_preflight(self.model, [{"input_ids": input_ids}, {"input_ids": [eos_token_id, pad_token_id]}], len(input_ids) + max_new_tokens)
        tokens = self.torch.tensor([input_ids], dtype=self.torch.long, device="cuda")
        # Never inherit sampling, stop, penalty or forced-token defaults from
        # the checkpoint; 4.x and 5.x merge those defaults differently.
        config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                  eos_token_id=eos_token_id, pad_token_id=pad_token_id, use_cache=True)
        options = generation_options(self.model, config)
        with self.torch.no_grad():
            generated = self.model.generate(input_ids=tokens, attention_mask=self.torch.ones_like(tokens),
                                            generation_config=config, **options)
        return generated[0, len(input_ids):].cpu().tolist()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Real bounded greedy workflow screening; no downloads.")
    for name in ("request", "output", "checkpoint", "checkpoint-directory", "tokenizer", "tokenizer-manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--template", type=Path)
    args = parser.parse_args(argv)
    try:
        from transformers import AutoTokenizer
        verify_files(args.tokenizer, json.loads(args.tokenizer_manifest.read_text()))
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True, trust_remote_code=False)
        if args.template is not None:
            tokenizer.chat_template = args.template.read_text()
        checkpoint = json.loads(args.checkpoint.read_text())
        result = evaluate(json.loads(args.request.read_text()), checkpoint, args.checkpoint_directory, tokenizer,
            generator=CheckpointGenerator(checkpoint, args.checkpoint_directory), observed_runtime=runtime_revision(),
            evidence_path=args.output.parent / "generation.json")
        args.output.write_bytes(canonical_json(result))
    except HubError as exc:
        (args.output.parent / "gpu-evaluation-failure.json").write_bytes(canonical_json(exc.as_dict()))
        print(str(exc))
        return 2
    print("Real model outputs retained and independently scored; bounded workflow screen only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
