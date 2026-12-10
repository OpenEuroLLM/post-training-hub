#!/usr/bin/env python3
"""Validate OpenEuroLLM Prelude 9B checkpoint tokenizer, chat_template, and config metadata.

Zero-GPU, pure-stdlib (with optional `transformers` live render check) safety gate meant to run:
  1. Pre-training  (`--stage base`): verify the base/midtrain checkpoint before launching SFT/DPO.
  2. Post-export   (`--stage chat`): verify finalized inference checkpoints right after FSDP2 export.
  3. Pre-eval      (`--stage chat`): verify a checkpoint before spinning up multi-GPU eval servers.
  4. Remote audit  (`--hf-repo org/repo`): inspect HF Hub metadata JSONs without downloading weights.

Standard enforced (Prelude 9B, 256k vocab):
  - Required special token IDs in tokenizer.json:
      0=<unk>, 1=<bos>, 2=<eos>, 3=<|im_start|>, 4=<|im_end|>,
      11=<tool_call>, 12=</tool_call>, 13=<tools>, 14=</tools>,
      15=<tool_response>, 16=</tool_response>, 17=</think>, 18=<think>, 262144=<pad>
  - Stale Qwen3-151k IDs {151643, 151644, 151645, 151646} are FORBIDDEN everywhere.
  - config.json: vocab_size=262145, bos_token_id=1, pad_token_id=262144, bfloat16 dtype,
      use_cache=true (chat/inference), eos_token_id=2 (base) or includes 4 (chat).
  - generation_config.json: bos_token_id=1, pad_token_id=262144,
      eos_token_id=2 (base) or includes 4 (chat: 4, [4], or [4, 2]).
  - tokenizer_config.json: add_bos_token is NOT true (false or omitted), bos_token="<bos>",
      pad_token="<pad>", eos_token="<eos>" (base) or "<|im_end|>" (chat).
  - chat_template (chat stage): non-empty Jinja template (in chat_template.jinja or
      tokenizer_config.json) containing <|im_start|>, <|im_end|>, <think>, </think>,
      enable_thinking (hybrid mode), and tool-call tags; optional {% generation %} check.
  - Safetensors header dtype check (local dirs): warns/fails if F32 weights remain uncast.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STALE_QWEN_IDS = {151643, 151644, 151645, 151646}

BASE_SPECIAL_TOKENS: dict[int, tuple[str, ...]] = {
    0: ("<unk>",),
    1: ("<bos>",),
    2: ("<eos>",),
    3: ("<start_of_turn>", "<|im_start|>"),
    4: ("<end_of_turn>", "<|im_end|>"),
    262144: ("<pad>",),
}

CHAT_SPECIAL_TOKENS: dict[int, tuple[str, ...]] = {
    0: ("<unk>",),
    1: ("<bos>",),
    2: ("<eos>",),
    3: ("<|im_start|>",),
    4: ("<|im_end|>",),
    11: ("<tool_call>",),
    12: ("</tool_call>",),
    13: ("<tools>",),
    14: ("</tools>",),
    15: ("<tool_response>",),
    16: ("</tool_response>",),
    17: ("</think>",),
    18: ("<think>",),
    262144: ("<pad>",),
}

PRELUDE_VOCAB_SIZE = 262145


def _as_id_list(val: Any) -> list[int]:
    if val is None:
        return []
    if isinstance(val, int) and not isinstance(val, bool):
        return [val]
    if isinstance(val, list):
        return [x for x in val if isinstance(x, int) and not isinstance(x, bool)]
    return []


def _token_str(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


def _read_safetensors_dtypes(ckpt_dir: Path) -> set[str]:
    """Read tensor dtypes from safetensors JSON header without loading weight bytes."""
    files = sorted(ckpt_dir.glob("*.safetensors"))
    dtypes: set[str] = set()
    for sf in files[:4]:  # sampling up to 4 shards is fast and sufficient
        try:
            with sf.open("rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                if hdr_len > 64 * 1024 * 1024:
                    continue
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                if isinstance(meta, dict) and "dtype" in meta:
                    dtypes.add(str(meta["dtype"]))
        except Exception:
            continue
    return dtypes


def _fetch_hf_file(repo: str, revision: str, filename: str, token: str | None) -> str | None:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    headers = {"User-Agent": "oellm-post-training-hub-validator/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _load_files(
    ckpt_dir: Path | None,
    hf_repo: str | None,
    revision: str,
) -> dict[str, str | None]:
    names = [
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
    ]
    out: dict[str, str | None] = {}
    if ckpt_dir is not None:
        for name in names:
            p = ckpt_dir / name
            out[name] = p.read_text(encoding="utf-8") if p.is_file() else None
    else:
        assert hf_repo is not None
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            tp = Path.home() / ".cache" / "huggingface" / "token"
            if tp.is_file():
                token = tp.read_text(encoding="utf-8").strip()
        for name in names:
            if name == "tokenizer.json":
                # tokenizer.json can be ~15 MB on HF; only fetch if explicitly needed
                out[name] = None
                continue
            out[name] = _fetch_hf_file(hf_repo, revision, name, token)
    return out


def validate_checkpoint(
    ckpt_dir: Path | None,
    stage: str,
    reasoning_mode: str = "hybrid",
    require_generation_tags: bool = False,
    allow_f32_weights: bool = False,
    run_live_render: bool = True,
    hf_repo: str | None = None,
    revision: str = "main",
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}

    if ckpt_dir is not None and not ckpt_dir.is_dir():
        return {
            "passed": False,
            "target": str(ckpt_dir),
            "stage": stage,
            "errors": [f"Checkpoint directory does not exist: {ckpt_dir}"],
            "warnings": [],
            "checks": {},
        }

    raw = _load_files(ckpt_dir, hf_repo, revision)

    def _parse_json(name: str, required: bool = True) -> dict[str, Any] | None:
        txt = raw.get(name)
        if txt is None:
            if required:
                errors.append(f"Missing required metadata file: {name}")
            return None
        try:
            obj = json.loads(txt)
            if not isinstance(obj, dict):
                errors.append(f"{name} did not parse as a JSON object")
                return None
            return obj
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {name}: {exc}")
            return None

    cfg = _parse_json("config.json", required=True)
    gen_cfg = _parse_json("generation_config.json", required=True)
    tok_cfg = _parse_json("tokenizer_config.json", required=True)
    tok_json = _parse_json("tokenizer.json", required=(ckpt_dir is not None))

    # ------------------------------------------------------------------
    # 1. Stale Qwen3-151k ID guard across ALL JSON configs
    # ------------------------------------------------------------------
    for fname, obj in (
        ("config.json", cfg),
        ("generation_config.json", gen_cfg),
        ("tokenizer_config.json", tok_cfg),
    ):
        if not obj:
            continue
        for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
            ids = _as_id_list(obj.get(field))
            bad = sorted(set(ids) & STALE_QWEN_IDS)
            if bad:
                errors.append(
                    f"STALE QWEN3 ID in {fname}:{field}={obj.get(field)!r} "
                    f"(forbidden IDs {bad} decode to non-special subwords like '▁τέτο'/'▁Уточ' in Prelude 256k!)"
                )

    # ------------------------------------------------------------------
    # 2. config.json checks
    # ------------------------------------------------------------------
    if cfg:
        vocab = cfg.get("vocab_size")
        checks["vocab_size"] = vocab
        if vocab != PRELUDE_VOCAB_SIZE:
            errors.append(f"config.json vocab_size={vocab!r}, expected {PRELUDE_VOCAB_SIZE}")

        bos_id = cfg.get("bos_token_id")
        pad_id = cfg.get("pad_token_id")
        eos_ids = _as_id_list(cfg.get("eos_token_id"))
        dtype = cfg.get("torch_dtype") or cfg.get("dtype")
        use_cache = cfg.get("use_cache")
        checks["config"] = {
            "bos_token_id": bos_id,
            "eos_token_id": cfg.get("eos_token_id"),
            "pad_token_id": pad_id,
            "dtype": dtype,
            "use_cache": use_cache,
        }

        if bos_id != 1:
            errors.append(f"config.json bos_token_id={bos_id!r}, expected 1 (<bos>)")
        if pad_id != 262144:
            errors.append(f"config.json pad_token_id={pad_id!r}, expected 262144 (<pad>)")
        if stage == "base":
            if eos_ids != [2]:
                errors.append(f"config.json eos_token_id={cfg.get('eos_token_id')!r}, expected 2 (<eos>) for base stage")
        else:
            if 4 not in eos_ids:
                errors.append(f"config.json eos_token_id={cfg.get('eos_token_id')!r}, must include 4 (<|im_end|>) for chat stage")
            if use_cache is not True:
                errors.append(f"config.json use_cache={use_cache!r}, expected true for chat/inference checkpoint")

        if dtype != "bfloat16":
            msg = f"config.json dtype/torch_dtype={dtype!r}, expected 'bfloat16'"
            if allow_f32_weights:
                warnings.append(msg)
            else:
                errors.append(msg)

    # ------------------------------------------------------------------
    # 3. generation_config.json checks
    # ------------------------------------------------------------------
    if gen_cfg:
        gbos = gen_cfg.get("bos_token_id")
        gpad = gen_cfg.get("pad_token_id")
        geos = _as_id_list(gen_cfg.get("eos_token_id"))
        checks["generation_config"] = {
            "bos_token_id": gbos,
            "eos_token_id": gen_cfg.get("eos_token_id"),
            "pad_token_id": gpad,
        }
        if gbos not in (1, None):
            errors.append(f"generation_config.json bos_token_id={gbos!r}, expected 1")
        if gpad not in (262144, None):
            errors.append(f"generation_config.json pad_token_id={gpad!r}, expected 262144")
        if stage == "base":
            if geos and geos != [2]:
                errors.append(
                    f"generation_config.json eos_token_id={gen_cfg.get('eos_token_id')!r}, "
                    "expected 2 (<eos>) or empty for base stage"
                )
        else:
            if 4 not in geos:
                errors.append(
                    f"generation_config.json eos_token_id={gen_cfg.get('eos_token_id')!r}, "
                    "must include 4 (<|im_end|>) for chat stage"
                )
            unexpected = [x for x in geos if x not in (4, 2)]
            if unexpected:
                errors.append(
                    f"generation_config.json eos_token_id has unexpected IDs {unexpected} (allowed for chat: [4] or [4, 2])"
                )

    # ------------------------------------------------------------------
    # 4. tokenizer_config.json checks
    # ------------------------------------------------------------------
    if tok_cfg:
        add_bos = tok_cfg.get("add_bos_token")
        bos_tok = _token_str(tok_cfg.get("bos_token"))
        eos_tok = _token_str(tok_cfg.get("eos_token"))
        pad_tok = _token_str(tok_cfg.get("pad_token"))
        checks["tokenizer_config"] = {
            "add_bos_token": add_bos,
            "bos_token": bos_tok,
            "eos_token": eos_tok,
            "pad_token": pad_tok,
            "tokenizer_class": tok_cfg.get("tokenizer_class"),
        }
        if add_bos is True:
            errors.append(
                "tokenizer_config.json add_bos_token=true violates Prelude standard "
                "(must be false or omitted; chat_template / post_processor manages BOS)"
            )
        if bos_tok != "<bos>":
            errors.append(f"tokenizer_config.json bos_token={bos_tok!r}, expected '<bos>'")
        if pad_tok != "<pad>":
            errors.append(f"tokenizer_config.json pad_token={pad_tok!r}, expected '<pad>'")
        if stage == "base":
            if eos_tok not in ("<eos>", "</s>"):
                errors.append(f"tokenizer_config.json eos_token={eos_tok!r}, expected '<eos>' for base stage")
        else:
            if eos_tok != "<|im_end|>":
                errors.append(f"tokenizer_config.json eos_token={eos_tok!r}, expected '<|im_end|>' for chat stage")

    # ------------------------------------------------------------------
    # 5. tokenizer.json exact special-token ID alignment
    # ------------------------------------------------------------------
    if tok_json:
        id_to_tok = {
            t["id"]: t["content"]
            for t in tok_json.get("added_tokens", [])
            if isinstance(t, dict) and "id" in t and "content" in t
        }
        expected_map = BASE_SPECIAL_TOKENS if stage == "base" else CHAT_SPECIAL_TOKENS
        mismatches = []
        for tid, allowed_strs in expected_map.items():
            actual = id_to_tok.get(tid)
            if actual not in allowed_strs:
                mismatches.append(f"id {tid}: got {actual!r}, expected one of {allowed_strs!r}")
        checks["special_token_ids_ok"] = len(mismatches) == 0
        if mismatches:
            errors.append("tokenizer.json special token ID mismatches: " + "; ".join(mismatches))

    # ------------------------------------------------------------------
    # 6. chat_template validation (chat stage)
    # ------------------------------------------------------------------
    tpl = raw.get("chat_template.jinja") or (tok_cfg.get("chat_template") if tok_cfg else None)
    checks["has_chat_template"] = bool(tpl and isinstance(tpl, str) and tpl.strip())
    if stage == "chat":
        if not tpl or not isinstance(tpl, str) or not tpl.strip():
            errors.append("Missing chat_template (neither chat_template.jinja nor tokenizer_config.json:chat_template found)")
        else:
            for req_marker in ("<|im_start|>", "<|im_end|>"):
                if req_marker not in tpl:
                    errors.append(f"chat_template missing required ChatML delimiter {req_marker!r}")
            if "<|endoftext|>" in tpl:
                errors.append("chat_template contains stale Qwen delimiter '<|endoftext|>'")
            if "<tool_call>" not in tpl or "</tool_call>" not in tpl:
                warnings.append("chat_template does not reference <tool_call>...</tool_call> tags")
            if reasoning_mode == "hybrid":
                for marker in ("<think>", "</think>", "enable_thinking"):
                    if marker not in tpl:
                        errors.append(f"chat_template missing {marker!r} required for reasoning_mode='hybrid'")
            has_gen_tags = "{% generation %}" in tpl and "{% endgeneration %}" in tpl
            checks["has_generation_tags"] = has_gen_tags
            if require_generation_tags and not has_gen_tags:
                errors.append("chat_template missing {% generation %}...{% endgeneration %} tags required for assistant_only_loss")

    # ------------------------------------------------------------------
    # 7. Local safetensors weight presence & BF16 dtype check
    # ------------------------------------------------------------------
    if ckpt_dir is not None:
        sf_files = sorted(ckpt_dir.glob("*.safetensors"))
        if not sf_files:
            errors.append(f"No .safetensors weight files found in {ckpt_dir}")
        else:
            dtypes = _read_safetensors_dtypes(ckpt_dir)
            checks["safetensors_dtypes"] = sorted(dtypes)
            if "F32" in dtypes and not allow_f32_weights:
                errors.append(
                    f"Safetensors weights contain uncast F32 tensors ({sorted(dtypes)}); "
                    "run finalize_inference_ckpt.py to cast to BF16 (17 GiB)"
                )

    # ------------------------------------------------------------------
    # 8. Optional live `transformers` tokenizer + chat_template smoke render
    # ------------------------------------------------------------------
    if ckpt_dir is not None and stage == "chat" and run_live_render:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(str(ckpt_dir), local_files_only=True)
            msgs = [
                {"role": "user", "content": "Say hello in Finnish."},
                {"role": "assistant", "content": "Hei!"},
                {"role": "user", "content": "Now say goodbye."},
            ]
            r_nothink = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            if "<|im_start|>assistant\n" not in r_nothink or "<|im_end|>" not in r_nothink:
                errors.append("Live chat_template render (enable_thinking=False) missing ChatML delimiters")
            if tok.eos_token_id != 4:
                errors.append(f"AutoTokenizer.eos_token_id={tok.eos_token_id!r}, expected 4 (<|im_end|>)")
            if tok.bos_token_id != 1:
                errors.append(f"AutoTokenizer.bos_token_id={tok.bos_token_id!r}, expected 1 (<bos>)")

            if reasoning_mode == "hybrid":
                r_think = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                if "<|im_start|>assistant\n" not in r_think:
                    errors.append("Live chat_template render (enable_thinking=True) missing assistant prompt")
                if r_nothink == r_think:
                    warnings.append(
                        "Live chat_template rendered identically for enable_thinking=True and enable_thinking=False"
                    )
            checks["live_render"] = "PASS"
        except ImportError:
            checks["live_render"] = "SKIPPED (transformers not installed in current env)"
        except Exception as exc:
            errors.append(f"Live AutoTokenizer / chat_template smoke render failed: {exc}")

    return {
        "passed": len(errors) == 0,
        "target": str(ckpt_dir) if ckpt_dir is not None else f"hf://{hf_repo}@{revision}",
        "stage": stage,
        "reasoning_mode": reasoning_mode,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate OpenEuroLLM Prelude 9B checkpoint tokenizer, chat_template, and config metadata."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("checkpoint_dir", nargs="?", type=Path, help="Local checkpoint directory to validate")
    src.add_argument("--hf-repo", help="Hugging Face repo ID (e.g. openeurollm/prelude-base) for remote metadata check")
    parser.add_argument("--revision", default="main", help="HF git revision (default: main)")
    parser.add_argument("--stage", choices=("base", "chat"), default="chat", help="Checkpoint stage standard to assert")
    parser.add_argument(
        "--reasoning-mode",
        choices=("hybrid", "nothink"),
        default="hybrid",
        help="Chat template reasoning expectation (default: hybrid)",
    )
    parser.add_argument(
        "--require-generation-tags",
        action="store_true",
        help="Fail if chat_template lacks {%% generation %%}...{%% endgeneration %%} tags",
    )
    parser.add_argument(
        "--allow-f32-weights",
        action="store_true",
        help="Allow F32 safetensors / config dtype (e.g. raw FSDP2 pre-finalization check)",
    )
    parser.add_argument("--no-live-render", action="store_true", help="Skip live transformers AutoTokenizer render check")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    args = parser.parse_args()

    res = validate_checkpoint(
        ckpt_dir=args.checkpoint_dir,
        stage=args.stage,
        reasoning_mode=args.reasoning_mode,
        require_generation_tags=args.require_generation_tags,
        allow_f32_weights=args.allow_f32_weights,
        run_live_render=not args.no_live_render,
        hf_repo=args.hf_repo,
        revision=args.revision,
    )

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[CHECKPOINT METADATA {status}] target={res['target']} stage={res['stage']} mode={res['reasoning_mode']}")
        for w in res["warnings"]:
            print(f"  WARN:  {w}")
        for e in res["errors"]:
            print(f"  ERROR: {e}")

    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
