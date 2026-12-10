#!/usr/bin/env python3
r"""Comprehensive License, Provenance, Quality & Tool-Use Audit of `Propella-Excellent-SFT`.

Runs deterministically on CPU (zero GPU) over the stratified 62-shard 500M-token sample:
  `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/propella_raw_500m.parquet`
(`106,014` rows, `500.07M` Prelude 256k tokens) paired with the exact full-corpus 62-shard manifest:
  `/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/propella_raw_500m_manifest.json`
(`6,187,716` full-corpus rows, `29.19B` estimated Prelude 256k tokens).

Audits EVERY sub-source (`source` column), overall EN vs. non-EN, and coarse language bucket:
  1. Exact full-corpus & 500M-sample row/token counts & shares.
  2. Complete upstream repo, declared license, teacher model(s), and compliance verdict
     (`CLEAN_PERMISSIVE`, `LLAMA_RESTRICTED`, `PROPRIETARY_TEACHER_OR_UNCLEAR`, `UNSPECIFIED_LICENSE`).
  3. Sub-source `id` prefix census inside `dolci/train`, `opb/train`, `nemotron/*`, `smoltalk2/*`, `orca/*`
     (detecting `wildchat`, `SYNTHETIC-2`, `olmo`, `hardcoded`, `personas`, `tulu`, etc.).
  4. `<think>` prevalence, `<think>` char length (`median/p90/p99/max`), `<think>` token share,
     unclosed `<think>`, empty post-`</think>` answers, `<unused\d+>` tokens.
  5. `Rep24 >= 3` word-24-gram loop rate (separately inside `<think>` and inside final answer).
  6. Alien-script leak rate outside fenced/inline code & URLs:
     - In EN & EU (`de/fr/es/it/pt/...`): CJK/Kana/Hangul, Cyrillic, Arabic, Devanagari, Thai, Hebrew.
     - In JA (`nemotron/multilingual_ja`): Simplified-Chinese-only Hanzi / ZH markers, Cyrillic, Arabic, Hangul.
  7. Code-only zero-prose answer rate, Chinese translator meta-instruction leak rate,
     raw prompt wrapper rate, refusal & epistemic-cutoff rate, and third-party model identity leaks.
  8. Multi-turn (`>= 2` user turns) breakdown by license verdict & sub-source, plus exhaustive
     tool-use schema validation and live rendering test against `qwen3.jinja`.
  9. Deterministic 25-row verbatim spot-check:
     - 5 EN reasoning/code/math
     - 5 EN instruct/chat
     - 5 EU (`de/fr/es/it`)
     - 5 `ja`
     - 5 flagged defect rows (Rep24 loop, Chinese translator meta-note, ZH/Cyrillic leak, refusal/identity, empty/tool defect).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from jinja2 import Environment

# ---------------------------------------------------------------------------
# Compiled patterns (aligned with clean_silo_sft_en.py / audit_and_clean_silo_sft_eu.py)
# ---------------------------------------------------------------------------

RE_UNUSED = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")
RE_LATEX_BLOCK = re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]")

RE_CJK_KANA_HANGUL = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF"
    r"\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F"
    r"\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"
)
RE_HANZI = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
RE_KANA = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
RE_HANGUL = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")
RE_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
RE_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
RE_THAI = re.compile(r"[\u0E00-\u0E7F]")
RE_HEBREW = re.compile(r"[\u0590-\u05FF]")
RE_ALPHA_LETTER = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-žА-яΑ-ω\u3040-\u30FF\u4E00-\u9FFF]")

# Strictly JIS-absent Simplified-Chinese-only Hanzi (never appear in standard Japanese) & ZH-only phrases
RE_SIMPLIFIED_ZH_IN_JA = re.compile(
    r"[这们为个说时过还对从让给虽没应该经么什哪吗呢吧请译题计构发现实际关于图网链欢谢错误检查确认选择标准规则综述骤]"
    r"|(?:我们可以|以下是|请注意|最终答案|综上所述|因此，|但是，|因为|所以|答案是|这是一个|换句话说|首先，|其次，|最后，)"
)

# Chinese translator meta-instruction leaks (e.g., Qwen translator leaving Chinese notes)
RE_ZH_TRANSLATOR_LEAK = re.compile(
    r"(?:翻译|译文|请注意|以下是|用户要求|保持原样|不要翻译|无需翻译|保留原|原始文本|目标语言|"
    r"请将以下|翻译成|翻译为|输出如下|注：|备注：|说明：|代码如下|答案如下|好的，这是|当然，这是)"
)

# Raw prompt wrappers / chat-template bleed
WRAPPER_PATTERNS = re.compile(
    r"(?:Assistant:\s*User:\s*System:|"
    r"\[\{'type':\s*'text'|"
    r'\[\{"type":\s*"text"|'
    r"<\|im_start\|>|<\|im_end\|>|<\|eot_id\|>|<\|start_header_id\|>|<\|end_header_id\|>|"
    r"\[INST\]|\[/INST\]|###\s*Instruction:\s*\n|###\s*Response:\s*\n)"
)

# Refusal & epistemic-denial patterns
RE_HARD_REFUSAL = re.compile(
    r"(?:\bI(?:'m| am)\s+(?:sorry|unable|afraid),?\s+(?:but\s+)?I\s+(?:cannot|can't|am\s+not\s+able|won't)\b|"
    r"\bI\s+(?:cannot|can't)\s+(?:assist|help|fulfill|comply|provide|generate|answer|do)\s+(?:with\s+)?(?:that|this|your\s+request)\b|"
    r"\bAs\s+an\s+AI(?:\s+language\s+model)?,?\s+I\s+(?:cannot|can't|do\s+not|don't|am\s+unable)\b|"
    r"\bI\s+must\s+(?:decline|refuse)\b|"
    r"\bviolates?\s+(?:my|our)\s+(?:safety|ethical|content|usage)\s+(?:guidelines|policies)\b)",
    re.I,
)

RE_EPISTEMIC_CUTOFF = re.compile(
    r"(?:\bknowledge\s+cutoff\b|"
    r"\bas\s+of\s+my\s+(?:last\s+)?(?:knowledge\s+)?(?:update|training|cutoff)\b|"
    r"\bI\s+(?:don't|do\s+not)\s+have\s+access\s+to\s+(?:real-time|live|current|the\s+internet|external|up-to-date)\b|"
    r"\bmy\s+training\s+data\s+(?:only\s+goes|ends|cuts\s+off|is\s+limited)\b|"
    r"\bI\s+(?:cannot|can't)\s+(?:browse|access|search)\s+the\s+(?:internet|web)\b)",
    re.I,
)

# Third-party model identity self-identification in assistant answers
RE_IDENTITY_LEAK = re.compile(
    r"(?:\b(?:I\s+am|I'm|as)\s+(?:OLMo|Qwen|DeepSeek|ChatGPT|Claude|Llama|Nemotron|SmolLM|Mistral|Gemini|GPT-4)\b|"
    r"\b(?:developed|created|trained|built|made)\s+by\s+(?:Allen\s+Institute|AI2|Ai2|Alibaba|OpenAI|Anthropic|Meta\s+AI|DeepSeek|NVIDIA|Hugging\s*Face)\b)",
    re.I,
)

RE_TOOL_CALL_TAG = re.compile(r"<tool_call>[\s\S]*?</tool_call>")
RE_TOOL_RESP_TAG = re.compile(r"<tool_response>[\s\S]*?</tool_response>")
RE_FUNC_CALL_TAG = re.compile(r"<function_calls?>|<call:")
RE_SMOLAGENTS_CODE = re.compile(r"Calling\s+tools:|Thought:[\s\S]{0,400}Code:\s*```py", re.I)

# ---------------------------------------------------------------------------
# Verified Upstream License & Teacher Provenance Registry (ALL 48 sub-sources)
# ---------------------------------------------------------------------------

def _nemotron_entry(split_name: str, is_multilingual: bool) -> dict[str, Any]:
    return {
        "upstream_repo": "nvidia/Nemotron-Post-Training-Dataset-v2 (via openeurollm/Nemotron-Post-Training-Dataset-v2-decontaminated)",
        "declared_license": "CC-BY-4.0 (predominant) + ODC-BY (WildChat subset) + CC-BY-SA-4.0 (StackOverflow subset; per-row license column stripped by Propella!)",
        "teachers": "DeepSeek-R1-0528 (MIT), Qwen2.5-14B/32B-Instruct (Apache-2.0), Qwen3-30B-A3B (Apache-2.0), Qwen3-235B-A22B (Apache-2.0)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": True,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": (
            "No Llama or proprietary OpenAI/Anthropic teachers in Nemotron-v2; however Propella stripped the per-row `license` column so CC-BY-SA-4.0 StackOverflow rows cannot be isolated. "
            + (
                f"Severely degraded machine-translated math/code monoculture ({split_name}) with ~90% EN <think> traces."
                if is_multilingual
                else f"English {split_name} split from Nemotron-v2."
            )
        ),
    }

def _orca_entry(split_name: str) -> dict[str, Any]:
    return {
        "upstream_repo": "microsoft/orca-agentinstruct-1M-v1 (via openeurollm/orca-agentinstruct-1M-v1-decontaminated)",
        "declared_license": "CDLA-Permissive-2.0",
        "teachers": "OpenAI GPT-4 (Azure OpenAI AgentInstruct flows; arXiv:2407.03502)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": f"Microsoft CDLA-Permissive-2.0 wrapper over 100% GPT-4 synthetic agentic-flow generations ({split_name}); conflicts with OpenAI Terms of Use for training competing models.",
    }

PROVENANCE_REGISTRY: dict[str, dict[str, Any]] = {
    # --- Nemotron Post-Training Dataset v2 (9 splits) ---
    "nemotron/multilingual_ja": _nemotron_entry("multilingual_ja", True),
    "nemotron/multilingual_de": _nemotron_entry("multilingual_de", True),
    "nemotron/multilingual_it": _nemotron_entry("multilingual_it", True),
    "nemotron/multilingual_fr": _nemotron_entry("multilingual_fr", True),
    "nemotron/multilingual_es": _nemotron_entry("multilingual_es", True),
    "nemotron/chat": _nemotron_entry("chat", False),
    "nemotron/math": _nemotron_entry("math", False),
    "nemotron/stem": _nemotron_entry("stem", False),
    "nemotron/code": _nemotron_entry("code", False),

    # --- SmolTalk2 (22 splits) ---
    "smoltalk2/OpenThoughts3_1.2M_think": {
        "upstream_repo": "open-thoughts/OpenThoughts3-1.2M (via HuggingFaceTB/smoltalk2)",
        "declared_license": "Apache-2.0",
        "teachers": "QwQ-32B (Apache-2.0)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "Fully permissive Apache-2.0 math/code/science reasoning traces from QwQ-32B (very long traces: ~13.2k mean tok/row).",
    },
    "smoltalk2/OpenThoughts3_1.2M_no_think_no_think": {
        "upstream_repo": "open-thoughts/OpenThoughts3-1.2M (via HuggingFaceTB/smoltalk2, traces stripped)",
        "declared_license": "Apache-2.0",
        "teachers": "QwQ-32B (Apache-2.0)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "OpenThoughts3-1.2M final answers with <think> traces stripped by SmolTalk2.",
    },
    "smoltalk2/smoltalk_smollm3_smol_magpie_ultra_no_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk (smol-magpie-ultra) / argilla/magpie-ultra-v0.1",
        "declared_license": "Llama 3.1 Community License (argilla/magpie-ultra-v0.1 declares `llama3.1`; smoltalk/smoltalk2 YAML license is None)",
        "teachers": "meta-llama/Meta-Llama-3.1-405B-Instruct-FP8 (plus Llama-3.1-8B-Instruct, ArmoRM-Llama3-8B, Llama-Guard-3-8B)",
        "llama_tainted": True,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "LLAMA_RESTRICTED",
        "notes": "DIRECT LLAMA-3.1-405B TAINT: Verified in huggingface/smollm magpie_ultra_v1/pipeline.py. Subject to Meta Llama 3.1 Community License restrictions (700M MAU, 'Built with Llama' attribution, prohibited use for improving non-Llama models).",
    },
    "smoltalk2/smoltalk_multilingual8_Qwen3_32B_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 (prompts translated from Smol-Magpie-Ultra & Smol-Constraints)",
        "declared_license": "Apache-2.0 (SmolTalk2 card for new generations; inherited prompt lineage from Llama-3.1-405B Smol-Magpie-Ultra)",
        "teachers": "Responses: Qwen3-32B (Apache-2.0); Prompts: translated from Smol-Magpie-Ultra (Llama-3.1-405B-Instruct) & Smol-Constraints",
        "llama_tainted": True,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "LLAMA_RESTRICTED",
        "notes": "SECONDARY LLAMA-3.1 PROMPT LINEAGE: SmolTalk2 README explicitly states prompts were translated from Smol-Magpie-Ultra (Llama-3.1-405B-Instruct) and Smol-Constraints using Qwen, then answered with Qwen3-32B.",
    },
    "smoltalk2/smoltalk_multilingual_8languages_lang_5_no_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 (prompts translated from Smol-Magpie-Ultra & Smol-Constraints)",
        "declared_license": "Apache-2.0 / Unspecified on YAML (inherited prompt lineage from Llama-3.1-405B Smol-Magpie-Ultra)",
        "teachers": "Responses: Qwen2.5/Qwen3; Prompts: translated from Smol-Magpie-Ultra (Llama-3.1-405B-Instruct) & Smol-Constraints",
        "llama_tainted": True,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "LLAMA_RESTRICTED",
        "notes": "SECONDARY LLAMA-3.1 PROMPT LINEAGE: Same translated Smol-Magpie-Ultra prompt origin as multilingual8_think, with non-thinking Qwen responses.",
    },
    "smoltalk2/smoltalk_everyday_convs_reasoning_Qwen3_32B_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 from HuggingFaceTB/everyday-conversations-llama3.1-2k",
        "declared_license": "Apache-2.0 (SmolTalk2 card; source prompts generated by Llama-3.1-70B-Instruct)",
        "teachers": "Responses: Qwen3-32B (Apache-2.0); Multi-turn prompts/dialogues: Llama-3.1-70B-Instruct",
        "llama_tainted": True,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "LLAMA_RESTRICTED",
        "notes": "SECONDARY LLAMA-3.1 PROMPT LINEAGE: Multi-turn dialogue prompts originated from HuggingFaceTB/everyday-conversations-llama3.1-2k (Llama-3.1-70B-Instruct).",
    },
    "smoltalk2/LongAlign_64k_Qwen3_32B_yarn_131k_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 from THUDM/LongAlign-10k",
        "declared_license": "Apache-2.0 (SmolTalk2 new responses; upstream THUDM/LongAlign-10k has license=None on HF)",
        "teachers": "Responses: Qwen3-32B (Apache-2.0); Long prompts/instructions: Claude-2.1 (LongAlign-10k, arXiv:2401.18058)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "Responses regenerated with Qwen3-32B (Apache-2.0), but prompts come from THUDM/LongAlign-10k (unspecified HF license, instructions generated by Claude-2.1).",
    },
    "smoltalk2/LongAlign_64k_context_lang_annotated_lang_6_no_think": {
        "upstream_repo": "THUDM/LongAlign-10k (via HuggingFaceTB/smoltalk2)",
        "declared_license": "Unspecified (license=None on HF card for both THUDM/LongAlign-10k and smoltalk2)",
        "teachers": "Anthropic Claude 2.1 (per LongAlign paper arXiv:2401.18058)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "Proprietary Claude-2.1 answers + unspecified dataset license on Hugging Face.",
    },
    "smoltalk2/Mixture_of_Thoughts_science_no_think": {
        "upstream_repo": "open-r1/Mixture-of-Thoughts (science split) <- nvidia/Llama-Nemotron-Post-Training-Dataset",
        "declared_license": "Unspecified on HF (`open-r1/Mixture-of-Thoughts` license=None); parent `Llama-Nemotron-Post-Training-Dataset` is CC-BY-4.0 + Llama-3.1/3.3 Community License notice + CC-BY-SA StackOverflow",
        "teachers": "DeepSeek-R1 (MIT) traces extracted from Llama-Nemotron-Post-Training-Dataset (traces stripped for no_think)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": True,
        "verdict": "UNSPECIFIED_LICENSE",
        "notes": "Open-R1 Mixture-of-Thoughts has license=None on HF and draws its `science` split from `nvidia/Llama-Nemotron-Post-Training-Dataset` (which carries a Llama 3.1/3.3 notice at repo level, though Open-R1 filtered to DeepSeek-R1 answers).",
    },
    "smoltalk2/OpenHermes_2.5_no_think": {
        "upstream_repo": "teknium/OpenHermes-2.5 (via HuggingFaceTB/smoltalk2)",
        "declared_license": "Unspecified (license=None on HF; mixed compilation with lost source pages)",
        "teachers": "Overwhelmingly OpenAI GPT-4 (GPT4-LLM, Airoboros 2.2, GPTeacher, SlimOrca, ChatBot Arena GPT-4 Only, Evol-Instruct, CoT Alpaca GPT-4)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "Unspecified license + predominantly GPT-4 proprietary outputs (author even notes 'I have lost the source page for this dataset, sorry' on CoT Alpaca GPT4).",
    },
    "smoltalk2/multi_turn_reasoning_if_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 (seeded from allenai/tulu-3-sft-personas-instruction-following)",
        "declared_license": "Apache-2.0 (SmolTalk2 card); turn-1 prompt seeds ODC-BY",
        "teachers": "Follow-up turns: Qwen3-235B-A22B (Apache-2.0); All assistant responses: Qwen3-32B (Apache-2.0) [turn-1 prompts originally from Tulu-3 Personas IF]",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "High-value multi-turn reasoning + verifiable IF split; all assistant responses generated by Qwen3-32B under Apache-2.0 (minor caveat: turn-1 prompts inherited from Tulu-3 Personas IF ODC-BY).",
    },
    "smoltalk2/s1k_1.1_think": {
        "upstream_repo": "simplescaling/s1K-1.1 (via HuggingFaceTB/smoltalk2)",
        "declared_license": "MIT",
        "teachers": "DeepSeek-R1 (MIT)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "Clean MIT-licensed hard reasoning set with DeepSeek-R1 traces (695 rows in full corpus).",
    },
    "smoltalk2/smolagents_toolcalling_traces_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 (new SmolLM3 component)",
        "declared_license": "Apache-2.0",
        "teachers": "deepseek-ai/DeepSeek-V3-0324 (MIT)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "Clean Apache-2.0 / DeepSeek-V3-0324 tool-calling traces (1,184 rows in full corpus).",
    },
    "smoltalk2/hermes_function_calling_v1_no_think": {
        "upstream_repo": "NousResearch/hermes-function-calling-v1 (via HuggingFaceTB/smoltalk2)",
        "declared_license": "Apache-2.0",
        "teachers": "Mixed proprietary/unspecified (Glaive Function Calling 5k + NousResearch GPT-4 synthetic pipelines)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "Apache-2.0 repo, but underlying Glaive & Nous synthetic function-calling teacher models are proprietary/undocumented (GPT-4).",
    },
    "smoltalk2/aya_dataset_Qwen3_32B_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 from CohereLabs/aya_dataset",
        "declared_license": "Apache-2.0 (both Aya prompts and SmolTalk2 Qwen3-32B responses)",
        "teachers": "Human-written Aya prompts + Qwen3-32B (Apache-2.0) reasoning responses",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "Clean Apache-2.0, though heavily pruned to just 962 rows (mostly PT/ES/FR; non-Big-5 EU languages stripped).",
    },
    "smoltalk2/tulu_3_sft_personas_instruction_following_no_think": {
        "upstream_repo": "allenai/tulu-3-sft-personas-instruction-following (via HuggingFaceTB/smoltalk2)",
        "declared_license": "ODC-BY",
        "teachers": "OpenAI GPT-4o / GPT-4-turbo (Tulu 3 paper arXiv:2411.15124)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "ODC-BY repo, but responses were generated using proprietary OpenAI GPT-4o / GPT-4.",
    },
    "smoltalk2/smoltalk_smollm3_smol_summarize_no_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk (smol-summarize)",
        "declared_license": "Unspecified on HF (`smoltalk` license=None); generated by Qwen2.5-72B-Instruct (Qwen License, non-Apache 100M MAU cap)",
        "teachers": "Qwen/Qwen2.5-72B-Instruct (verified in huggingface/smollm summarization/pipelines)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "UNSPECIFIED_LICENSE",
        "notes": "Unspecified HF dataset license + Qwen2.5-72B-Instruct carries the custom Qwen License (not Apache-2.0; 100M MAU restriction).",
    },
    "smoltalk2/smoltalk_smollm3_smol_rewrite_no_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk (smol-rewrite)",
        "declared_license": "Unspecified on HF (`smoltalk` license=None); generated by Qwen2.5-72B-Instruct (Qwen License, non-Apache 100M MAU cap)",
        "teachers": "Qwen/Qwen2.5-72B-Instruct (verified in huggingface/smollm rewrite/pipeline/pipeline.py)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "UNSPECIFIED_LICENSE",
        "notes": "Unspecified HF dataset license + Qwen2.5-72B-Instruct custom Qwen License (only 29 rows in full corpus).",
    },
    "smoltalk2/smoltalk_smollm3_explore_instruct_rewriting_no_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk (explore-instruct-rewriting <- Wanfq/Explore-Instruct)",
        "declared_license": "Unspecified on HF (`smoltalk` license=None)",
        "teachers": "OpenAI GPT-3.5-turbo (Explore-Instruct paper arXiv:2310.09168)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "Proprietary GPT-3.5-turbo teacher + unspecified license (only 66 rows in full corpus).",
    },
    "smoltalk2/table_gpt_Qwen3_32B_think": {
        "upstream_repo": "HuggingFaceTB/smoltalk2 from LipengCS/Table-GPT",
        "declared_license": "Apache-2.0 (responses) / MIT (Table-GPT prompts)",
        "teachers": "Qwen3-32B (Apache-2.0)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "Clean MIT/Apache-2.0 table reasoning subset (only 110 rows in full corpus).",
    },
    "smoltalk2/table_gpt_no_think": {
        "upstream_repo": "LipengCS/Table-GPT (via HuggingFaceTB/smoltalk2)",
        "declared_license": "MIT",
        "teachers": "OpenAI GPT-3.5 / GPT-4 (SIGMOD'24 Table-GPT)",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "MIT repo, GPT-3.5/GPT-4 synthetic responses (only 1 row in full corpus).",
    },
    "smoltalk2/xlam_traces_no_think": {
        "upstream_repo": "Salesforce/xlam-function-calling-60k (via HuggingFaceTB/smoltalk2)",
        "declared_license": "CC-BY-4.0 (gated on HF)",
        "teachers": "DeepSeek-V2-Chat (DeepSeek Model License) + Mixtral (Apache-2.0)",
        "llama_tainted": False,
        "proprietary_teacher": False,
        "copyleft_risk": False,
        "verdict": "CLEAN_PERMISSIVE",
        "notes": "CC-BY-4.0 open-model tool traces (only 3 rows in full corpus).",
    },

    # --- Dolci Instruct SFT ---
    "dolci/train": {
        "upstream_repo": "allenai/Dolci-Instruct-SFT (via openeurollm/Dolci-Instruct-SFT-decontaminated)",
        "declared_license": "ODC-BY (wrapper over mixed ODC-BY / Apache-2.0 / MIT sub-sources; Ai2 Responsible Use Guidelines)",
        "teachers": "MIXED: OpenAI GPT-4.1 (302k WildChat upgraded!), OpenAI GPT-4o/GPT-4 (Tulu-3 Personas, Evol-CodeAlpaca, Azure API), QwQ-32B (OpenThoughts3), human/crowd (FLAN v2, OASST1, Aya), OLMo-3 hardcoded identity",
        "llama_tainted": False,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "ODC-BY wrapper, but explicitly includes 302k WildChat responses upgraded by OpenAI GPT-4.1 plus GPT-4o Tulu-3 Personas and GPT-4 Evol-CodeAlpaca; Propella dropped Dolci's `source_dataset` column (exact id-prefix breakdown audited below).",
    },

    # --- Open PerfectBlend ---
    "opb/train": {
        "upstream_repo": "mlabonne/open-perfectblend (via openeurollm/open-perfectblend-decontaminated)",
        "declared_license": "Apache-2.0 (wrapper over 8 MIT/Apache-2.0 repos: MetaMathQA, UltraInteract_sft, ultrachat_200k, orca-math-200k, ultrafeedback_binarized, evol-codealpaca-v1, AutoIF-61k, lmsys-arena-55k)",
        "teachers": "Predominantly PROPRIETARY OpenAI GPT-4 / GPT-4-Turbo / GPT-3.5-Turbo + Claude/Gemini (LMSYS Arena) + residual Llama-2 (UltraFeedback & LMSYS Arena)",
        "llama_tainted": True,
        "proprietary_teacher": True,
        "copyleft_risk": False,
        "verdict": "PROPRIETARY_TEACHER_OR_UNCLEAR",
        "notes": "Apache-2.0 wrapper masking almost 100% proprietary OpenAI (GPT-4-Turbo in orca-math, GPT-4 in evol-codealpaca/UltraInteract, GPT-3.5 in MetaMathQA/UltraChat) plus Claude/Gemini/Llama-2 in LMSYS Arena & UltraFeedback.",
    },

    # --- Orca AgentInstruct 1M v1 (15 splits) ---
    "orca/open_domain_qa": _orca_entry("open_domain_qa"),
    "orca/follow_up": _orca_entry("follow_up"),
    "orca/code_": _orca_entry("code_"),
    "orca/mcq": _orca_entry("mcq"),
    "orca/creative_content": _orca_entry("creative_content"),
    "orca/text_extraction": _orca_entry("text_extraction"),
    "orca/rc": _orca_entry("rc"),
    "orca/rag": _orca_entry("rag"),
    "orca/text_modification": _orca_entry("text_modification"),
    "orca/fs_cot_flow": _orca_entry("fs_cot_flow"),
    "orca/struct2text_flow": _orca_entry("struct2text_flow"),
    "orca/brain_teaser": _orca_entry("brain_teaser"),
    "orca/fermi": _orca_entry("fermi"),
    "orca/text_classification": _orca_entry("text_classification"),
    "orca/analytical_reasoning": _orca_entry("analytical_reasoning"),
}

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def has_rep_ngram(text: str, n: int = 24, min_count: int = 3) -> bool:
    if not text:
        return False
    words = text.split()
    total = len(words)
    if total < n * min_count:
        return False
    counts: dict[tuple[str, ...], int] = {}
    limit = total - n + 1
    for i in range(limit):
        gram = tuple(words[i : i + n])
        c = counts.get(gram, 0) + 1
        if c >= min_count:
            return True
        counts[gram] = c
    return False


def strip_code_and_urls(text: str) -> str:
    text = RE_FENCED_CODE.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    return text


def split_think_answer(content: str) -> tuple[bool, bool, str, str]:
    """Return `(has_think_tag, is_closed, think_text, answer_text)`."""
    has_open = "<think>" in content
    has_close = "</think>" in content
    if not has_open and not has_close:
        return False, True, "", content
    if has_close:
        pre, post = content.split("</think>", 1)
        thought = pre.rsplit("<think>", 1)[-1] if "<think>" in pre else pre
        return True, True, thought.strip(), post.strip()
    # Unclosed <think>
    thought = content.split("<think>", 1)[-1]
    return True, False, thought.strip(), ""


def is_code_only_answer(answer_text: str) -> bool:
    """True when answer has fenced code or math and < 15 prose letters outside code/URLs/LaTeX."""
    if not answer_text or not answer_text.strip():
        return False
    has_code = "```" in answer_text
    prose = RE_FENCED_CODE.sub(" ", answer_text)
    prose = RE_INLINE_CODE.sub(" ", prose)
    prose = RE_URL.sub(" ", prose)
    prose = RE_LATEX_BLOCK.sub(" ", prose)
    letters = RE_ALPHA_LETTER.findall(prose)
    return has_code and len(letters) < 15


def classify_dolci_id_prefix(rid: str) -> str:
    """Extract informative upstream bucket from Dolci row ID."""
    if not rid:
        return "empty"
    s = rid.strip()
    low = s.lower()
    if "synthetic-2" in low or "synthetic_2" in low:
        return "SYNTHETIC-2"
    if "personahub" in low:
        return "personahub"
    if "olmo" in low or "hardcoded" in low or "identity" in low:
        if "toolu" in low or "tool" in low:
            return "olmo-toolu"
        if "hardcoded" in low or "identity" in low:
            return "olmo_hardcoded_identity"
        return "other_olmo_id"
    if "wildchat" in low:
        return "wildchat (GPT-4.1 upgraded)"
    if "wildguard" in low:
        return "wildguardmix"
    if "wildjailbreak" in low:
        return "wildjailbreak"
    if "openthoughts" in low:
        return "OpenThoughts3"
    if "personas_math" in low or "persona_math" in low:
        return "tulu3_personas_math"
    if "personas_gsm" in low or "math_grade" in low or "gsm8k" in low:
        return "tulu3_personas_gsm"
    if "personas_code" in low or "persona_code" in low or "python" in low:
        return "python_or_personas_code"
    if "personas_algebra" in low:
        return "tulu3_personas_algebra"
    if "precise_if" in low or "personas_if" in low or "instruction_following" in low:
        return "dolci_precise_if"
    if "puzzle" in low or "_diff" in low:
        return "logic_puzzles_or_diff"
    if "flan" in low:
        return "flan_v2"
    if "aya" in low:
        return "aya"
    if "table" in low:
        return "table_gpt"
    if "coconot" in low:
        return "coconot"
    if "oasst" in low:
        return "oasst1"
    if "sciriff" in low:
        return "sciriff"
    if "evol" in low or "codealpaca" in low:
        return "evol_codealpaca"
    # Otherwise take first token before _ or / or :
    m = re.match(r"([A-Za-z0-9\-]+(?:_[A-Za-z0-9\-]+)?)", s)
    if m:
        tok = m.group(1)
        if re.fullmatch(r"[0-9a-f]{16,64}", tok.lower()):
            return "sha256_or_hex_hash"
        return f"other:{tok[:32]}"
    return "other"


def percentiles(vals: list[int]) -> dict[str, int | float]:
    if not vals:
        return {"count": 0, "min": 0, "median": 0, "p90": 0, "p99": 0, "max": 0, "mean": 0.0}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "min": s[0],
        "median": s[n // 2],
        "p90": s[min(n - 1, int(0.90 * n))],
        "p99": s[min(n - 1, int(0.99 * n))],
        "max": s[-1],
        "mean": round(sum(s) / n, 1),
    }


def make_empty_bucket() -> dict[str, Any]:
    return {
        "rows": 0,
        "tokens": 0,
        "est_think_tokens": 0,
        "has_think_rows": 0,
        "unclosed_think_rows": 0,
        "empty_post_think_rows": 0,
        "empty_answer_rows": 0,
        "unused_token_rows": 0,
        "rep24_think_rows": 0,
        "rep24_answer_rows": 0,
        "rep24_any_rows": 0,
        "alien_cjk_rows": 0,
        "alien_cjk_answer_rows": 0,
        "alien_cjk_think_rows": 0,
        "alien_cyrillic_rows": 0,
        "alien_arabic_rows": 0,
        "alien_other_script_rows": 0,
        "alien_any_rows": 0,
        "alien_answer_any_rows": 0,
        "ja_simplified_zh_rows": 0,
        "ja_full_zh_flip_rows": 0,
        "code_only_zero_prose_rows": 0,
        "zh_translator_meta_leak_rows": 0,
        "raw_prompt_wrapper_rows": 0,
        "hard_refusal_rows": 0,
        "epistemic_cutoff_rows": 0,
        "refusal_or_cutoff_rows": 0,
        "identity_leak_rows": 0,
        "multi_turn_rows": 0,
        "multi_turn_tokens": 0,
        "system_msg_rows": 0,
        "tools_non_null_rows": 0,
        "role_tool_rows": 0,
        "tool_call_xml_rows": 0,
        "tool_resp_xml_rows": 0,
        "func_call_other_rows": 0,
        "smolagents_code_tool_rows": 0,
        "any_quality_defect_rows": 0,
        "any_quality_defect_tokens": 0,
        "think_chars": [],
        "answer_chars": [],
    }


def merge_bucket(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, list):
            dst[k].extend(v)
        else:
            dst[k] += v


# ---------------------------------------------------------------------------
# Worker: audit a slice of rows in parallel
# ---------------------------------------------------------------------------

# Global shared columns for Linux fork COW parallel slicing across single-row-group parquet files
_SHARED_IDS: list[Any] = []
_SHARED_SOURCES: list[Any] = []
_SHARED_LANGS: list[Any] = []
_SHARED_TOOLS: list[Any] = []
_SHARED_NTOKS: list[Any] = []
_SHARED_MSGS: list[Any] = []


def _audit_chunk(args: tuple[int, int, int]) -> dict[str, Any]:
    chunk_idx, row_start, row_end = args

    per_src: dict[str, dict[str, Any]] = defaultdict(make_empty_bucket)
    per_lang: dict[str, dict[str, Any]] = defaultdict(make_empty_bucket)
    en_vs_non_en: dict[str, dict[str, Any]] = {
        "en_sources": make_empty_bucket(),
        "non_en_sources": make_empty_bucket(),
    }

    dolci_id_prefixes: Counter[str] = Counter()
    opb_id_prefixes: Counter[str] = Counter()
    identity_matches: Counter[str] = Counter()
    tool_rows_for_jinja: list[dict[str, Any]] = []

    # Candidate pools for 25-row verbatim spot-check (keep bounded per chunk)
    spot_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    MAX_PER_POOL_CHUNK = 8

    NON_EN_SOURCES = {
        "nemotron/multilingual_ja",
        "nemotron/multilingual_de",
        "nemotron/multilingual_it",
        "nemotron/multilingual_fr",
        "nemotron/multilingual_es",
        "smoltalk2/smoltalk_multilingual8_Qwen3_32B_think",
        "smoltalk2/smoltalk_multilingual_8languages_lang_5_no_think",
        "smoltalk2/aya_dataset_Qwen3_32B_think",
    }

    EN_REASONING_SRCS = {
        "smoltalk2/OpenThoughts3_1.2M_think",
        "nemotron/math",
        "nemotron/code",
        "nemotron/stem",
        "smoltalk2/s1k_1.1_think",
        "smoltalk2/OpenThoughts3_1.2M_no_think_no_think",
    }
    EN_CHAT_SRCS = {
        "dolci/train",
        "opb/train",
        "nemotron/chat",
        "smoltalk2/smoltalk_smollm3_smol_magpie_ultra_no_think",
        "orca/open_domain_qa",
        "orca/follow_up",
        "orca/creative_content",
    }
    EU_SRCS = {
        "nemotron/multilingual_de",
        "nemotron/multilingual_fr",
        "nemotron/multilingual_es",
        "nemotron/multilingual_it",
        "smoltalk2/smoltalk_multilingual8_Qwen3_32B_think",
    }

    def compact_sample(rid: str, src: str, lang: str, ntok: int, tools_s: str | None, msgs: list[dict[str, Any]], flags: list[str]) -> dict[str, Any]:
        # Keep representative verbatim excerpts (up to 700 chars per turn, max 4 turns)
        turns = []
        for m in msgs[:4]:
            c = m.get("content") or ""
            if len(c) > 900:
                c = c[:600] + "\n...[TRUNCATED]...\n" + c[-250:]
            turns.append({"role": m.get("role", ""), "content": c})
        return {
            "id": rid,
            "source": src,
            "inferred_lang": lang,
            "n_tokens": ntok,
            "has_tools": tools_s is not None and len(tools_s) > 0,
            "num_turns": len(msgs),
            "flags": flags,
            "messages_excerpt": turns,
        }

    for idx_row in range(row_start, row_end):
        rid = _SHARED_IDS[idx_row]
        src = _SHARED_SOURCES[idx_row]
        lg = _SHARED_LANGS[idx_row]
        tls = _SHARED_TOOLS[idx_row]
        ntok = _SHARED_NTOKS[idx_row]
        msgs = _SHARED_MSGS[idx_row]
        if True:
            src = str(src or "unknown")
            lg = str(lg or "en_or_other")
            ntok = int(ntok or 0)
            msgs = msgs or []
            is_ja = (src == "nemotron/multilingual_ja" or lg == "ja")
            is_non_en_src = src in NON_EN_SOURCES

            if src == "dolci/train":
                dolci_id_prefixes[classify_dolci_id_prefix(str(rid or ""))] += 1
            elif src == "opb/train":
                s_id = str(rid or "")
                if re.fullmatch(r"[0-9a-f]{32,64}", s_id.lower()):
                    opb_id_prefixes["sha256_or_hex_hash"] += 1
                else:
                    opb_id_prefixes[s_id.split("_")[0][:24]] += 1

            # Turn & role analysis
            user_turns = 0
            has_sys = False
            has_role_tool = False
            all_asst_contents: list[str] = []
            full_all_txt_parts: list[str] = []
            for m in msgs:
                r = m.get("role") or ""
                c = m.get("content") or ""
                full_all_txt_parts.append(c)
                if r == "user":
                    user_turns += 1
                elif r == "system":
                    has_sys = True
                elif r == "tool":
                    has_role_tool = True
                elif r == "assistant":
                    all_asst_contents.append(c)

            last_asst = all_asst_contents[-1] if all_asst_contents else ""
            full_all_txt = "\n".join(full_all_txt_parts)
            total_chars = max(1, len(full_all_txt))

            # Analyze <think> across ALL assistant turns (and specifically last turn)
            has_think_any = False
            unclosed_think = False
            empty_post_think = False
            total_think_chars = 0
            total_ans_chars = 0
            all_thinks: list[str] = []
            all_answers: list[str] = []

            for ac in all_asst_contents:
                ht, closed, thk, ans = split_think_answer(ac)
                if ht:
                    has_think_any = True
                    if not closed:
                        unclosed_think = True
                    if closed and len(ans) == 0:
                        empty_post_think = True
                    total_think_chars += len(thk)
                    all_thinks.append(thk)
                total_ans_chars += len(ans)
                all_answers.append(ans)

            last_ht, last_closed, last_thk, last_ans = split_think_answer(last_asst)
            empty_answer = (len(last_ans) == 0)
            # Estimate tokens inside <think> proportionally by char ratio
            est_think_tok = int(round(ntok * (total_think_chars / total_chars))) if total_think_chars > 0 else 0

            # Unused tokens
            has_unused = bool(RE_UNUSED.search(full_all_txt))

            # Rep24 >= 3 inside <think> and inside answer
            joined_think = "\n".join(all_thinks)
            joined_ans = "\n".join(all_answers)
            rep24_thk = has_rep_ngram(joined_think, 24, 3) if joined_think else False
            rep24_ans = has_rep_ngram(joined_ans, 24, 3) if joined_ans else False
            rep24_any = rep24_thk or rep24_ans

            # Strip code/URLs from assistant answers (and think if EN/EU) for script leak checks
            ans_prose = strip_code_and_urls(joined_ans)
            thk_prose = strip_code_and_urls(joined_think) if joined_think else ""
            asst_prose = ans_prose + "\n" + thk_prose

            alien_cjk = False
            alien_cjk_ans = False
            alien_cjk_thk = False
            alien_cyr = False
            alien_arb = False
            alien_other = False
            alien_ans_any = False
            ja_simp_zh = False
            ja_full_zh_flip = False

            if is_ja:
                # For Japanese: CJK/Kana are expected; flag strictly JIS-absent Simplified-ZH leakage, full ZH flip, Cyrillic, Arabic, Hangul, Devanagari
                hanzi_cnt = len(RE_HANZI.findall(ans_prose))
                kana_cnt = len(RE_KANA.findall(ans_prose))
                if RE_SIMPLIFIED_ZH_IN_JA.search(ans_prose):
                    ja_simp_zh = True
                if hanzi_cnt >= 30 and kana_cnt <= 2:
                    ja_full_zh_flip = True
                    ja_simp_zh = True
                alien_cyr = bool(RE_CYRILLIC.search(ans_prose))
                alien_arb = bool(RE_ARABIC.search(ans_prose))
                alien_other = bool(RE_HANGUL.search(ans_prose) or RE_DEVANAGARI.search(ans_prose) or RE_THAI.search(ans_prose))
                alien_ans_any = ja_simp_zh or alien_cyr or alien_arb or alien_other
                alien_any = alien_ans_any
            else:
                # For EN & EU (`de/fr/es/it/pt/...`) and general sources:
                alien_cjk_ans = bool(RE_CJK_KANA_HANGUL.search(ans_prose))
                alien_cjk_thk = bool(thk_prose and RE_CJK_KANA_HANGUL.search(thk_prose))
                alien_cjk = alien_cjk_ans or alien_cjk_thk
                alien_cyr_ans = bool(RE_CYRILLIC.search(ans_prose))
                alien_cyr_thk = bool(thk_prose and RE_CYRILLIC.search(thk_prose))
                alien_cyr = alien_cyr_ans or alien_cyr_thk
                alien_arb = bool(RE_ARABIC.search(ans_prose))
                alien_other = bool(RE_DEVANAGARI.search(ans_prose) or RE_THAI.search(ans_prose) or RE_HEBREW.search(ans_prose))
                alien_ans_any = alien_cjk_ans or alien_cyr_ans or alien_arb or alien_other
                alien_any = alien_cjk or alien_cyr or alien_arb or alien_other

            # Code-only zero-prose answer
            code_only = is_code_only_answer(last_ans)

            # Chinese translator meta-instruction leak
            zh_meta = bool(RE_ZH_TRANSLATOR_LEAK.search(ans_prose))

            # Raw prompt wrapper
            raw_wrap = bool(WRAPPER_PATTERNS.search(full_all_txt))

            # Refusal & epistemic denial
            hard_ref = bool(RE_HARD_REFUSAL.search(joined_ans))
            epi_cut = bool(RE_EPISTEMIC_CUTOFF.search(joined_ans))
            ref_any = hard_ref or epi_cut

            # Third-party identity leak
            id_m = RE_IDENTITY_LEAK.search(joined_ans)
            has_id_leak = bool(id_m)
            if id_m:
                identity_matches[id_m.group(0).lower()[:40]] += 1

            # Multi-turn & Tool-use markers
            is_multi = (user_turns >= 2)
            has_tools_col = (tls is not None and str(tls).strip() != "" and str(tls).strip().lower() != "null")
            has_tc_xml = bool(RE_TOOL_CALL_TAG.search(full_all_txt))
            has_tr_xml = bool(RE_TOOL_RESP_TAG.search(full_all_txt))
            has_fc_other = bool(RE_FUNC_CALL_TAG.search(full_all_txt))
            has_smol_code = bool(RE_SMOLAGENTS_CODE.search(full_all_txt))

            if has_tools_col or has_role_tool or has_tc_xml or src in (
                "smoltalk2/smolagents_toolcalling_traces_think",
                "smoltalk2/hermes_function_calling_v1_no_think",
                "smoltalk2/xlam_traces_no_think",
            ):
                if len(tool_rows_for_jinja) < 300:
                    tool_rows_for_jinja.append({
                        "id": str(rid or ""),
                        "source": src,
                        "tools": tls,
                        "messages": msgs,
                    })

            # Quality defect union (for Clean+HighQuality vs Quality-Defective accounting)
            # Defect = unclosed think OR empty answer OR unused token OR Rep24>=3 OR alien script leak
            #          OR Chinese translator meta leak OR raw prompt wrapper OR code-only zero-prose in multilingual MT
            is_quality_defect = (
                unclosed_think
                or empty_answer
                or empty_post_think
                or has_unused
                or rep24_any
                or alien_any
                or zh_meta
                or raw_wrap
                or (code_only and src.startswith("nemotron/multilingual_"))
            )

            # Update buckets
            targets = [
                per_src[src],
                per_lang[lg],
                en_vs_non_en["non_en_sources" if is_non_en_src else "en_sources"],
            ]
            for b in targets:
                b["rows"] += 1
                b["tokens"] += ntok
                b["est_think_tokens"] += est_think_tok
                if has_think_any:
                    b["has_think_rows"] += 1
                    b["think_chars"].append(total_think_chars)
                if unclosed_think:
                    b["unclosed_think_rows"] += 1
                if empty_post_think:
                    b["empty_post_think_rows"] += 1
                if empty_answer:
                    b["empty_answer_rows"] += 1
                if has_unused:
                    b["unused_token_rows"] += 1
                if rep24_thk:
                    b["rep24_think_rows"] += 1
                if rep24_ans:
                    b["rep24_answer_rows"] += 1
                if rep24_any:
                    b["rep24_any_rows"] += 1
                if alien_cjk:
                    b["alien_cjk_rows"] += 1
                if alien_cjk_ans:
                    b["alien_cjk_answer_rows"] += 1
                if alien_cjk_thk:
                    b["alien_cjk_think_rows"] += 1
                if alien_cyr:
                    b["alien_cyrillic_rows"] += 1
                if alien_arb:
                    b["alien_arabic_rows"] += 1
                if alien_other:
                    b["alien_other_script_rows"] += 1
                if alien_any:
                    b["alien_any_rows"] += 1
                if alien_ans_any:
                    b["alien_answer_any_rows"] += 1
                if ja_simp_zh:
                    b["ja_simplified_zh_rows"] += 1
                if ja_full_zh_flip:
                    b["ja_full_zh_flip_rows"] += 1
                if code_only:
                    b["code_only_zero_prose_rows"] += 1
                if zh_meta:
                    b["zh_translator_meta_leak_rows"] += 1
                if raw_wrap:
                    b["raw_prompt_wrapper_rows"] += 1
                if hard_ref:
                    b["hard_refusal_rows"] += 1
                if epi_cut:
                    b["epistemic_cutoff_rows"] += 1
                if ref_any:
                    b["refusal_or_cutoff_rows"] += 1
                if has_id_leak:
                    b["identity_leak_rows"] += 1
                if is_multi:
                    b["multi_turn_rows"] += 1
                    b["multi_turn_tokens"] += ntok
                if has_sys:
                    b["system_msg_rows"] += 1
                if has_tools_col:
                    b["tools_non_null_rows"] += 1
                if has_role_tool:
                    b["role_tool_rows"] += 1
                if has_tc_xml:
                    b["tool_call_xml_rows"] += 1
                if has_tr_xml:
                    b["tool_resp_xml_rows"] += 1
                if has_fc_other:
                    b["func_call_other_rows"] += 1
                if has_smol_code:
                    b["smolagents_code_tool_rows"] += 1
                if is_quality_defect:
                    b["any_quality_defect_rows"] += 1
                    b["any_quality_defect_tokens"] += ntok
                b["answer_chars"].append(len(last_ans))

            # Collect spot-check candidates deterministically
            flags: list[str] = []
            if rep24_thk:
                flags.append("rep24_think")
            if rep24_ans:
                flags.append("rep24_answer")
            if zh_meta:
                flags.append("zh_translator_meta_leak")
            if ja_full_zh_flip:
                flags.append("ja_full_zh_flip")
            elif ja_simp_zh:
                flags.append("ja_simplified_zh_leak")
            if alien_cjk:
                flags.append("alien_cjk_leak")
            if alien_cyr:
                flags.append("alien_cyrillic_leak")
            if code_only:
                flags.append("code_only_zero_prose")
            if raw_wrap:
                flags.append("raw_prompt_wrapper")
            if hard_ref:
                flags.append("hard_refusal")
            if epi_cut:
                flags.append("epistemic_cutoff")
            if has_id_leak:
                flags.append("identity_leak")
            if empty_answer or empty_post_think:
                flags.append("empty_answer")

            if src in EN_REASONING_SRCS and len(spot_pools[f"en_reason:{src}"]) < 3:
                spot_pools[f"en_reason:{src}"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if src in EN_CHAT_SRCS and len(spot_pools[f"en_chat:{src}"]) < 3:
                spot_pools[f"en_chat:{src}"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if src in EU_SRCS and len(spot_pools[f"eu:{src}"]) < 3:
                spot_pools[f"eu:{src}"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if is_ja and len(spot_pools["ja:all"]) < MAX_PER_POOL_CHUNK:
                spot_pools["ja:all"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if rep24_any and len(spot_pools["defect:rep24"]) < 4:
                spot_pools["defect:rep24"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if zh_meta and not is_ja and len(spot_pools["defect:zh_meta"]) < 4:
                spot_pools["defect:zh_meta"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if (ja_full_zh_flip or (alien_cyr and is_non_en_src)) and len(spot_pools["defect:script_leak"]) < 4:
                spot_pools["defect:script_leak"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if (has_id_leak or hard_ref) and len(spot_pools["defect:refusal_or_id"]) < 4:
                spot_pools["defect:refusal_or_id"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))
            if (empty_answer or empty_post_think or raw_wrap) and len(spot_pools["defect:structural"]) < 4:
                spot_pools["defect:structural"].append(compact_sample(str(rid or ""), src, lg, ntok, tls, msgs, flags))

    return {
        "chunk_idx": chunk_idx,
        "per_src": dict(per_src),
        "per_lang": dict(per_lang),
        "en_vs_non_en": en_vs_non_en,
        "dolci_id_prefixes": dict(dolci_id_prefixes),
        "opb_id_prefixes": dict(opb_id_prefixes),
        "identity_matches": dict(identity_matches),
        "tool_rows_for_jinja": tool_rows_for_jinja,
        "spot_pools": dict(spot_pools),
    }


def finalize_bucket(b: dict[str, Any], total_tokens_global: int) -> dict[str, Any]:
    r = max(1, b["rows"])
    t = max(1, b["tokens"])
    pct = lambda x: round(100.0 * x / r, 3)
    return {
        "rows": b["rows"],
        "tokens": b["tokens"],
        "token_share_pct": round(100.0 * b["tokens"] / max(1, total_tokens_global), 4),
        "mean_tokens_per_row": round(b["tokens"] / r, 1),
        "est_think_tokens": b["est_think_tokens"],
        "est_think_token_share_pct": round(100.0 * b["est_think_tokens"] / t, 2),
        "has_think_rows": b["has_think_rows"],
        "has_think_pct": pct(b["has_think_rows"]),
        "think_chars": percentiles(b["think_chars"]),
        "answer_chars": percentiles(b["answer_chars"]),
        "unclosed_think_rows": b["unclosed_think_rows"],
        "unclosed_think_pct": pct(b["unclosed_think_rows"]),
        "empty_post_think_rows": b["empty_post_think_rows"],
        "empty_post_think_pct": pct(b["empty_post_think_rows"]),
        "empty_answer_rows": b["empty_answer_rows"],
        "empty_answer_pct": pct(b["empty_answer_rows"]),
        "unused_token_rows": b["unused_token_rows"],
        "unused_token_pct": pct(b["unused_token_rows"]),
        "rep24_think_rows": b["rep24_think_rows"],
        "rep24_think_pct": pct(b["rep24_think_rows"]),
        "rep24_answer_rows": b["rep24_answer_rows"],
        "rep24_answer_pct": pct(b["rep24_answer_rows"]),
        "rep24_any_rows": b["rep24_any_rows"],
        "rep24_any_pct": pct(b["rep24_any_rows"]),
        "alien_cjk_rows": b["alien_cjk_rows"],
        "alien_cjk_pct": pct(b["alien_cjk_rows"]),
        "alien_cjk_answer_rows": b["alien_cjk_answer_rows"],
        "alien_cjk_answer_pct": pct(b["alien_cjk_answer_rows"]),
        "alien_cjk_think_rows": b["alien_cjk_think_rows"],
        "alien_cjk_think_pct": pct(b["alien_cjk_think_rows"]),
        "alien_cyrillic_rows": b["alien_cyrillic_rows"],
        "alien_cyrillic_pct": pct(b["alien_cyrillic_rows"]),
        "alien_arabic_rows": b["alien_arabic_rows"],
        "alien_arabic_pct": pct(b["alien_arabic_rows"]),
        "alien_other_script_rows": b["alien_other_script_rows"],
        "alien_other_script_pct": pct(b["alien_other_script_rows"]),
        "alien_any_rows": b["alien_any_rows"],
        "alien_any_pct": pct(b["alien_any_rows"]),
        "alien_answer_any_rows": b["alien_answer_any_rows"],
        "alien_answer_any_pct": pct(b["alien_answer_any_rows"]),
        "ja_simplified_zh_rows": b["ja_simplified_zh_rows"],
        "ja_simplified_zh_pct": pct(b["ja_simplified_zh_rows"]),
        "ja_full_zh_flip_rows": b["ja_full_zh_flip_rows"],
        "ja_full_zh_flip_pct": pct(b["ja_full_zh_flip_rows"]),
        "code_only_zero_prose_rows": b["code_only_zero_prose_rows"],
        "code_only_zero_prose_pct": pct(b["code_only_zero_prose_rows"]),
        "zh_translator_meta_leak_rows": b["zh_translator_meta_leak_rows"],
        "zh_translator_meta_leak_pct": pct(b["zh_translator_meta_leak_rows"]),
        "raw_prompt_wrapper_rows": b["raw_prompt_wrapper_rows"],
        "raw_prompt_wrapper_pct": pct(b["raw_prompt_wrapper_rows"]),
        "hard_refusal_rows": b["hard_refusal_rows"],
        "hard_refusal_pct": pct(b["hard_refusal_rows"]),
        "epistemic_cutoff_rows": b["epistemic_cutoff_rows"],
        "epistemic_cutoff_pct": pct(b["epistemic_cutoff_rows"]),
        "refusal_or_cutoff_rows": b["refusal_or_cutoff_rows"],
        "refusal_or_cutoff_pct": pct(b["refusal_or_cutoff_rows"]),
        "identity_leak_rows": b["identity_leak_rows"],
        "identity_leak_pct": pct(b["identity_leak_rows"]),
        "multi_turn_rows": b["multi_turn_rows"],
        "multi_turn_pct": pct(b["multi_turn_rows"]),
        "multi_turn_tokens": b["multi_turn_tokens"],
        "system_msg_rows": b["system_msg_rows"],
        "system_msg_pct": pct(b["system_msg_rows"]),
        "tools_non_null_rows": b["tools_non_null_rows"],
        "role_tool_rows": b["role_tool_rows"],
        "tool_call_xml_rows": b["tool_call_xml_rows"],
        "tool_resp_xml_rows": b["tool_resp_xml_rows"],
        "func_call_other_rows": b["func_call_other_rows"],
        "smolagents_code_tool_rows": b["smolagents_code_tool_rows"],
        "any_quality_defect_rows": b["any_quality_defect_rows"],
        "any_quality_defect_pct": pct(b["any_quality_defect_rows"]),
        "any_quality_defect_tokens": b["any_quality_defect_tokens"],
        "any_quality_defect_token_pct": round(100.0 * b["any_quality_defect_tokens"] / t, 2),
    }


def audit_tool_rows_with_qwen3_jinja(tool_rows: list[dict[str, Any]], template_path: Path) -> dict[str, Any]:
    """Validate `tools` JSON schema and live rendering against `qwen3.jinja`."""
    res: dict[str, Any] = {
        "template_path": str(template_path),
        "template_exists": template_path.exists(),
        "rows_tested": len(tool_rows),
        "by_source": {},
    }
    tmpl = None
    if template_path.exists():
        env = Environment()
        # Register `tojson` filter (standard in HF Jinja2 templates)
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        tmpl_src = template_path.read_text(encoding="utf-8")
        # Strip HF-specific `{%- generation %}` / `{%- endgeneration %}` tags for standard Jinja2 dry-run
        tmpl_src_clean = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tmpl_src)
        tmpl = env.from_string(tmpl_src_clean)

    by_src: dict[str, Counter[str]] = defaultdict(Counter)
    sample_formats: dict[str, dict[str, Any]] = {}

    for row in tool_rows:
        src = row["source"]
        tls = row["tools"]
        msgs = row["messages"]
        c = by_src[src]
        c["tested"] += 1

        parsed_tools = None
        if tls is not None and str(tls).strip() != "" and str(tls).strip().lower() != "null":
            c["has_tools_col"] += 1
            try:
                parsed_tools = json.loads(tls)
                if isinstance(parsed_tools, list):
                    c["tools_json_valid_list"] += 1
                    if parsed_tools and isinstance(parsed_tools[0], dict):
                        keys = set(parsed_tools[0].keys())
                        if "type" in keys and "function" in keys:
                            c["schema_openai_function_wrapper"] += 1
                        elif "name" in keys and "parameters" in keys:
                            c["schema_flat_name_params"] += 1
                        else:
                            c["schema_other_dict"] += 1
                else:
                    c["tools_json_non_list"] += 1
            except Exception:
                c["tools_json_parse_error"] += 1

        roles = [m.get("role", "") for m in msgs]
        if "tool" in roles:
            c["has_role_tool"] += 1
        joined = "\n".join(m.get("content") or "" for m in msgs)
        if "<tool_call>" in joined:
            c["has_tool_call_xml"] += 1
        if "<tool_response>" in joined:
            c["has_tool_response_xml"] += 1
        if "<tools>" in joined:
            c["already_embeds_tools_in_system_or_msg"] += 1
        if RE_SMOLAGENTS_CODE.search(joined):
            c["uses_smolagents_python_code_format"] += 1

        if tmpl is not None:
            try:
                rendered = tmpl.render(
                    messages=msgs,
                    tools=parsed_tools,
                    thinking_instruction=None,
                    add_generation_prompt=False,
                )
                c["qwen3_render_ok"] += 1
                # qwen3.jinja itself emits `<tools>` twice in its boilerplate ("within <tools></tools> XML tags:\n<tools>");
                # > 2 occurrences indicates duplicate tool injection from system prompt + tools column!
                if rendered.count("<tools>") > 2:
                    c["qwen3_double_tools_tag_bug"] += 1
                if "<tool_response>\n<tool_response>" in rendered:
                    c["qwen3_double_tool_response_tag_bug"] += 1
            except Exception:
                c["qwen3_render_error"] += 1

        if src not in sample_formats:
            sample_formats[src] = {
                "id": row["id"],
                "roles": roles,
                "tools_preview": (str(tls)[:400] if tls else None),
                "first_asst_preview": next(((m.get("content") or "")[:450] for m in msgs if m.get("role") == "assistant"), ""),
                "first_tool_preview": next(((m.get("content") or "")[:300] for m in msgs if m.get("role") == "tool"), None),
            }

    for src, cnt in sorted(by_src.items()):
        res["by_source"][src] = {
            "counts": dict(cnt),
            "sample": sample_formats.get(src),
        }
    return res


def select_25_spotchecks(spot_pools: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Deterministically pick 25 diverse verbatim samples across the 5 required categories."""
    def pick_from_keys(keys: list[str], target_n: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        # Round-robin across keys for maximum source diversity
        idx = 0
        while len(out) < target_n:
            added_this_round = False
            for k in keys:
                pool = spot_pools.get(k, [])
                if idx < len(pool):
                    item = pool[idx]
                    if item["id"] not in seen_ids:
                        seen_ids.add(item["id"])
                        out.append(item)
                        added_this_round = True
                        if len(out) >= target_n:
                            break
            if not added_this_round:
                break
            idx += 1
        return out

    en_reason = pick_from_keys([
        "en_reason:smoltalk2/OpenThoughts3_1.2M_think",
        "en_reason:nemotron/math",
        "en_reason:nemotron/code",
        "en_reason:nemotron/stem",
        "en_reason:smoltalk2/s1k_1.1_think",
        "en_reason:smoltalk2/OpenThoughts3_1.2M_no_think_no_think",
    ], 5)

    en_chat = pick_from_keys([
        "en_chat:dolci/train",
        "en_chat:opb/train",
        "en_chat:smoltalk2/smoltalk_smollm3_smol_magpie_ultra_no_think",
        "en_chat:orca/open_domain_qa",
        "en_chat:nemotron/chat",
        "en_chat:orca/follow_up",
    ], 5)

    eu_samples = pick_from_keys([
        "eu:nemotron/multilingual_de",
        "eu:nemotron/multilingual_fr",
        "eu:nemotron/multilingual_es",
        "eu:nemotron/multilingual_it",
        "eu:smoltalk2/smoltalk_multilingual8_Qwen3_32B_think",
    ], 5)

    # For JA: mix clean + zh-leaked + code-only if available
    ja_pool = spot_pools.get("ja:all", [])
    ja_samples: list[dict[str, Any]] = []
    seen_ja: set[str] = set()
    for pred in [
        lambda x: "ja_full_zh_flip" in x["flags"],
        lambda x: "ja_simplified_zh_leak" in x["flags"] and "ja_full_zh_flip" not in x["flags"],
        lambda x: "code_only_zero_prose" in x["flags"],
        lambda x: len(x["flags"]) == 0,
        lambda x: True,
    ]:
        for item in ja_pool:
            if item["id"] not in seen_ja and pred(item):
                seen_ja.add(item["id"])
                ja_samples.append(item)
                break
        if len(ja_samples) >= 5:
            break
    for item in ja_pool:
        if len(ja_samples) >= 5:
            break
        if item["id"] not in seen_ja:
            seen_ja.add(item["id"])
            ja_samples.append(item)

    defects = pick_from_keys([
        "defect:rep24",
        "defect:zh_meta",
        "defect:script_leak",
        "defect:refusal_or_id",
        "defect:structural",
    ], 5)

    return {
        "en_reasoning_code_math_5": en_reason,
        "en_instruct_chat_5": en_chat,
        "eu_de_fr_es_it_5": eu_samples,
        "ja_5": ja_samples,
        "flagged_defects_5": defects,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep License, Provenance & Quality Audit of Propella-Excellent-SFT.")
    parser.add_argument(
        "--input-parquet",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/propella_raw_500m.parquet"),
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/propella_raw_500m_manifest.json"),
    )
    parser.add_argument(
        "--qwen3-template",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/post-training/src/post_training/chat_templates/templates/qwen3.jinja"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots/excellent_sft_deep_audit.json"),
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    tbl = pq.read_table(args.input_parquet)
    total_rows_pq = tbl.num_rows
    print(f"[audit] Loaded {args.input_parquet} ({total_rows_pq:,} rows in {time.time() - t0:.1f}s); fanning out across {args.workers} workers...", flush=True)

    global _SHARED_IDS, _SHARED_SOURCES, _SHARED_LANGS, _SHARED_TOOLS, _SHARED_NTOKS, _SHARED_MSGS
    _SHARED_IDS = tbl["id"].to_pylist()
    _SHARED_SOURCES = tbl["source"].to_pylist()
    _SHARED_LANGS = tbl["inferred_lang"].to_pylist()
    _SHARED_TOOLS = tbl["tools"].to_pylist()
    _SHARED_NTOKS = tbl["n_tokens"].to_pylist()
    _SHARED_MSGS = tbl["messages"].to_pylist()
    del tbl

    n_chunks = max(1, min(args.workers, total_rows_pq))
    chunk_args = []
    for i in range(n_chunks):
        s = (i * total_rows_pq) // n_chunks
        e = ((i + 1) * total_rows_pq) // n_chunks
        if s < e:
            chunk_args.append((i, s, e))

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=len(chunk_args)) as pool:
        chunk_results = pool.map(_audit_chunk, chunk_args)

    # Merge all chunks
    per_src_raw: dict[str, dict[str, Any]] = defaultdict(make_empty_bucket)
    per_lang_raw: dict[str, dict[str, Any]] = defaultdict(make_empty_bucket)
    en_vs_non_en_raw: dict[str, dict[str, Any]] = {
        "en_sources": make_empty_bucket(),
        "non_en_sources": make_empty_bucket(),
    }
    overall_raw = make_empty_bucket()
    dolci_id_prefixes: Counter[str] = Counter()
    opb_id_prefixes: Counter[str] = Counter()
    identity_matches: Counter[str] = Counter()
    tool_rows_for_jinja: list[dict[str, Any]] = []
    spot_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cr in chunk_results:
        for src, b in cr["per_src"].items():
            merge_bucket(per_src_raw[src], b)
            merge_bucket(overall_raw, b)
        for lg, b in cr["per_lang"].items():
            merge_bucket(per_lang_raw[lg], b)
        for k in ("en_sources", "non_en_sources"):
            merge_bucket(en_vs_non_en_raw[k], cr["en_vs_non_en"][k])
        dolci_id_prefixes.update(cr["dolci_id_prefixes"])
        opb_id_prefixes.update(cr["opb_id_prefixes"])
        identity_matches.update(cr["identity_matches"])
        tool_rows_for_jinja.extend(cr["tool_rows_for_jinja"])
        for pk, items in cr["spot_pools"].items():
            spot_pools[pk].extend(items)

    total_sample_tokens = overall_raw["tokens"]
    total_sample_rows = overall_raw["rows"]

    # Check if any source in data is missing from PROVENANCE_REGISTRY
    missing_prov = sorted(set(per_src_raw.keys()) - set(PROVENANCE_REGISTRY.keys()))
    if missing_prov:
        print(f"[audit] WARNING: sources missing from PROVENANCE_REGISTRY: {missing_prov}", flush=True)

    # Combine quality metrics + provenance + full-corpus manifest counts per source
    manifest_srcs = manifest.get("source_breakdown", {})
    full_corpus_rows_total = manifest["source"]["full_corpus_rows"]
    full_corpus_tok_total = manifest["source"]["estimated_full_corpus_tokens"]

    per_subsource_out: dict[str, Any] = {}
    verdict_rollup: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "subsources": 0,
        "full_corpus_rows": 0,
        "est_full_corpus_token_share_pct": 0.0,
        "sample_rows": 0,
        "sample_tokens": 0,
        "sample_token_share_pct": 0.0,
        "sample_quality_clean_tokens": 0,
        "sample_quality_defect_tokens": 0,
        "sample_multi_turn_rows": 0,
        "sample_multi_turn_tokens": 0,
    })

    # Also compute actionable quadrant breakdown:
    # (Clean Licensed + High Quality + Non-MT-Monoculture) vs (Clean Licensed + Nemotron-MT-Monoculture/Defective) vs (License-Tainted)
    actionable_breakdown = {
        "license_clean_and_quality_clean_tokens": 0,
        "license_clean_and_quality_defect_tokens": 0,
        "license_clean_nemotron_mt_monoculture_tokens": 0,
        "license_clean_non_mt_and_quality_clean_tokens": 0,
        "license_clean_non_mt_and_quality_defect_tokens": 0,
        "llama_restricted_tokens": 0,
        "proprietary_teacher_or_unclear_tokens": 0,
        "unspecified_license_tokens": 0,
        "multi_turn_rows_by_verdict": Counter(),
        "multi_turn_tokens_by_verdict": Counter(),
        "multi_turn_rows_by_source": {},
    }

    for src, b in sorted(per_src_raw.items(), key=lambda kv: kv[1]["tokens"], reverse=True):
        stats = finalize_bucket(b, total_sample_tokens)
        prov = PROVENANCE_REGISTRY.get(src, {
            "upstream_repo": "UNKNOWN",
            "declared_license": "UNKNOWN",
            "teachers": "UNKNOWN",
            "llama_tainted": False,
            "proprietary_teacher": False,
            "copyleft_risk": False,
            "verdict": "UNSPECIFIED_LICENSE",
            "notes": "Unclassified source",
        })
        ms = manifest_srcs.get(src, {})
        full_r = int(ms.get("full_corpus_rows", 0))
        full_tok_pct = float(ms.get("est_full_corpus_token_share_pct", 0.0))

        per_subsource_out[src] = {
            "full_corpus": {
                "rows": full_r,
                "row_share_pct": round(100.0 * full_r / max(1, full_corpus_rows_total), 4),
                "est_token_share_pct": full_tok_pct,
                "mean_tok_per_row": ms.get("mean_tok_per_row", stats["mean_tokens_per_row"]),
            },
            "provenance": prov,
            "sample_500m_quality": stats,
        }

        v = prov["verdict"]
        vr = verdict_rollup[v]
        vr["subsources"] += 1
        vr["full_corpus_rows"] += full_r
        vr["est_full_corpus_token_share_pct"] = round(vr["est_full_corpus_token_share_pct"] + full_tok_pct, 4)
        vr["sample_rows"] += b["rows"]
        vr["sample_tokens"] += b["tokens"]
        vr["sample_token_share_pct"] = round(100.0 * vr["sample_tokens"] / max(1, total_sample_tokens), 4)
        vr["sample_quality_defect_tokens"] += b["any_quality_defect_tokens"]
        vr["sample_quality_clean_tokens"] += (b["tokens"] - b["any_quality_defect_tokens"])
        vr["sample_multi_turn_rows"] += b["multi_turn_rows"]
        vr["sample_multi_turn_tokens"] += b["multi_turn_tokens"]

        clean_tok = b["tokens"] - b["any_quality_defect_tokens"]
        def_tok = b["any_quality_defect_tokens"]
        if v == "CLEAN_PERMISSIVE":
            actionable_breakdown["license_clean_and_quality_clean_tokens"] += clean_tok
            actionable_breakdown["license_clean_and_quality_defect_tokens"] += def_tok
            if src.startswith("nemotron/multilingual_"):
                actionable_breakdown["license_clean_nemotron_mt_monoculture_tokens"] += b["tokens"]
            else:
                actionable_breakdown["license_clean_non_mt_and_quality_clean_tokens"] += clean_tok
                actionable_breakdown["license_clean_non_mt_and_quality_defect_tokens"] += def_tok
        elif v == "LLAMA_RESTRICTED":
            actionable_breakdown["llama_restricted_tokens"] += b["tokens"]
        elif v == "PROPRIETARY_TEACHER_OR_UNCLEAR":
            actionable_breakdown["proprietary_teacher_or_unclear_tokens"] += b["tokens"]
        else:
            actionable_breakdown["unspecified_license_tokens"] += b["tokens"]

        if b["multi_turn_rows"] > 0:
            actionable_breakdown["multi_turn_rows_by_verdict"][v] += b["multi_turn_rows"]
            actionable_breakdown["multi_turn_tokens_by_verdict"][v] += b["multi_turn_tokens"]
            actionable_breakdown["multi_turn_rows_by_source"][src] = {
                "verdict": v,
                "multi_turn_rows": b["multi_turn_rows"],
                "multi_turn_pct_of_src": round(100.0 * b["multi_turn_rows"] / max(1, b["rows"]), 2),
                "multi_turn_tokens": b["multi_turn_tokens"],
            }

    # Add percentage views to actionable breakdown
    ab_pct = {
        k.replace("_tokens", "_pct"): round(100.0 * v / max(1, total_sample_tokens), 3)
        for k, v in actionable_breakdown.items()
        if isinstance(v, int) and k.endswith("_tokens")
    }
    actionable_breakdown["percentages_of_500m_tokens"] = ab_pct
    actionable_breakdown["multi_turn_rows_by_verdict"] = dict(actionable_breakdown["multi_turn_rows_by_verdict"])
    actionable_breakdown["multi_turn_tokens_by_verdict"] = dict(actionable_breakdown["multi_turn_tokens_by_verdict"])
    actionable_breakdown["multi_turn_rows_by_source"] = dict(
        sorted(
            actionable_breakdown["multi_turn_rows_by_source"].items(),
            key=lambda kv: kv[1]["multi_turn_rows"],
            reverse=True,
        )
    )

    # Tool-use + qwen3.jinja audit
    tool_audit = audit_tool_rows_with_qwen3_jinja(tool_rows_for_jinja, args.qwen3_template)

    # 25 verbatim spot-checks
    spotchecks = select_25_spotchecks(spot_pools)

    # Repo & Alias census (verified live via Hugging Face API on 2026-12-10)
    repo_census = {
        "canonical_repo": {
            "repo_id": "openeurollm/Propella-Excellent-SFT",
            "sha": "5c507a8543efcba07fd63be47730316b66613453",
            "private": False,
            "created_at": "2026-09-25T17:13:39.000Z",
            "last_modified": "2026-11-25T16:01:54.000Z",
            "declared_license": "other (mixed upstream licenses; per-row license column omitted)",
            "shards": 62,
            "rows": 6187716,
            "estimated_prelude_256k_tokens": full_corpus_tok_total,
            "tools_populated_rows_per_card": 11873,
            "schema": ["id", "messages", "source", "tools"],
        },
        "aliases_and_derivatives": [
            {
                "repo_id": "openeurollm/OpenEuroLLM-Excellent-SFT",
                "relationship": "EXACT HF REDIRECT / RENAMED ALIAS of openeurollm/Propella-Excellent-SFT",
                "resolved_id": "openeurollm/Propella-Excellent-SFT",
                "sha": "5c507a8543efcba07fd63be47730316b66613453",
                "identical_to_canonical": True,
            },
            {
                "repo_id": "openeurollm/OpenEuroLLM-Excellent-SFT-langid",
                "relationship": "ROW-IDENTICAL & SAME-ORDER ANNOTATION RELEASE (+ Gemma-4-31B-it & fastText lid.176 language labels + Prelude 256k token counts)",
                "sha": "24a65eca6e01bf40e06306a1b20dccd87300a19b",
                "last_modified": "2026-11-25T14:17:12.000Z",
                "declared_license": "other",
                "shards": 62,
                "rows": 6187716,
                "identical_rows_to_canonical": True,
            },
            {
                "repo_id": "openeurollm/Propella-Excellent-SFT-decontaminated-v0.1",
                "relationship": "DECONTAMINATED DERIVATIVE (screens against 27 m-ArenaHard-v2.0 & M-IFEval slices; drops 103 rows: 6,187,716 -> 6,187,613)",
                "sha": "c03fb2e2faf5bad93f40197085b8f6d239456f41",
                "last_modified": "2026-11-25T16:01:51.000Z",
                "declared_license": "other",
                "shards": 62,
                "rows": 6187613,
                "rows_removed": 103,
            },
            {
                "repo_id": "Neonkraft/Tiny-OpenEuroLLM-Excellent-SFT",
                "relationship": "THIRD-PARTY 1,000-ROW RANDOM SUBSAMPLE (seed=42) for pipeline testing",
                "sha": "dafb5d2d71a4fa60e64da3c77cbea9a5ba779bcf",
                "last_modified": "2026-11-14T10:35:11.000Z",
                "shards": 1,
                "rows": 1000,
            },
        ],
    }

    report = {
        "audit_metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "input_parquet": str(args.input_parquet),
            "input_manifest": str(args.manifest_json),
            "sample_rows_scanned": total_sample_rows,
            "sample_tokens_scanned": total_sample_tokens,
            "full_corpus_rows": full_corpus_rows_total,
            "full_corpus_est_tokens": full_corpus_tok_total,
            "subsource_count": len(per_subsource_out),
            "missing_provenance_sources": missing_prov,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "repo_and_alias_census": repo_census,
        "license_verdict_rollup": dict(verdict_rollup),
        "actionable_breakdown": actionable_breakdown,
        "overall_sample_quality": finalize_bucket(overall_raw, total_sample_tokens),
        "en_vs_non_en_sources_quality": {
            k: finalize_bucket(v, total_sample_tokens) for k, v in en_vs_non_en_raw.items()
        },
        "inferred_language_quality": {
            lg: finalize_bucket(b, total_sample_tokens)
            for lg, b in sorted(per_lang_raw.items(), key=lambda kv: kv[1]["tokens"], reverse=True)
        },
        "dolci_train_id_prefix_census": dict(dolci_id_prefixes.most_common(40)),
        "opb_train_id_prefix_census": dict(opb_id_prefixes.most_common(20)),
        "top_third_party_identity_leaks": dict(identity_matches.most_common(25)),
        "tool_use_and_qwen3_jinja_audit": tool_audit,
        "per_subsource": per_subsource_out,
        "verbatim_spotchecks_25": spotchecks,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[audit] COMPLETE in {time.time() - t0:.2f}s -> {args.output_json}", flush=True)
    print(f"[audit] Overall rows={total_sample_rows:,}, tokens={total_sample_tokens:,}, subsources={len(per_subsource_out)}", flush=True)
    for v, d in verdict_rollup.items():
        print(f"[audit]   VERDICT {v:32s}: subsources={d['subsources']:2d}, full_rows={d['full_corpus_rows']:9,d}, full_tok%={d['est_full_corpus_token_share_pct']:6.2f}%, sample_tok%={d['sample_token_share_pct']:6.2f}%", flush=True)


if __name__ == "__main__":
    main()
