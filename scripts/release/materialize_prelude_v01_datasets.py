#!/usr/bin/env python3
"""Materialize and upload the OpenEuroLLM/prelude-v0.1 SFT training datasets & model.

Reads the checksum-verified frozen Phase-1 and Phase-2 SFT Parquet segments,
preserves every original column intact (`id`, `source`, `lang`, `n_tokens`,
`tools`, `messages`), and attaches explicit per-row provenance and license
columns (`upstream_dataset`, `upstream_subset`, `upstream_revision`, `license`).

For `OpenEuroLLM/prelude-v0.1-phase-1`, `finepdfs-eu35-replay` rows (non-SFT
CommonCrawl PDF prose continuations) are excluded from the redistributed Parquet
shards and documented in the dataset card so downstream users reproduce the
exact 5.2% prose replay directly from `HuggingFaceFW/finepdfs` via
`scripts/clean/prepare_finepdfs_eu35_replay.py`.

Usage (run on a Slurm compute node, never on a login node):
  python scripts/release/materialize_prelude_v01_datasets.py --materialize --upload --upload-model
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_STAGING_ROOT = Path(
    os.environ.get(
        "PRELUDE_V01_STAGING_ROOT",
        "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/hf_staging/prelude-9b-v3-mixes",
    )
)
DEFAULT_OUT_ROOT = Path(
    os.environ.get(
        "PRELUDE_V01_OUT_ROOT",
        "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/hf_release/prelude-v0.1",
    )
)
DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "PRELUDE_V01_MODEL_DIR",
        "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/outputs_sft/full_scale/prelude-sft-v3-s2-merge-trio-safe/final_clean",
    )
)
HF_ORG = os.environ.get("PRELUDE_V01_HF_ORG", "openeurollm")
HUB_BASE = "https://github.com/OpenEuroLLM/post-training-hub/blob/main"


def map_source_provenance(source: str) -> tuple[str, str, str, str]:
    """Deterministically map a staged `source` string to:
    (upstream_dataset, upstream_subset, upstream_revision, license).

    Fails closed (ValueError) on any unrecognized prefix so zero rows can ever
    be emitted with missing or guessed provenance/licensing.
    """
    if source.startswith("silo-eu-bridge-stripped::silo-sft-v1-eu-bridge::silo_sft_v1_eu_bridge:"):
        constituent = source.split("silo_sft_v1_eu_bridge:", 1)[1]
        lic = _silo_constituent_license(constituent)
        return ("LumiOpen/Silo-SFT-v1", f"eu-bridge-stripped:{constituent}", "0ae61151b1", lic)

    if source.startswith("silo-sft-v1-eu-bridge::silo_sft_v1_eu_bridge:"):
        constituent = source.split("silo_sft_v1_eu_bridge:", 1)[1]
        lic = _silo_constituent_license(constituent)
        return ("LumiOpen/Silo-SFT-v1", f"eu-bridge:{constituent}", "0ae61151b1", lic)

    if source.startswith("silo-sft-v1-en::"):
        constituent = source.split("silo-sft-v1-en::", 1)[1]
        lic = _silo_constituent_license(constituent)
        return ("LumiOpen/Silo-SFT-v1", constituent, "0ae61151b1", lic)

    if source.startswith("dolci-think-sft-en::"):
        subset = source.split("dolci-think-sft-en::", 1)[1]
        lic = (
            "ODC-BY-1.0 (constituent: allenai/coconot; see upstream card)"
            if subset.lower() == "coconot"
            else "ODC-BY-1.0"
        )
        return ("allenai/Dolci-Think-SFT", subset, "7668c638cc", lic)

    if source.startswith("dolci-instruct-sft-en::dolci:"):
        subset = source.split("dolci-instruct-sft-en::dolci:", 1)[1]
        lic = (
            "ODC-BY-1.0 (constituent: allenai/coconot; see upstream card)"
            if subset.lower() == "coconot"
            else "ODC-BY-1.0"
        )
        return ("allenai/Dolci-Instruct-SFT", subset, "bd3c8f3a9b", lic)

    if source.startswith("euromultisynth-instruct-v0.1::"):
        subset = source.split("euromultisynth-instruct-v0.1::", 1)[1]
        return (
            "openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1",
            subset,
            "8c91af8518",
            "Apache-2.0",
        )

    if source.startswith("smoltalk2-multiturn-if::smoltalk2_mt_if:"):
        turn = source.split("smoltalk2_mt_if:", 1)[1]
        return (
            "HuggingFaceTB/smoltalk2",
            f"multi_turn_reasoning_if_think:{turn}",
            "fc6cc2103c",
            "Apache-2.0",
        )

    if source.startswith("synth-long-context-sft::synth_lc:"):
        task = source.split("synth_lc:", 1)[1]
        return (
            "LumiOpen/synth-long-context-SFT",
            task,
            "46d15a660f",
            "Apache-2.0",
        )

    if source.startswith("openeurollm-model-identity::"):
        return (
            "openeurollm/openeurollm-model-identity",
            "v3.1.0-prelude",
            "2d47c6c973",
            "CC-BY-4.0",
        )

    raise ValueError(f"Unmapped source string: {source!r}")


def _silo_constituent_license(constituent: str) -> str:
    if constituent == "allenai/coconot":
        return "CC-BY-SA-4.0 (constituent: allenai/coconot; see upstream card)"
    if constituent == "nvidia/Nemotron-SFT-SWE-v2":
        return "CC-BY-SA-4.0 (constituent: mixed CC-BY-4.0/Apache-2.0/MIT/BSD)"
    return "CC-BY-SA-4.0"


SEGMENTS: list[dict[str, Any]] = [
    {
        "key": "phase-1",
        "staging_subdir": "stage1-23b-fp5",
        "repo_name": "prelude-v0.1-phase-1",
        "exclude_prefixes": ("finepdfs-eu35-replay::",),
        "target_shards": None,  # preserve 47 shards
        "title": "OpenEuroLLM Prelude v0.1 — Phase 1 SFT Dataset",
        "phase_summary": (
            "Phase 1 SFT instruction/reasoning corpus used to train the Stage-1 trunk of "
            "[`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1) "
            "(5,572 steps @ 65,536 packed sequence length, 35 European languages). "
            "Non-SFT prose replay from `HuggingFaceFW/finepdfs` (`378,875` rows / `1.20B` tokens, "
            "`5.20%` of the full Stage-1 mix) is intentionally omitted from this SFT dataset; "
            "reproduce and mix it using "
            f"[`scripts/clean/prepare_finepdfs_eu35_replay.py`]({HUB_BASE}/scripts/clean/prepare_finepdfs_eu35_replay.py)."
        ),
        "builder_links": [
            ("Materialization script", f"{HUB_BASE}/scripts/release/materialize_prelude_v01_datasets.py"),
            ("Stage-1 mix spec", f"{HUB_BASE}/configs/mixes/mix-stage1-23b-max1x-fp5.yaml"),
            ("Stage-1 training YAML", f"{HUB_BASE}/configs/sft-v3/full-scale-s1-23b-fp5.yaml"),
            ("FinePDFs EU-34 replay script (mix separately)", f"{HUB_BASE}/scripts/clean/prepare_finepdfs_eu35_replay.py"),
        ],
    },
    {
        "key": "phase-2-S2-2s-safe",
        "staging_subdir": "stage2-s2-2s-safe",
        "repo_name": "prelude-v0.1-phase-2-S2-2s-safe",
        "exclude_prefixes": (),
        "target_shards": 4,
        "title": "OpenEuroLLM Prelude v0.1 — Phase 2 Specialist Dataset (`S2-2s-Safe`, 55% Merge Weight)",
        "phase_summary": (
            "Phase 2 cooldown dataset for the primary **`S2-2s-Safe`** specialist arm "
            "(**55% merge weight** in [`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1); "
            "545 steps @ 32,768 packed sequence length initialized from the Phase-1 checkpoint). "
            "Combines the EU-dense multilingual anchor, a `40M`-token `<think>`-stripped EU `/no_think` bridge slice, "
            "and a `gemma-4-31B-it` verified benign-compliance / refusal safety calibration mix."
        ),
        "builder_links": [
            ("Materialization script", f"{HUB_BASE}/scripts/release/materialize_prelude_v01_datasets.py"),
            ("Arm builder script", f"{HUB_BASE}/scripts/stage2/build_s2_2s_safe.py"),
            ("Safety filter script", f"{HUB_BASE}/scripts/stage2/filter_benign_contrast_gemma4.py"),
            ("Training YAML", f"{HUB_BASE}/configs/sft-v3/full-scale-s2-2s-safe.yaml"),
        ],
    },
    {
        "key": "phase-2-S2-4-short-think",
        "staging_subdir": "stage2-s2-4-short-think",
        "repo_name": "prelude-v0.1-phase-2-S2-4-short-think",
        "exclude_prefixes": (),
        "target_shards": 4,
        "title": "OpenEuroLLM Prelude v0.1 — Phase 2 Specialist Dataset (`S2-4 Short-Think`, 25% Merge Weight)",
        "phase_summary": (
            "Phase 2 cooldown dataset for the **`S2-4 Short-Think`** concise-reasoning specialist arm "
            "(**25% merge weight** in [`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1); "
            "532 steps @ 32,768 packed sequence length initialized from the Phase-1 checkpoint). "
            "Applies a `<= 6,144`-token cap to both English `/think` pools while retaining the EU/IF/instruct budgets."
        ),
        "builder_links": [
            ("Materialization script", f"{HUB_BASE}/scripts/release/materialize_prelude_v01_datasets.py"),
            ("Arm builder script", f"{HUB_BASE}/scripts/stage2/build_s2_4_short_think.py"),
            ("Training YAML", f"{HUB_BASE}/configs/sft-v3/full-scale-s2-4-short-think.yaml"),
        ],
    },
    {
        "key": "phase-2-S2-LC-specialist",
        "staging_subdir": "stage2-s2-lc-specialist",
        "repo_name": "prelude-v0.1-phase-2-S2-LC-specialist",
        "exclude_prefixes": (),
        "target_shards": 4,
        "title": "OpenEuroLLM Prelude v0.1 — Phase 2 Specialist Dataset (`S2-LC-Specialist`, 20% Merge Weight)",
        "phase_summary": (
            "Phase 2 cooldown dataset for the **`S2-LC-Specialist`** long-context specialist arm "
            "(**20% merge weight** in [`OpenEuroLLM/prelude-v0.1`](https://huggingface.co/OpenEuroLLM/prelude-v0.1); "
            "242 steps @ 65,536 packed sequence length initialized from the Phase-1 checkpoint). "
            "Pairs `50%` learnable `4k–65k` synthetic long-context retrieval/QA/summarization with a `50%` EU/EN anchor."
        ),
        "builder_links": [
            ("Materialization script", f"{HUB_BASE}/scripts/release/materialize_prelude_v01_datasets.py"),
            ("Arm builder script", f"{HUB_BASE}/scripts/stage2/finish_stage2_mixes_step4.py"),
            ("Training YAML", f"{HUB_BASE}/configs/sft-v3/full-scale-s2-lc-specialist.yaml"),
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def enrich_table(
    table: pa.Table, exclude_prefixes: tuple[str, ...]
) -> tuple[pa.Table, dict[str, Any]]:
    sources = table["source"].to_pylist()
    n_tokens_col = table["n_tokens"].to_pylist()

    keep_indices: list[int] = []
    excluded_rows = 0
    excluded_tokens = 0

    up_ds: list[str] = []
    up_sub: list[str] = []
    up_rev: list[str] = []
    up_lic: list[str] = []

    ds_rows: collections.Counter[str] = collections.Counter()
    ds_tokens: collections.Counter[str] = collections.Counter()
    lic_rows: collections.Counter[str] = collections.Counter()

    cache: dict[str, tuple[str, str, str, str]] = {}

    for i, (src, ntok) in enumerate(zip(sources, n_tokens_col)):
        if exclude_prefixes and any(src.startswith(p) for p in exclude_prefixes):
            excluded_rows += 1
            excluded_tokens += int(ntok)
            continue
        prov = cache.get(src)
        if prov is None:
            prov = map_source_provenance(src)
            cache[src] = prov
        keep_indices.append(i)
        d, sub, rev, lic = prov
        up_ds.append(d)
        up_sub.append(sub)
        up_rev.append(rev)
        up_lic.append(lic)
        ds_rows[d] += 1
        ds_tokens[d] += int(ntok)
        lic_rows[lic] += 1

    if excluded_rows > 0:
        table = table.take(pa.array(keep_indices, type=pa.int32()))

    table = table.append_column("upstream_dataset", pa.array(up_ds, type=pa.large_string()))
    table = table.append_column("upstream_subset", pa.array(up_sub, type=pa.large_string()))
    table = table.append_column("upstream_revision", pa.array(up_rev, type=pa.large_string()))
    table = table.append_column("license", pa.array(up_lic, type=pa.large_string()))

    stats = {
        "rows": table.num_rows,
        "tokens": sum(ds_tokens.values()),
        "excluded_rows": excluded_rows,
        "excluded_tokens": excluded_tokens,
        "by_dataset_rows": dict(ds_rows),
        "by_dataset_tokens": dict(ds_tokens),
        "by_license_rows": dict(lic_rows),
    }
    return table, stats


def _process_single_shard(
    in_file: Path,
    out_file: Path,
    exclude_prefixes: tuple[str, ...],
) -> dict[str, Any]:
    t = pq.read_table(in_file)
    enriched, stats = enrich_table(t, exclude_prefixes)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(enriched, out_file, compression="zstd")
    stats["file"] = out_file.name
    stats["size_bytes"] = out_file.stat().st_size
    stats["sha256"] = sha256_file(out_file)
    return stats


def render_dataset_card(seg: dict[str, Any], summary: dict[str, Any]) -> str:
    ds_rows = summary["by_dataset_rows"]
    ds_tokens = summary["by_dataset_tokens"]
    total_rows = summary["total_rows"]
    total_tokens = summary["total_tokens"]

    # Map upstream dataset -> primary license label for summary table
    ds_lic = {
        "LumiOpen/Silo-SFT-v1": "CC-BY-SA-4.0 *(mixed component terms)*",
        "allenai/Dolci-Think-SFT": "ODC-BY-1.0 *(plus component terms)*",
        "allenai/Dolci-Instruct-SFT": "ODC-BY-1.0 *(plus component terms)*",
        "openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1": "Apache-2.0",
        "HuggingFaceTB/smoltalk2": "Apache-2.0",
        "LumiOpen/synth-long-context-SFT": "Apache-2.0",
        "openeurollm/openeurollm-model-identity": "CC-BY-4.0",
    }

    rows_md = []
    for d, tok in sorted(ds_tokens.items(), key=lambda kv: -kv[1]):
        r = ds_rows[d]
        pct = 100.0 * tok / total_tokens if total_tokens else 0.0
        rows_md.append(
            f"| [`{d}`](https://huggingface.co/datasets/{d}) | {ds_lic.get(d, 'See per-row license')} | `{r:,}` | `{tok:,}` | `{pct:.2f}%` |"
        )
    table_md = "\n".join(rows_md)

    links_md = "\n".join(f"- **{label}:** [{url.split('/')[-1]}]({url})" for label, url in seg["builder_links"])

    excl_note = ""
    if summary["excluded_rows"] > 0:
        excl_note = (
            f"\n> **Note on excluded non-SFT replay:** `{summary['excluded_rows']:,}` rows "
            f"(`{summary['excluded_tokens']:,}` stored tokens) of `HuggingFaceFW/finepdfs` EU-34 prose replay "
            f"were omitted from these SFT Parquet shards because they are non-SFT continuation text. "
            f"To reproduce the full Stage-1 mix (`23.07B` tokens), mix this dataset with the output of "
            f"[`prepare_finepdfs_eu35_replay.py`]({HUB_BASE}/scripts/clean/prepare_finepdfs_eu35_replay.py).\n"
        )

    return f"""---
license: other
license_name: prelude-v0.1-per-row-component-licenses
license_link: LICENSE.md
task_categories:
- text-generation
multilinguality:
- multilingual
pretty_name: "{seg['title']}"
---

# {seg['title']}

{seg['phase_summary']}
{excl_note}
## Dataset Summary

- **Rows:** `{total_rows:,}` across `{len(summary['shards'])}` Parquet shard(s)
- **Stored `n_tokens` sum:** `{total_tokens:,}`
- **Per-row provenance & licensing columns:** Every row carries `upstream_dataset`, `upstream_subset`, `upstream_revision`, and `license` alongside the original `id`, `source`, `lang`, `n_tokens`, `tools`, and `messages` columns. **Semantics of `upstream_revision`:** this column records the **audited HuggingFace snapshot revision** mapped deterministically from the row's `source` prefix (not a recovered historical download revision; historical download revisions were not logged at original cleaner execution time, and exact historical inputs are identified by the frozen SHA-256 manifests).

## Upstream Composition

| Upstream Dataset | Upstream License | Rows | Stored `n_tokens` | Token Share |
|---|---|---:|---:|---:|
{table_md}
| **Total** | **Per-row `license` column** | **`{total_rows:,}`** | **`{total_tokens:,}`** | **`100.00%`** |

## Materialization & Reproduction

{links_md}

See [`docs/prelude-v0.1-tech-report-handoff.md`]({HUB_BASE}/docs/prelude-v0.1-tech-report-handoff.md) for the complete training recipe, phase merge weights, and evaluation summary.

## Licensing Notice

This dataset is a composite collection of independently licensed upstream SFT records. Each row carries its applicable upstream license in the `license` column, and component notices are summarized in [`LICENSE.md`](./LICENSE.md). Downstream redistribution and use must respect the terms of each constituent source (including `CC-BY-SA-4.0` ShareAlike terms on `LumiOpen/Silo-SFT-v1` records and `ODC-BY-1.0` attribution terms on `allenai/Dolci-*` records).
"""


LICENSE_MD = """# Component Licenses & Attribution Notices — OpenEuroLLM/prelude-v0.1 Materialized SFT Datasets

Every row in this dataset includes `upstream_dataset`, `upstream_subset`, `upstream_revision` (the audited HuggingFace snapshot revision mapped from `source`, not a recovered historical download commit), and `license`. This dataset is a composite collection of independently licensed upstream SFT records; component license terms and attribution notices remain in force for their respective rows:

1. **`LumiOpen/Silo-SFT-v1` (audited snapshot `0ae61151b1`):**
   - **License:** **CC-BY-SA-4.0** (https://creativecommons.org/licenses/by-sa/4.0/legalcode), including ShareAlike terms inherited from `nvidia/Nemotron-Math-Proofs-v1` and `nvidia/Nemotron-Math-v2`, plus `CC-BY-4.0`, `Apache-2.0`, `MIT`, and `BSD-2/3-Clause` constituents (notably `nvidia/Nemotron-SFT-SWE-v2`).
   - **Notice / Attribution:** Retain attribution to `LumiOpen/Silo-SFT-v1` and its upstream constituents (NVIDIA Nemotron collections, AI-MO/NuminaMath-CoT, AllenAI WildChat/Tulu-3, HuggingFaceTB SmolTalk, OpenCoder, OpenThoughts, Microsoft rStar-Coder/Orca-Math, PrimeIntellect SYNTHETIC-1, Bespoke-Stratos, CodeFeedback, MetaMathQA, OmniThought) and carry forward CC-BY-SA-4.0 ShareAlike terms on adaptations of ShareAlike rows.
2. **`allenai/Dolci-Think-SFT` (audited snapshot `7668c638cc`) & `allenai/Dolci-Instruct-SFT` (audited snapshot `bd3c8f3a9b`):**
   - **License:** **ODC-BY-1.0** (https://opendatacommons.org/licenses/by/1-0/) for the compiled database, plus individual constituent terms (Apache-2.0, CC-BY-4.0, MIT, and `allenai/coconot`).
   - **Specific note on `allenai/coconot` constituent rows (`upstream_subset == "CoCoNot"` / `"allenai/coconot"`):** In [`allenai/coconot`](https://huggingface.co/datasets/allenai/coconot) (audited snapshot `2cbe16aabf`), the repository `LICENSE.md` states **ODC-BY-1.0** while the dataset card (`README.md`) also links the **Ai2 Impact License** and preserves terms of underlying third-party parts. Downstream users redistributing or adapting CoCoNot-derived rows must preserve `allenai/coconot` attribution and comply with the applicable Ai2 / constituent terms alongside ODC-BY-1.0 database attribution.
3. **`openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1` (audited snapshot `8c91af8518`):**
   - **License:** **Apache-2.0** (https://www.apache.org/licenses/LICENSE-2.0). Retain OpenEuroLLM attribution notice.
4. **`HuggingFaceTB/smoltalk2` (audited snapshot `fc6cc2103c`, `multi_turn_reasoning_if_think`):**
   - **License:** **Apache-2.0** (https://www.apache.org/licenses/LICENSE-2.0). Preserve upstream HuggingFaceTB SmolTalk2 and `allenai/tulu-3` (`ODC-BY-1.0`) prompt attribution notices.
5. **`LumiOpen/synth-long-context-SFT` (source content snapshot `46d15a660ff954cb8d6a6ec388ba11b57937365b`; owner license-declaration commit `0b781bb4a7ea97f856737ecb93a9df377bae05ca`):**
   - **License:** **Apache-2.0** (https://www.apache.org/licenses/LICENSE-2.0), recorded in [`LumiOpen/synth-long-context-SFT/LICENSE`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT/blob/0b781bb4a7ea97f856737ecb93a9df377bae05ca/LICENSE) and [`README.md`](https://huggingface.co/datasets/LumiOpen/synth-long-context-SFT/blob/0b781bb4a7ea97f856737ecb93a9df377bae05ca/README.md) explicitly covering snapshot `46d15a660ff954cb8d6a6ec388ba11b57937365b`.
6. **`openeurollm/openeurollm-model-identity` (`v3.1.0-prelude`, audited snapshot `2d47c6c973`):**
   - **License:** **CC-BY-4.0** (https://creativecommons.org/licenses/by/4.0/legalcode). Retain OpenEuroLLM attribution notice.
"""


MODEL_CARD_MD = f"""---
license: apache-2.0
base_model: openeurollm/prelude-anneal300b-256k-rope20m-cont
pipeline_tag: text-generation
library_name: transformers
tags:
- openeurollm
- multilingual
- european-languages
- reasoning
- sft
---

# OpenEuroLLM Prelude v0.1 (`OpenEuroLLM/prelude-v0.1`)

**`OpenEuroLLM/prelude-v0.1`** is the 9B-parameter multilingual Supervised Fine-Tuning (SFT) release model (formerly staged internally as `Prelude 9B SFT v3` / `S2-Merge-Trio-Safe`), supporting **35 OpenEuroLLM release languages** (`34` non-English European languages + English) with a native `262,144`-token context window (`Qwen3ForCausalLM`, `rope_theta = 20,000,000`, `model_vocab_size = 262,145` [`262,144` SentencePiece pieces + pad slot `262144`]) and dual `/think` / `/no_think` reasoning modes.

## Training Summary & Materialized Datasets

1. **Phase 1 — Stage-1 SFT Trunk (`5,572` steps @ `65k`, `23.07B` stored tokens):**
   - **Materialized SFT corpus (`94.80%` / `21.87B` tokens, `8,089,478` rows):** [`OpenEuroLLM/prelude-v0.1-phase-1`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-1)
   - **EU-34 `FinePDFs` prose replay (`5.20%` / `1.20B` tokens, `378,875` rows, mixed separately):** Streamed from [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) across all `34` non-English OpenEuroLLM languages (`~35M` tokens/language, `2,000–16,000`-token document continuation pairs) via [`scripts/clean/prepare_finepdfs_eu35_replay.py`]({HUB_BASE}/scripts/clean/prepare_finepdfs_eu35_replay.py) to preserve native European prose fluency during English-majority `/think` SFT. Because it is non-SFT PDF continuation text, it is intentionally omitted from `OpenEuroLLM/prelude-v0.1-phase-1` and should be generated and mixed at `5.20%` for Phase-1 reconstruction; it is dropped completely (`0%`) in Phase 2.
2. **Phase 2 — Three Independent Specialist Cooldowns & Linear Merge (`0.55 / 0.25 / 0.20`):**
   - **`S2-2s-Safe` (`55%` weight, `545` steps @ `32k`):** [`OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-2s-safe)
   - **`S2-4 Short-Think` (`25%` weight, `532` steps @ `32k`):** [`OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-4-short-think)
   - **`S2-LC-Specialist` (`20%` weight, `242` steps @ `65k`):** [`OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist`](https://huggingface.co/datasets/OpenEuroLLM/prelude-v0.1-phase-2-S2-LC-specialist)

## Reproduction & Technical Report Reference

- **Technical report reference:** [`docs/prelude-v0.1-tech-report-handoff.md`]({HUB_BASE}/docs/prelude-v0.1-tech-report-handoff.md)
- **Dataset materialization script:** [`scripts/release/materialize_prelude_v01_datasets.py`]({HUB_BASE}/scripts/release/materialize_prelude_v01_datasets.py)
- **FinePDFs EU-34 replay script:** [`scripts/clean/prepare_finepdfs_eu35_replay.py`]({HUB_BASE}/scripts/clean/prepare_finepdfs_eu35_replay.py)
- **Merge script:** [`scripts/stage2/merge_bf16_linear.py`]({HUB_BASE}/scripts/stage2/merge_bf16_linear.py)
- **Executed SFT configs & manifest:** [`configs/sft-v3/`]({HUB_BASE}/configs/sft-v3/)
"""


def materialize_segment(
    seg: dict[str, Any],
    staging_root: Path,
    out_root: Path,
    workers: int,
) -> dict[str, Any]:
    in_dir = staging_root / seg["staging_subdir"]
    in_files = sorted(Path(p) for p in glob.glob(str(in_dir / "data" / "*.parquet")))
    if not in_files:
        in_files = sorted(Path(p) for p in glob.glob(str(in_dir / "*.parquet")))
    if not in_files:
        raise FileNotFoundError(f"No parquet files found under {in_dir}")

    out_dir = out_root / seg["repo_name"]
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shards if re-running
    for old in data_dir.glob("*.parquet"):
        old.unlink()

    shard_stats: list[dict[str, Any]] = []
    target_shards = seg["target_shards"]

    if target_shards is None:
        # 1:1 parallel shard enrichment
        n_total = len(in_files)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for idx, inf in enumerate(in_files):
                outf = data_dir / f"train-{idx:05d}-of-{n_total:05d}.parquet"
                futs.append(ex.submit(_process_single_shard, inf, outf, seg["exclude_prefixes"]))
            for fut in futs:
                shard_stats.append(fut.result())
    else:
        # Read single/few files, enrich, and split cleanly into `target_shards`
        tables = [pq.read_table(inf) for inf in in_files]
        full = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        enriched, agg_stats = enrich_table(full, seg["exclude_prefixes"])
        n_rows = enriched.num_rows
        chunk = (n_rows + target_shards - 1) // target_shards
        for idx in range(target_shards):
            start = idx * chunk
            length = min(chunk, n_rows - start)
            if length <= 0:
                continue
            sub = enriched.slice(start, length)
            outf = data_dir / f"train-{idx:05d}-of-{target_shards:05d}.parquet"
            pq.write_table(sub, outf, compression="zstd")
            shard_stats.append(
                {
                    "file": outf.name,
                    "rows": sub.num_rows,
                    "size_bytes": outf.stat().st_size,
                    "sha256": sha256_file(outf),
                }
            )
        # Attach aggregated dataset/license breakdown to shard_stats[0]
        shard_stats[0].update(
            {
                "tokens": agg_stats["tokens"],
                "excluded_rows": agg_stats["excluded_rows"],
                "excluded_tokens": agg_stats["excluded_tokens"],
                "by_dataset_rows": agg_stats["by_dataset_rows"],
                "by_dataset_tokens": agg_stats["by_dataset_tokens"],
                "by_license_rows": agg_stats["by_license_rows"],
            }
        )

    total_rows = sum(s["rows"] for s in shard_stats)
    total_tokens = sum(s.get("tokens", 0) for s in shard_stats)
    excl_rows = sum(s.get("excluded_rows", 0) for s in shard_stats)
    excl_tokens = sum(s.get("excluded_tokens", 0) for s in shard_stats)

    by_ds_rows: collections.Counter[str] = collections.Counter()
    by_ds_tokens: collections.Counter[str] = collections.Counter()
    by_lic_rows: collections.Counter[str] = collections.Counter()
    for s in shard_stats:
        by_ds_rows.update(s.get("by_dataset_rows", {}))
        by_ds_tokens.update(s.get("by_dataset_tokens", {}))
        by_lic_rows.update(s.get("by_license_rows", {}))

    summary = {
        "repo_id": f"{HF_ORG}/{seg['repo_name']}",
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "excluded_rows": excl_rows,
        "excluded_tokens": excl_tokens,
        "by_dataset_rows": dict(by_ds_rows),
        "by_dataset_tokens": dict(by_ds_tokens),
        "by_license_rows": dict(by_lic_rows),
        "shards": [
            {
                "file": s["file"],
                "rows": s["rows"],
                "size_bytes": s["size_bytes"],
                "sha256": s["sha256"],
            }
            for s in shard_stats
        ],
    }

    (out_dir / "README.md").write_text(render_dataset_card(seg, summary), encoding="utf-8")
    (out_dir / "LICENSE.md").write_text(LICENSE_MD, encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[MATERIALIZED] {summary['repo_id']}: {total_rows:,} rows, {total_tokens:,} tok "
        f"(excluded {excl_rows:,} rows / {excl_tokens:,} tok), {len(summary['shards'])} shards -> {out_dir}",
        flush=True,
    )
    return summary


def upload_dataset_repo(out_dir: Path, repo_id: str, private: bool) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="dataset",
            num_workers=8,
        )
    else:
        # Upload metadata files first, then parquet shards in bounded commit batches
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="dataset",
            ignore_patterns=["data/*.parquet"],
            commit_message=f"Upload dataset card, LICENSE.md, and manifest for {repo_id}",
        )
        shards = sorted((out_dir / "data").glob("*.parquet"))
        batch_size = 10
        for start in range(0, len(shards), batch_size):
            batch = shards[start : start + batch_size]
            allow = [f"data/{p.name}" for p in batch]
            api.upload_folder(
                folder_path=str(out_dir),
                repo_id=repo_id,
                repo_type="dataset",
                allow_patterns=allow,
                commit_message=f"Upload shards {start + 1}-{start + len(batch)} of {len(shards)}",
            )
    info = api.dataset_info(repo_id=repo_id)
    print(f"[UPLOADED DATASET] {repo_id} @ {info.sha} (private={info.private})", flush=True)
    return str(info.sha)


def upload_model_repo(model_dir: Path, repo_id: str, private: bool) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    # Upload model weights & tokenizer files without touching source dir README or cluster-path manifest
    ignore = ["README.md", "merge_manifest.json", "*.lock", ".git*"]
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(
            folder_path=str(model_dir),
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=ignore,
            num_workers=8,
        )
    else:
        api.upload_folder(
            folder_path=str(model_dir),
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=ignore,
            commit_message=f"Upload {repo_id} BF16 weights and tokenizer",
        )
    api.upload_file(
        path_or_fileobj=MODEL_CARD_MD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add OpenEuroLLM/prelude-v0.1 model card",
    )
    info = api.model_info(repo_id=repo_id)
    print(f"[UPLOADED MODEL] {repo_id} @ {info.sha} (private={info.private})", flush=True)
    return str(info.sha)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--segments", nargs="*", default=[s["key"] for s in SEGMENTS])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--private", action="store_true", help="Create HF repos as private")
    ap.add_argument("--materialize", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--upload-model", action="store_true")
    args = ap.parse_args()

    selected = [s for s in SEGMENTS if s["key"] in args.segments]
    release_summary: dict[str, Any] = {"datasets": {}, "model": {}}

    if args.materialize:
        args.out_root.mkdir(parents=True, exist_ok=True)
        for seg in selected:
            summary = materialize_segment(seg, args.staging_root, args.out_root, args.workers)
            release_summary["datasets"][seg["repo_name"]] = summary

    if args.upload:
        for seg in selected:
            out_dir = args.out_root / seg["repo_name"]
            repo_id = f"{HF_ORG}/{seg['repo_name']}"
            sha = upload_dataset_repo(out_dir, repo_id, private=args.private)
            release_summary["datasets"].setdefault(seg["repo_name"], {})["hf_sha"] = sha

    if args.upload_model:
        model_repo = f"{HF_ORG}/prelude-v0.1"
        sha = upload_model_repo(args.model_dir, model_repo, private=args.private)
        release_summary["model"] = {"repo_id": model_repo, "hf_sha": sha}

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / "release_summary.json"
    summary_path.write_text(json.dumps(release_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote release summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
