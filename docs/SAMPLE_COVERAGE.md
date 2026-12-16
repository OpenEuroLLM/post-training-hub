# Real Prelude dataset subset qualification

Generated from the [retained metadata manifest](SAMPLE_MANIFEST.json), including exact revision/file pins, range hashes, row locators, sample digests and qualification receipts. Source revisions and historical caveats are in [UPSTREAM_AUDIT.md](UPSTREAM_AUDIT.md) and the [catalog inventory](../examples/catalog/dataset-inventory.json).

The run attempted all **48 catalog entries** and **48 named Propella components**. At least one pinned real subset was retained for **34/48 catalog entries** and **48/48 Propella components**, totaling **258 retained rows** (some sources appear in multiple provenance layers). Inaccessible historical artifacts and bounded-reader failures remain explicit below.

## Reproduce

```sh
uv run hub sample --output samples --mode acquire --workers 2
uv run hub sample --output samples --mode components
uv run hub sample --output samples --mode qualify
uv run hub sample --output samples --mode report
```

Use a separate `--output` directory per concurrent sampling campaign. Raw samples and their exact manifests stay under ignored `samples/`; no restricted source text is checked in. Public sources use anonymous access; gated sources use existing credentials only. A saved credential that cannot access a gated source is reported as HTTP 401, never replaced with fabricated rows.

## What the checks establish

- Every URL uses a full immutable HF revision and named file. Network readers reject ignored ranges before reading response bodies. Each request records byte offsets and SHA-256; retained sample bytes have their own digest. No digest is claimed for unseen full source files.
- A file sample normally transfers at most 32 MiB and retains at most three rows; component samples retain two. SWE-rebench has an explicit 64 MiB transfer/1 GiB decoder-memory cap and retains one trajectory at file row 65536 because its large Parquet pages exceed the standard cap. A midpoint JSONL window uses 1 MiB and records original byte offsets. The Propella inventory reads only bounded footers/source-name columns before targeted sampling, so rare components cannot borrow a parent sample's coverage.
- PyArrow samples small row groups; DuckDB disables prefetch and uses the same bounded filesystem to read pages of huge row groups. The page reader normally has a 256 MiB engine memory limit; the explicitly recorded SWE-rebench exception uses 1 GiB. Neither reader falls back to a full dataset download.
- Static, reviewed field dispositions feed strict canonicalization. Named preference views preserve both alternatives and votes; they are diagnostic views, not an automatic preference-to-SFT conversion. Dedicated RL/task schemas remain unsupported by the SFT adapter.
- Qualified rows exercise deterministic cleaning, structural exact-dedup observations (`dedup@2`), fixture-only benchmark overlap, explicit unknown LID, both simulated judges, verified sidecar joins, selection, and real CPU reference tokenization/masks. Dedup hashes complete canonical messages and tool definitions, preserving case, whitespace, roles, reasoning and tool-call arguments; it ignores source IDs and metadata. The old content-only `dedup@1` is no longer produced. Upstream `filter_pass=false` remains an explicit source rejection. Cleaning tests preserve intentional answer repetitions.
- Reference byte-tokenizer length limits can reject long-context examples; this is an actionable budget failure, not source corruption. The pinned Prelude consumer qualification is separate. Sample-qualified means only these sampled rows passed; it never means corpus-built, scientifically clean, license-approved or training-approved.

## Catalog outcomes

| Catalog entry | Acquisition | Diagnostic consumer outcomes |
|---|---|---|
| `agenttrove` | sampled | sample checks passed; preparation.length |
| `anti-degeneration-run3` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `dclm-baseline` | sampled | sample checks passed |
| `dolci-instruct-dpo-en` | sampled | sample checks passed |
| `dolci-instruct-sft-en` | sampled | sample checks passed; data.tool_association |
| `dolci-instruct-sft-translated` | sampled | sample checks passed |
| `dolci-think-rl7b` | sampled | distinct RL/task contract required |
| `dolci-think-sft-en` | partial | sample.limit: A requested range exceeds the cumulative sample byte budget.; cleaning_rejected |
| `dolci-think-sft-translated` | sampled | preparation.length |
| `euromultisynth-instruct-v0.1` | sampled | sample checks passed |
| `euromultisynth-parent` | sampled | sample checks passed |
| `exclude_tasks_run2_step150` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `finepdfs-eu35-replay` | sampled | sample checks passed |
| `ifeval-fi` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `intellect-3-sft` | sampled | sample checks passed; preparation.length |
| `klear_math_30k_en` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `klear_math_30k_fi` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `mtifeval-en` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `mtifeval-fi` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `nemotron-cascade-2` | sampled | data.empty_content |
| `nemotron-cc` | blocked | HTTP Error 401: Unauthorized |
| `nemotron-if-chat-v3` | sampled | data.empty_content |
| `nemotron-math-proofs` | sampled | data.no_target |
| `nemotron-specialized` | partial | sample.limit: A requested range exceeds the cumulative sample byte budget.; sample checks passed |
| `nemotron-terminal` | partial | sample.limit: A requested range exceeds the cumulative sample byte budget.; sample checks passed |
| `openeurollm-model-identity` | sampled | sample checks passed |
| `phase1` | sampled | sample checks passed |
| `phase2-lc` | sampled | sample checks passed; preparation.length |
| `phase2-safe` | sampled | sample checks passed |
| `phase2-short-think` | sampled | sample checks passed |
| `prelude-ratio-study` | sampled | sample checks passed |
| `prelude-reward-modeling` | sampled | sample checks passed |
| `prelude_rl_eu34_balanced` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `prelude_rl_eu34_think_weighted` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `prelude_rl_safety_cal_v2` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `propella-decontaminated` | sampled | sample checks passed |
| `propella-excellent-sft` | sampled | sample checks passed |
| `propella-langid` | sampled | sample checks passed |
| `safety_cal_v1` | blocked | Local historical artifact has no accessible immutable source on this CPU host. |
| `silo-sft-v1-en` | sampled | sample checks passed |
| `silo-sft-v1-eu-bridge` | sampled | sample checks passed |
| `smoltalk2-multiturn-if` | sampled | sample checks passed |
| `stack-v3` | blocked | HTTP Error 401: Unauthorized |
| `swe-rebench` | sampled | distinct RL/task contract required |
| `synth-long-context-sft` | sampled | preparation.length |
| `synthetic2` | sampled | preparation.length; sample checks passed |
| `ultradata-stack` | sampled | sample checks passed |
| `wildguardmix` | blocked | sample.http: HTTP 401 while reading the pinned file. |

## Every named Propella component

All component samples retain their rejected/diagnostic-only catalog status. They are never added to a production recommendation by this qualification.

| Component | Acquisition | Diagnostic consumer outcomes |
|---|---|---|
| `nemotron/multilingual_ja` | sampled | sample_qualified |
| `nemotron/multilingual_de` | sampled | sample_qualified |
| `nemotron/multilingual_it` | sampled | sample_qualified |
| `nemotron/multilingual_fr` | sampled | sample_qualified |
| `nemotron/multilingual_es` | sampled | preparation.length |
| `nemotron/chat` | sampled | sample_qualified |
| `nemotron/math` | sampled | sample_qualified |
| `nemotron/stem` | sampled | sample_qualified |
| `nemotron/code` | sampled | sample_qualified |
| `smoltalk2/OpenThoughts3_1.2M_think` | sampled | preparation.length |
| `smoltalk2/OpenThoughts3_1.2M_no_think_no_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_smollm3_smol_magpie_ultra_no_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_multilingual8_Qwen3_32B_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_multilingual_8languages_lang_5_no_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_everyday_convs_reasoning_Qwen3_32B_think` | sampled | sample_qualified |
| `smoltalk2/LongAlign_64k_Qwen3_32B_yarn_131k_think` | sampled | preparation.length |
| `smoltalk2/LongAlign_64k_context_lang_annotated_lang_6_no_think` | sampled | preparation.length |
| `smoltalk2/Mixture_of_Thoughts_science_no_think` | sampled | sample_qualified |
| `smoltalk2/OpenHermes_2.5_no_think` | sampled | sample_qualified |
| `smoltalk2/multi_turn_reasoning_if_think` | sampled | sample_qualified |
| `smoltalk2/s1k_1.1_think` | sampled | preparation.length |
| `smoltalk2/smolagents_toolcalling_traces_think` | sampled | sample_qualified |
| `smoltalk2/hermes_function_calling_v1_no_think` | sampled | data.type |
| `smoltalk2/aya_dataset_Qwen3_32B_think` | sampled | sample_qualified |
| `smoltalk2/tulu_3_sft_personas_instruction_following_no_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_smollm3_smol_summarize_no_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_smollm3_smol_rewrite_no_think` | sampled | sample_qualified |
| `smoltalk2/smoltalk_smollm3_explore_instruct_rewriting_no_think` | sampled | sample_qualified |
| `smoltalk2/table_gpt_Qwen3_32B_think` | sampled | sample_qualified |
| `smoltalk2/table_gpt_no_think` | sampled | sample_qualified |
| `smoltalk2/xlam_traces_no_think` | sampled | data.unknown_field |
| `dolci/train` | sampled | sample_qualified |
| `opb/train` | sampled | sample_qualified |
| `orca/open_domain_qa` | sampled | sample_qualified |
| `orca/follow_up` | sampled | sample_qualified |
| `orca/code_` | sampled | sample_qualified |
| `orca/mcq` | sampled | sample_qualified |
| `orca/creative_content` | sampled | sample_qualified |
| `orca/text_extraction` | sampled | sample_qualified |
| `orca/rc` | sampled | sample_qualified |
| `orca/rag` | sampled | sample_qualified |
| `orca/text_modification` | sampled | sample_qualified |
| `orca/fs_cot_flow` | sampled | sample_qualified |
| `orca/struct2text_flow` | sampled | sample_qualified |
| `orca/brain_teaser` | sampled | sample_qualified |
| `orca/fermi` | sampled | sample_qualified |
| `orca/text_classification` | sampled | sample_qualified |
| `orca/analytical_reasoning` | sampled | sample_qualified |

## Remaining limits

The sample population deliberately covers multiple formats and source schemas, first/late shards where feasible, tools, preference alternatives, code, text and representative languages. It does not establish full 35-language or all-config coverage for every corpus. A successful subset cannot prove absence of late-shard schema drift; local regression tests inject that drift and verify failure. Local historical RL/safety pools, inaccessible gated data, and readers that exceed their explicit budget need a supplied retained subset or a separately reviewed acquisition policy. No historical missing evidence has been reconstructed from current defaults.
