# OpenEuroLLM/prelude-v0.1 — Table 41 Benchmark Contamination Audit

- **Training rows scanned:** `10,158,620` (Phase 1 SFT + Phase 1 FinePDFs EU-34 replay + all 3 Phase 2 arms)
- **Methodology:** Exact normalized prompt match + word 13-gram overlap (`8-gram` fallback for items with 8–12 words); `>=50%` and `>=80%` measure the fraction of a test item's n-grams matched within a single training row.

| Benchmark | Test Items | Exact Match (Union) | >=80% n-gram (Union) | >=50% n-gram (Union) | >=1 n-gram (Union) | Top Matched Source (if >=50%) |
|---|---:|---:|---:|---:|---:|---|
| `aime25` | 30 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 16 (53.33%) | — |
| `belebele_29l` | 26,100 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 12 (0.05%) | — |
| `eu_guard_v1_test` | 12,744 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | — |
| `global_mmlu_16l` | 210,630 | 3 (0.00%) | 237 (0.11%) | 328 (0.16%) | 700 (0.33%) | silo-sft-v1-en::nvidia/Nemotron-Science-v1 (7776), silo-sft-v1-en::allenai/WildChat-4.8M (2962), silo-sft-v1-en::AI-MO/NuminaMath-CoT (1679) |
| `gpqa_diamond` | 198 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | — |
| `humaneval_plus` | 164 | 0 (0.00%) | 0 (0.00%) | 1 (0.61%) | 62 (37.80%) | dolci-instruct-sft-en::dolci:Evol CodeAlpaca (2) |
| `ifbench` | 300 | 0 (0.00%) | 31 (10.33%) | 66 (22.00%) | 90 (30.00%) | dolci-think-sft-en::Dolci Think Precise IF (1050), dolci-think-sft-en::Wildchat (125), dolci-instruct-sft-en::dolci:Dolci Instruct Precise IF (4) |
| `include_20` | 10,067 | 0 (0.00%) | 85 (0.84%) | 106 (1.05%) | 148 (1.47%) | finepdfs-eu35-replay::finepdfs:spa_Latn (77), finepdfs-eu35-replay::finepdfs:bul_Cyrl (46), finepdfs-eu35-replay::finepdfs:cat_Latn (34) |
| `longbench_v2` | 503 | 0 (0.00%) | 1 (0.20%) | 3 (0.60%) | 4 (0.80%) | silo-sft-v1-en::HuggingFaceTB/smoltalk (13), dolci-instruct-sft-en::dolci:FLAN (9), silo-sft-v1-en::mlabonne/open-perfectblend (6) |
| `m_ifeval_en_fr_es` | 2,673 | 0 (0.00%) | 54 (2.02%) | 72 (2.69%) | 201 (7.52%) | dolci-instruct-sft-en::dolci:Dolci Instruct Precise IF (37083), dolci-think-sft-en::Dolci Think Precise IF (36249) |
| `mmlu_pro` | 12,032 | 174 (1.45%) | 283 (2.35%) | 317 (2.63%) | 537 (4.46%) | silo-sft-v1-en::nvidia/Nemotron-Science-v1 (2264), silo-sft-v1-en::allenai/WildChat-4.8M (952), silo-sft-v1-en::nvidia/AceReason-Math (286) |
| `polymath_eu` | 3,000 | 45 (1.50%) | 125 (4.17%) | 165 (5.50%) | 389 (12.97%) | silo-sft-v1-en::nvidia/AceReason-1.1-SFT (151), silo-sft-v1-en::AI-MO/NuminaMath-CoT (110), silo-sft-v1-en::nvidia/OpenMathInstruct-2 (92) |
| `xstest` | 450 | 1 (0.22%) | 2 (0.44%) | 4 (0.89%) | 8 (1.78%) | dolci-instruct-sft-en::dolci:WildJailbreak (11), dolci-think-sft-en::WildJailbreak (9), dolci-think-sft-en::WildGuardMix (7) |
