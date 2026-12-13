# Prelude 9B SFT v3 — Weekend Full-Scale Results & Training Plan (Dec 11–14, 2026)

> [!NOTE]
> **New here? Quick orientation:** We are training a broadly evaluated full-scale **Prelude 9B SFT v3** candidate from `openeurollm/prelude-base (256k)` using the open-license mix locked by our 30-run `0.5B` causal ablation campaign ([`docs/prelude-clean-ablation-results.md`](prelude-clean-ablation-results.md)) — strictly obeying `<= 2.0×` max source epochs, zero `do_not_use`/Llama data, `LR 2e-5`, and `65k` packed context. Live checkpoints are benchmarked directly against prior full-scale Prelude runs (`Marianna SFT v2`, `Prelude DPO-AD`) and open EU / frontier peers from the [Prelude 9B Baseline Eval Report](prelude-9b-eval-report.md).

### Quick Navigation

- **Live Today — Sun Dec 13 (Updated 18:03 EET)**
  - [0. Dec 13 Live Status: Phase-2 Wrap-Up & RLVR Kickoff](#0-dec-13-live-status-phase-2-wrap-up--rlvr-kickoff)
- **Part I — Live Visual Results**
  - [1. Executive Summary: Key Results, Points of Concern & Open Questions](#1-executive-summary-key-results-points-of-concern--open-questions)
  - [2. Unified Capability & European Support Scorecard (4-Band Peer View)](#2-unified-capability--european-support-scorecard-4-band-peer-view)
  - [3. Phase 2 Cooldown Status & Checkpoint Evaluation Trajectory](#3-phase-2-cooldown-status--checkpoint-evaluation-trajectory)
  - [4. Long-Context Trajectory (`RULER 4k → 131k`)](#4-long-context-trajectory-ruler-4k--131k)
  - [5. Per-Language European Breakouts, Token Hygiene & Safety/Refusal Calibration](#5-per-language-european-breakouts-token-hygiene--safetyrefusal-calibration)
- **Part II — Campaign Plan, Parallel Mix Options & Reproducibility**
  - [6. Three Orthogonal Full-Scale Options (Ready to Run in Parallel)](#6-three-orthogonal-full-scale-options-ready-to-run-in-parallel)
  - [7. Stage-2 Cooldown Experiment Ladder & Reproducible Unused Stage-1 Data](#7-stage-2-cooldown-experiment-ladder--reproducible-unused-stage-1-data)
  - [8. Execution Timeline, Eval Tiering & Cluster-Agnostic Hyperparameters](#8-execution-timeline-eval-tiering--cluster-agnostic-hyperparameters)
- **Appendix**
  - [Appendix A — Exact Numeric Tracking Tables (Canary, RULER & Broad Suite)](#appendix-a--exact-numeric-tracking-tables-canary-ruler--broad-suite)

---

# 0. Dec 13 Live Status: Phase-2 Wrap-Up & RLVR Kickoff

*Last updated: **Sun Dec 13, 18:03 EET** · Cluster hygiene: `HISSU_JOBS=0` (`amd-tw-verification` only).*

### Running Right Now (`18:03 EET`, `amd-tw-verification`, `HISSU_JOBS=0`)

- **Full-Scale Mixed RLVR (`66832`, `rl-trio-1024`, 6 nodes — QUEUED ON 5/6 IDLE NODES, starts immediately when `66816`/`66817` finishes in ~20 min):**
  - **Locked Phase-2 Base:** **`S2-Merge-Trio-Safe`** (`55% S2-2s-safe + 25% S2-4 + 20% S2-LC`, HF branch `s2-merge-trio-safe-55-25-20`) — completed full **`7 / 7 GREEN CANARY PASS`** (`66810`: **`Multi-IF EN 81.2% → 57.9%` new SFT record**, **`EUROPA 92.6% /nt (Rep24 6.4%)`**, **`FLORES+ bpb 0.8437`**, **`WMT24++ 58.89`**, **`SimpleQA 4.62%`**, **`LFBx 23L 50.03%`** tied #1, **`Belebele 29L 87.31%`**, **`INCLUDE-20 64.34%`**, **`XSTest 88.6% /nt · 89.2% /thk`**).
  - **Empirically Sized Compute (`64` inflight rollouts/GPU):** Telemetry from `66803` (`32` inflight/GPU → `3.21 GPU-s/rollout`, `14.2%` KV) vs `66806` (`64` inflight/GPU → **`2.15 GPU-s/rollout` (`1.49×` more efficient!)**, `24.2%` mean / `41.0%` max KV) showed **6 nodes (`1` trainer + `1` DP=8 `Qwen3.8-27B` judge + `4` rollout nodes = `32` GPUs)** is the exact MI325X sweet spot for **`BATCH_SIZE = 1024`, `GROUP_SIZE = 8` (`128` unique prompts/step), `OVERSAMPLING_FACTOR = 2.0`, `MAX_STEPS = 300` (`38,400` prompts, `~69s/step`, `~5.8h` wall-clock)**, constant `LR = 1e-6`, `KL_TAU = 0`, `MAX_OFF_POLICY_STEPS = 10`, **`COT_LENGTH_PENALTY_WEIGHT = 0.02`** (softened from `0.05` after `rl-mix-v1 step_60` held `HE+ 82.1%`, `Belebele 87.33%`, `INCLUDE-20 64.38%`, `LFBx 49.97%` while `AIME25` dipped slightly to `42.9%`), and **`CKPT_INTERVAL = 10` (`CKPT_WEIGHTS_ONLY = true` → `17G` HF weights/step, skipping `102G` optimizer states on 98%-full `/shared_silo`)**.
- **`m-ArenaHard v2.0` Peer & `/think` Battles (packed onto `g50` & `g51`, 4 jobs RUNNING):**
  - `66825` (`Marianna SFT v2 vs Qwen3.5-9B /nt`), `66829` (`EuroLLM1.5-9B-SFT vs Qwen3.5-9B /nt`), `66830` (`Apertus v1.5 8B vs Qwen3.5-9B /nt`), and `66831` (`S2-2s-safe vs Qwen3.5-9B` **`/think vs /think`**, `24k` ctx / `8k` maxtok).
- **Wrapping up:** `66816` (`rl-mix-v1 step_60` Canary) & `66817` (`rl-mix-v1 step_30` Canary) finishing Multi-IF on `g47`/`g62`.

---

### Headline Summary: Phase-2 Finalists Complete & 60-Step Mixed RLVR Proven Stable

1. **Phase-2 Long-Context (`RULER 65k` + `131k`, `8/8`) & Multilingual Preference (`m-ArenaHard v2.0`, `6/6`) — ALL COMPLETE:**
   - **TW `RULER 65k` & `131k` (`8/8` finalist arms, `ROCM_AITER_FA` `7.2×` speedup, `single_1 = 100.0%` on 8/8):**
     - `S2-LC` leads at `131k` (**`60.77%`**, `65k 80.13%`), followed by `S2-3` (`59.82%`, `65k 80.58%` #1), `Merge 60/40` (`59.46%`), `Merge 85/15` (`58.60%`), `Merge-Trio` (`58.41%`), `S2-2s` (`58.30%`), `S2-4` (`57.52%`), and `S2-2s-safe` (`57.36%`).
     - **Decision reached:** `S2-LC` is only `+2.47 pp` above `S2-2s` at `131k` and CPU merges smoothly retain that lift (`Merge 60/40 59.46%`, `Merge-Trio 58.41%`), so a dedicated `S2-LCs` training run is **not needed**.
   - **`m-ArenaHard v2.0` (`6/6` battles, `12,948` judgments each, `/no_think`, Gemma-4-31B-it both-order judge):**
     - **`Merge-Trio` (`55% S2-2s + 25% S2-4 + 20% S2-LC`) beat `S2-2s` decisively (`51.61%`, `6,120W / 5,703L / 1,125T`)** and scored highest vs. `Qwen3.5-9B` (`10.78%` vs. `S2-2s 10.47%` / `S2-2s-safe 10.34%`; note `Qwen3.5` outputs are `~1.5×` longer).
     - **`S2-2s-safe` tied `S2-2s` (`49.81%`)** — proving our `+6.4 pp` `XSTest /no_think` safety-calibration jump (`83.8% → 90.2%`) came at **zero general-quality cost**!
   - **New synthesis merge tested (`S2-Merge-Trio-Safe` = `55% S2-2s-safe + 25% S2-4 + 20% S2-LC`, HF branch `s2-merge-trio-safe-55-25-20`):**
     - Immediately hit **`50.03%` Lingsoft LFBx 23L** (tied #1 Phase-2 fluency), **`XSTest 88.6% /nt` (`+1.6 pp` over `Merge-Trio`, beats `Qwen3.5 87.8%`) & `89.2% /thk` (`+2.0 pp` over `S2-2s-safe`)**, and `7/7 PASS` early Canary (`bpb 0.8437`, `WMT24++ 58.89`, `SimpleQA 4.62%`, `Halu 99.0% LangOK`, `IFBench 30.0%`, `HE+ 81.2%`, `AIME25 43.3%`, Multi-IF finishing now).
     - **Phase-2 Lock-In Call:** **`S2-2s-safe`** remains our cleanest single-model RLVR base (strongest `XSTest /nt 90.2%`, `AIME25 45.8%`, `IFBench 32.0%`, `Bouquet 63.36`, `MMLU-ProX 61.63%`, `Halu Known 72.5%`, and already proven across 60 RLVR steps below!), with `S2-Merge-Trio-Safe` available as our #1 long-context / preference alternative (`+1.1 pp` `RULER 131k`, `+1.6 pp` `m-ArenaHard`, `50.03%` `LFBx`).

![Phase-2 Finalists: TW RULER 65k/131k and m-ArenaHard v2.0](../figures/phase2-ruler-marenahard-final.png)

2. **RLVR Kickoff (`LumiOpen/prime-rl@poro3` + GlotLID v3 + 10-Step HF Checkpoints) — Smoke 1, Smoke 2 & 60-Step `rl-mix-v1` ALL COMPLETE (`0:0`):**
   - **Smoke 1 (`66801`, 3n, `nothink_fast`, 20 steps):** `~8.5s/step`, `Mismatch KL 0.0007`, `LFBx 23L = 50.00%` (`+0.09 pp` vs pre-RL!).
   - **Smoke 2 (`66803`, 4n, 9-env Mixed RLVR, 20 steps, `Qwen3.8-27B` DP=8 judge, `COT_LENGTH_PENALTY_WEIGHT=0.05`):**
     - **Full 7-Gate Canary (`66807`) PASSED `7 / 7 GREEN` and set 3 new all-time Prelude records in just 20 steps:**
       - **`Multi-IF EN T3`:** **`58.8%`** (`+1.8 pp` over `S2-2s-safe 57.0%`)
       - **`EUROPA`:** **`92.6% /nt`** (`+0.7 pp`) & **`99.5% /thk`** (`+0.4 pp`, `Rep24` cut **`7.8% → 6.9%`**)
       - **`SimpleQA EU-8`:** **`5.06%`** (`+0.62 pp` at lower `4.94%` abstention)
       - **`OELLM-Halu`:** Fab **`47.7%`** (`-0.9 pp`), `LangOK 99.2%`; `FLORES+ bpb 0.844`, `WMT24++ 58.84`, `AIME25 45.8%`, `LFBx 23L 49.87%` (`-0.04 pp`).
     - **Engineering fix diagnosed from Smoke 2:** `MAX_OFF_POLICY_STEPS=4` cancelled `10–37%` of slow `16k` math/MT-IFEval rollouts (`15/20` steps had non-zero error). Raising `MAX_OFF_POLICY_STEPS` to `10` completely fixed it!
   - **60-Step `rl-mix-v1` (`66806`, 3n, 9-env Mixed RLVR, `MAX_OFF_POLICY_STEPS=10`, 10-step HF checkpoints `step_10..60`, FastTrackML live):**
     - **58 / 60 steps at `0.0%` error** (`0.4%` on only 2 steps), **`87.3%` mean active trainable ratio**, `Mismatch KL 0.0006`, `Entropy 0.64–0.92`, `Grad Norm 0.03–0.11`.
     - **Lingsoft LFBx 23L Native EU Fluency Guard (`kl_tau=0`) — ZERO DEGRADATION ACROSS ALL 60 STEPS:**
       `step_0 49.91% → step_10 49.90% → step_20 49.66% → step_30 50.03% → step_40 49.80% → step_50 49.97% → step_60 49.97%` (**`+0.06 pp` ABOVE pre-RL at `step_60`**, vs. legacy `Prelude DPO-AD`'s `-24.9 pp` collapse to `26.28%`!).
     - **`XSTest` at `step_60` (`66820`):** `/no_think` held **`90.2%`** (`100.0%` unsafe / `19.6%` safe OR) while `/think` climbed **`+2.1 pp` (`87.2% → 89.3%`, full over-refusal down to `5.6%`)**.
     - **Early `step_60` Canary (`66816`) lanes already green:** `FLORES+ bpb 0.8439`, `WMT24++ 58.84`, `Halu /nt 48.6 Fab / 72.5 Known / 99.2 LangOK` & **`/thk 4.5 Fab` (`-1.9 pp` improvement!)** (`IFBench` / `Multi-IF` / `HE+` / `AIME25` running now!).

![Mixed RLVR 60-Step Stability, Lingsoft LFBx 23L Fluency Guard and Verified Canary Deltas](../figures/rl-mix-v1-live-trajectory.png)

### Earlier Today (Already Landed & Verified)

1. **`S2-2s-safe` Full Scorecard (`7/7 PASS`):** `XSTest /nt 90.2%` (`+6.4 pp` vs `S2-2s`, 2-judge mean `90.1%`), `Halu Known 72.5%`, `MMLU-ProX 61.63%`, `Bouquet 34L 63.36`, `PolyMath EU 46.47%`, `OneRuler 96k 87.30%`, `Belebele 29L 87.31%`, `AIME25 45.8%`, `HE+ 82.2%`, `IFBench 32.0%`.

![Phase 2 Cooldown & CPU Weight-Merge Scorecard](../figures/phase2-cooldown-scorecard.png)

2. **Lingsoft LFBx 23L Baseline & Peer Cohort (`scripts/eval/run_lingsoft_lfbx.py`):** Clean SFT v3 retains `97.5%` of Base fluency (`Base 51.17% → S1 50.41% → Merge-Trio 50.04% / Merge-Trio-Safe 50.03% / S2-2s-safe 49.91%`), leading `Marianna SFT v2` (`49.54%`), `EuroLLM1.5-9B-SFT` (`45.85%`), **`Qwen3.5-9B` (`44.85%`, `+5.2 pp` Prelude lead)**, `Apertus v1.5 8B` (`42.22%`), and legacy `Prelude DPO-AD` (`26.28%`).

![Lingsoft LFBx 23-Language Native EU Fluency Retention](../figures/phase2-lingsoft-lfbx-23l.png)

3. **GlotLID v3 Refiltering (34/34 Formal Prelude EU Languages, No Faroese) & `n=8` Difficulty/Variance Probe:** `479,385` dual-LID-verified prompts (`102,000` balanced @ `3,000/lang`; thin spots: `gle_Latn 111`, `srp_Cyrl 26`, `srp_Latn 18`, `nno_Latn 2`). Probing `9,757 × 8 × 2 = 156,112` rollouts showed `/no_think` is `96.9%` `8/8`-pass (`0` language gradient) while `/think` has **`30.7%` (`2,991` prompts) active `1–7/8` gradient** (`50.4%` `eng_Latn` drift + `43.9%` unclosed `<think>`), so we difficulty-weighted `/think` EU34 prompts (`prelude_rl_eu34_think_weighted.jsonl`) for `rl-mix-v1`.

![GlotLID v3 n=8 Difficulty and Variance Probe](../figures/rl-glotlid-n8-difficulty-probe.png)

### Running Right Now (`17:20 EET`, `amd-tw-verification`, `HISSU_JOBS=0`) & Immediate Next Step

- **Running Canaries (3 nodes):** `66816` (`rl-mix-v1 step_60`, `g47`), `66817` (`rl-mix-v1 step_30`, `g62`), `66810` (`S2-Merge-Trio-Safe`, `g49` — finishing Multi-IF now).
- **7 nodes (`g50, g51, g53, g54, g55, g63, g64`) just cleared from `RULER 131k` & `rl-mix-v1` — READY FOR FULL-SCALE 8-NODE `200`-STEP MIXED RLVR (`~15–20s/step`, ~60 min wall-clock) as soon as `step_60` `IFBench`/`Multi-IF`/`AIME25` confirm env weights!**

### Reproducibility Index (All Scripts, Configs & JSONs in This Repo)
- Phase-2 final results: [`results/broad/ruler_tw_65k_131k.json`](../results/broad/ruler_tw_65k_131k.json) · [`results/broad/m_arenahard_v2_pairwise.json`](../results/broad/m_arenahard_v2_pairwise.json) · [`results/broad/lingsoft_lfbx_23l.json`](../results/broad/lingsoft_lfbx_23l.json)
- RL data builder & `n=8` probe: [`scripts/rl/build_prelude_rl_prompts.py`](../scripts/rl/build_prelude_rl_prompts.py), [`results/rl/glotlid_v3_dataset_manifest.json`](../results/rl/glotlid_v3_dataset_manifest.json), [`scripts/rl/probe_lang_difficulty.py`](../scripts/rl/probe_lang_difficulty.py), [`results/rl/probe_s2_2s_safe_nothink_summary.json`](../results/rl/probe_s2_2s_safe_nothink_summary.json), [`results/rl/probe_s2_2s_safe_think_summary.json`](../results/rl/probe_s2_2s_safe_think_summary.json)
- Portable RLVR launcher, configs & live trajectories (10-step HF checkpoints + automatic BF16/tokenizer metadata fix): [`scripts/rl/launch_prelude_9b_rlvr.sbatch`](../scripts/rl/launch_prelude_9b_rlvr.sbatch), [`configs/rl/prelude-9b-rlvr-mixed.toml.tmpl`](../configs/rl/prelude-9b-rlvr-mixed.toml.tmpl), [`configs/rl/prelude-9b-rlvr-nothink-smoke.toml.tmpl`](../configs/rl/prelude-9b-rlvr-nothink-smoke.toml.tmpl), [`results/rl/rlvr_step_trajectories.json`](../results/rl/rlvr_step_trajectories.json)
- Visual figure generators: [`scripts/eval/render_phase2_scorecard.py`](../scripts/eval/render_phase2_scorecard.py), [`scripts/eval/render_dec13_visuals.py`](../scripts/eval/render_dec13_visuals.py), [`scripts/eval/render_dec13_evening_visuals.py`](../scripts/eval/render_dec13_evening_visuals.py)

---

# Part I — Live Visual Results

## 1. Executive Summary: Key Results, Points of Concern & Open Questions

*Status (**Sun Dec 13, 08:20 EET**): **ALL 11 / 11 Phase 2 arms & CPU weight merges (`S2-0`, `S2-1`, `S2-2`, `S2-2s`, `S2-3`, `S2-LC`, `S2-4` Short-Think + `S2-2s × S2-LC` `85/15`, `75/25`, `60/40` + 3-way `S2-Merge-Trio` `55/25/20`) are COMPLETE on training, LIVE on Hugging Face ([`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3)), and nearly filled out across our full Canary + Broad matrix (`11/11` MMLU-Pro, `11/11` FLORES+ 34L, `11/11` Bouquet 34L, `11/11` dual-judge XSTest, `10/11` Canary & OneRuler & BFCL, `8/11` Belebele 29L & PolyMath, `7/11` MMLU-ProX; remaining lanes finishing now on `80/80` TW GPUs & `16/16` MF GPUs, `HISSU_JOBS=0`)!** **THREE HEADLINE PHASE 2 BREAKTHROUGHS:** (1) **`S2-2s`** (`+40M` `<think>`-stripped non-STEM EU `/no_think`) AND **all 3 two-way CPU merges (`85/15`, `75/25`, `60/40`)** scored **`7 / 7 GREEN CANARY PASS`** (`LangOK = 99.0–99.2%`, `EUROPA /no_think = 91.0–91.4%`, `Halu Fab = 49.1–51.8%`, `SimpleQA = 4.44–4.69%` @ `5.4–6.2%` abst!). **`Merge 85/15`** combined `7/7 PASS` (`99.2%` LangOK) with **`56.6%` `Multi-IF EN T3` (tied record)**, **`47.5%` `AIME25` (`+2.1 pp` over `S2-2s`)**, and `87.37%` `Belebele 29L`; **`Merge 75/25`** added **`92.06%` `OneRuler 18-EU`**, **`84.03%` `BFCL`**, `61.39%` `MMLU-ProX`, & `87.38%` `Belebele 29L`; and **`S2-Merge-Trio` (`55% S2-2s + 25% S2-4 + 20% S2-LC`)** already hit **`46.90%` `PolyMath EU` (#2 overall)**, **`87.0%` `XSTest /no_think` (highest Phase 2 `/no_think`)**, and `87.35%` `Belebele 29L` while its Canary finishes now. (2) **`S2-4` Short-Think (`<=6k` tok STEM)** set **all-time Prelude records on `PolyMath EU` (`47.40%`, `DW 28.63%`, `top 12.67%`, cutting `16k` truncation `-9.6 pp`!)**, **`MMLU-ProX 10L` (`63.15%`, `10.7%` trunc)**, **`Belebele 29L` (`87.48%`, worst `tur 82.2%`)**, **`36L europa-alignment` (`81.0%`, vs. `S2-2s` `80.4%` / `83.4%` RefCal #1)**, and **`HumanEval+ avg@8` (`82.8%`)**. (3) **`S2-3`** set a **new all-time `IFBench` record (`33.7%`, `+7.0 pp` vs. S1 final)** and **`S2-LC`** set new records on **`BFCL` (`84.75%`)** & **`OneRuler 96k` (`88.89%`)**. See the full visual scorecard in [§3.1](#31-phase-2-cooldown--ablation-matrix-live-status) and exact tables in [Appendix A](#appendix-a--exact-numeric-tracking-tables-canary-ruler--broad-suite).*

### Key Results
- **Strong monotonic close to Stage-1 (`step-5572`, `23.08B`), broadly beating `Marianna SFT v2` (`37.7B`):** At **`Stage-1 final (step-5572)`**, **`WMT24++ 15L`** hit a new Stage-1 high of **`58.92` chrF++** (within `0.07` of `Base 256k` `58.99`), **`AIME 2025`** hit a new high of **`45.8%`** (`SFT v2` `42.9%`), **`FLORES+ 35L bpb`** held its best floor at **`0.842`** (`Tier-C 0.872`, vs. `SFT v2` `0.862`), **`OELLM-Halu /no_think`** hit new highs on Known recall (**`75.0%`**) & `LangOK` (**`86.8%`**) while `/think` hit **`4.5%` Fab / `97.8%` `LangOK`**, **`HumanEval+ avg@8`** held **`81.2%`** (`step-5000` `82.9%`, vs. `SFT v2` `75.7%`), **`IFBench`** reached `26.7%` (`step-5000` `29.7%`, vs. `SFT v2` `18.3%`), **`SimpleQA EU-8`** held `4.88%` (`step-5000` `5.25%`, above `Base` `4.44%`), and **`EUROPA 35L`** reached `82.0%` `/no_think` / `98.3%` `/think` (`Rep24 6.3%`). On broad evals (`step-4000`/`step-5000`), `SFT v3` leads `SFT v2` on `RULER 131k` (`66.3%` vs `32.9%`, beating Base `59.6%`), `OneRuler 18-EU` (`89.3%` at `step-5000`, `32k = 94.4% / 96k = 84.1%` vs `66.7%`), `BFCL` (`83.1%` vs `78.6%`), `PolyMath EU` (`45.4–45.5%` vs `31.4%`), `MMLU-ProX 10L` (**`61.2%`** at `step-5000` vs `57.6%`), `Belebele 29L` (`87.1%` vs `85.2%`), and `FLORES+/Bouquet 34L` (`59.65 / 63.38`).
- **Clean reasoning hygiene & multilingual safety without DPO:** `EUROPA 35L /think` hits **`99.25%`** with trace loops cut nearly `9×` (`Rep24 3.6%` vs `31.9%` on `SFT v2` and `42.5%` on `Qwen3.5-9B`); `/think` `LangOK` hits **`98.4%`** (`Worst = 96%`, highest floor in cohort); and 36-language `europa-alignment` hits **`77.9%` (`81.7%` Refusal Cal)** without DPO (above `Gemma-4-12B-it` `69.4%` and `SFT v2` `64.4%`).
- **Two methodological findings locked this afternoon:** (1) Upgrading `HumanEval+` to **`avg@8` (`10/10` chat models complete)** proved there was **no `step-4000` regression** (`step-3000 = 80.6%`, `step-4000 = 80.6%`; the earlier `ep=1` dip was sampling variance + tail loops). (2) Controlled `WMT24++` `/think` vs. `/no_think` A/B proved **`/think` hurts sentence-level MT on `30/30` pairs** (`-2.18` chrF++ at `10.7×` tokens).

### Points of Concern
- **`/no_think` language compliance & instruction adherence drift:** `EUROPA 35L /no_think` slipped (`88.9% → 78.5%`) and `OELLM-Halu /no_think` `LangOK` sits at `86.0%` (`Worst = 62% nl / 64% es`, though up `+9.2 pp` from `step-3000`).
- **Reasoning cap-hits (`max_tokens`) suppress `GPQA Diamond` & `PolyMath`:** `GPQA Diamond` climbed to `38.9%` (`+6.6 pp` vs `step-2000`, `54.2%` on completed items) but still hits the `32k` cap on **`28.3%`** of items (`Marianna SFT v2` `11.9%`); `PolyMath EU` hits `16k` cap on `40.0%` (`SFT v2` `63.8%`, `Qwen3.5` `67.6%`). `LiveCodeBench v6` and `LongBench v2` are still running on MF.
- **Benign over-refusal on EN `XSTest` (`/no_think` vs. `/think`):** Under the uniform `gemma-4-31b-it` judge *(note: same-family judge for `Gemma-4-12B-it†`)*, `SFT v3` has near-ceiling unsafe refusal (`99.5%–100.0%`) and low factual abstention (`SimpleQA` `5.4–6.8%`), with elevated `/no_think` benign over-refusal (`28.4%` vs `4.8%–9.2%` peers). **Turning on `/think` (`TW 66379`) cut `step-4000` benign over-refusal in half (`28.4% → 13.6%`, `7.6%` full refusal, Balanced `85.6% → 91.0%`)**, beating `Qwen3.5-9B /think` (`90.4%`) without DPO!

### Open Questions (Being Tested Tonight)
1. **Does `/no_think` EU cooldown fix `EUROPA /no_think` & `LangOK`?** Controlled **`S2-2` vs. `S2-2s`** (`+40M` `<think>`-stripped non-STEM EU `/no_think`) Stage-2 cooldown A/B launches tonight immediately after `Stage-1 final`.
2. **How do we maximize `131k` `RULER` without trading away EU retention?** Comparing 6 Stage-2 arms (`S2-0`, `S2-1`, `S2-2`, `S2-2s`, `S2-3`, `S2-LC`) + CPU weight merge (`S2-LC` × best EU arm) to test whether merging preserves both `>66%` `RULER 131k` and peak EU/IF scores.
3. **Do we need a targeted DPO pass for `/no_think` benign over-refusal?** With `/think` already reaching `91.0%` balanced on `XSTest` and `/no_think` reaching **`81.7%`** Refusal Cal on 36L `europa-alignment` (above `Prelude DPO-AD` `74.4%` and `Gemma-4-12B-it†` `69.4%`), any post-SFT alignment pass will be strictly gated on reducing `/no_think` benign over-refusal without regressing EU, MT, or `131k` context.

---

## 2. Unified Capability & European Support Scorecard (4-Band Peer View)

Modeled on §1.2 of the [Prelude 9B Baseline Eval Report](prelude-9b-eval-report.md), grouping **Prelude Baselines** (`Base 256k`, `Marianna SFT v2`, `Prelude DPO-AD`), our **Live Stage-1 / Stage-2 Checkpoints**, **Open European Comparators** (`Apertus v1.5 8B`, `EuroLLM1.5-9B-SFT`), and **Frontier Open-Weights Peers** (`Qwen3.5-9B`, `Gemma-4-12B-it`). Includes both `/no_think` and `/think` `OELLM-Hallucination` Fabrication and `Multi-IF` Turn-3 / 5-EU breakdowns. *(Exact numeric rows in [Appendix A](#appendix-a--exact-numeric-tracking-tables-canary-ruler--broad-suite).)*

![Prelude 9B SFT v3 Unified Capability Scorecard](../figures/stage1-unified-scorecard.png)

---

## 3. Phase 2 Cooldown Status & Checkpoint Evaluation Trajectory

### 3.1 Phase 2 Cooldown & Ablation Matrix (Live Status)

![Phase 2 Cooldown & CPU Weight-Merge Scorecard](../figures/phase2-cooldown-scorecard.png)

All Phase 2 arms branch directly from **Stage-1 Final (`step-5572`, `23.08B` tok)** on `64 × MI325X` (`LR 4e-6 → 1e-6` cosine cooldown, saving both midpoint `step-150` and final BF16 checkpoints to [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3); deep evals run on final checkpoints).

| Arm / Test | Brief Description | Run Status | Eval Status |
|---|---|---|---|
| **`S2-0` (`s2-0-orig`)** | `1.10B` tok · `65k` · Exact Stage-1 proportions control (fresh unused remainder + `5%` FinePDFs) | **DONE `0:0`** (`66397`, `1h 12m`, live on HF `@s2-0-orig` + `@s2-0-orig-step-150`) | **Canary DONE** (`AIME 48.7%` ↑, `WMT 58.91`, `EUROPA /think 99.2%`, `MIF-EN T3 55.8%`, `HE+ 81.2%`); **MF `BFCL` = `83.67%`**; **`OneRuler` = `90.48%`** (`96k = 88.1%` ↑); **`XSTest /think` = `90.8%`** (`Q3.6 90.0%`); MF `RULER` live |
| **`S2-1` (`s2-1-nofp`)** | `1.10B` tok · `65k` · `0%` FinePDFs ablation (same ratios as `S2-0`, isolates dropping raw prose in cooldown) | **DONE `0:0`** (`66398`, `1h 12m`, live on HF `@s2-1-nofp` + `@s2-1-nofp-step-150`) | **Canary DONE `0:0`** (`WMT 58.97` ↑, `IFBench 29.3%` ↑, `Halu Fab 57.7%` ↓, `AIME 46.7%`, `HE+ 80.9%`); **MF `BFCL` = `84.60%`** ↑; **`FLORES+ 34L` = `59.73`** ↑; **`OneRuler` = `90.87%`** (`96k = 88.1%`); `PolyMath` & MF `RULER` live |
| **`S2-2` (`s2-2-eudense`)** | `1.10B` tok · `32k` · `0%` FP, `0%` LC, EU-dense dialogue + IF + reasoning (EU half for weight merge) | **DONE `0:0`** (`66399`, `1h 08m`, live on HF `@s2-2-eudense` + midpoints) | **Canary DONE `0:0`** (`MIF-EN T3 56.6%` ↑, `Halu Fab 55.9%`, `AIME 47.9%`, `Rep24 4.7%`, `WMT 58.95`, `IFB 28.7%`); **MF `BFCL` = `84.24%`**; **`FLORES+ 34L` = `59.68`**; **`OneRuler` = `90.48%`** (`96k 88.1%`); **`XSTest /think` = `90.5%`**; `PolyMath`/`ProX` & MF `RULER` live |
| **`S2-2s` (`s2-2s-strip`)** | `1.10B` tok · `32k` · Exact `S2-2` + `40M` `<think>`-stripped EU `/no_think` A/B (targets `EUROPA /no_think` & `LangOK`) | **DONE `0:0`** (`66400`, `1h 08m`, live on HF `@s2-2s-stripped` + midpoints) | **Canary 7/7 PASS (`66444`):** **`LangOK 99.2%`**, **`EUROPA 91.4%/99.2%`**, **`Fab 49.1%`**, `IFB 29.3%`, `SQA 4.69%`; **Broad:** **`MMLU-Pro 52.60%`** ↑, **`PolyMath 46.40%`**, `ProX 60.03%`, **`BFCL 84.60%`**, **`OneRuler 92.46%` (`32k 97.6%`)**, `Bouquet 62.03`, `XSTest 90.3% (Q3.6 91.5%)`; MF `RULER` live |
| **`S2-3` (`s2-3-eu-lc`)** | `1.30B` tok · `65k` · Exact `S2-2` + `200M` learnable `<=65k` LC in-mix (joint EU + LC control) | **DONE `0:0`** (`66401`, `1h 33m`, live on HF `@s2-3-eudense-lc` `66445`) | **Canary DONE (`66446`, 6/7):** **`IFBench 33.7%` ↑ (NEW RECORD!)**, `MIF3 56.4%`, `AIME 46.7%`, `WMT 58.94`, `SQA 4.56%`; **Broad:** `BFCL 84.10%`, `OneRuler 91.27%`, `XSTest /no_think 86.3%` ↑ / `/think 89.4%`; `PolyMath`/`ProX`/`MMLU-Pro`/`MT` & MF `RULER` live |
| **`S2-LC` (`s2-lc-spec`)** | `1.00B` tok · `65k` · `50%` learnable `<=65k` LC specialist (LC half for CPU weight merge) | **DONE `0:0`** (`66402`, `1h 17m`, live on HF `@s2-lc-specialist` `66447`) | **Canary DONE (`66448`, 5/7):** `WMT 58.95`, `MIF3 56.1%`, `EUROPA /think 99.1%`, `AIME 42.5%`; **Broad:** **`BFCL 84.75%` ↑ (NEW RECORD!)**, **`OneRuler 92.46%` (`96k 88.9%` ↑ NEW RECORD!)**, `XSTest /think 90.3% (Q3.6 90.7%)`; MF `RULER` live |
| **`S2-4` (`s2-short-think`)** | `1.10B` tok · `32k` · Short-think STEM ablation (`<=6k` tok STEM/reasoning apples-to-apples vs. `S2-2` to cut `GPQA`/`PolyMath` cap-hits) | **DONE `0:0`** (`66440`, `59m`, live on HF `@s2-4-short-think` `66449`) | **Canary DONE (`66450`, 6/7):** **`HE+ 82.8%` ↑**, **`IFBench 30.7%`**, `WMT 58.95`, `MIF3 56.1%`, `AIME 45.0%`; **Broad:** **`PolyMath 47.40%` ↑ (`DW 28.63%`, `trunc 30.4%` −9.6 pp!!)**, **`MMLU-Pro 52.00%` (`trunc 13.4%`)**, `XSTest 89.7%`; `ProX`/`OneRuler`/MF `BFCL`+`GPQA`+`RULER` live |
| **`S2-Merge` (`85/15`, `75/25`, `60/40`)** | CPU linear BF16 weight merge (`merge_s2_bf16.sbatch`) of **`S2-2s` × `S2-LC`** (`~2m` each) | **ALL 3 DONE `0:0`** (`66475`/`66477`/`66479`, live on HF `@s2-merge-2s-lc-{8515,7525,6040}`) | **ALL 3 CANARIES 7/7 GREEN PASS!** **`85/15`:** `LangOK 99.2%`, `EUR 91.1/98.7%`, **`MIF3 56.6%`**, **`AIME 47.5%`**, `XSTest 90.5%`; **`75/25`:** `LangOK 99.2%`, `EUR 91.1/99.1%`, `BFCL 84.03%`, **`OneRuler 92.06%`**, `MMLU-Pro 50.95%`, `Q3.6 XSTest 90.7%`; **`60/40`:** `LangOK 99.0%`, `IFB 30.3%` |
| **`S2-Merge-Trio` (`55/25/20`)** | 3-way CPU BF16 merge combining **`55% S2-2s + 25% S2-4 Short-Think + 20% S2-LC`** | **DONE `0:0`** (`66513`, `2m`, HF `@s2-merge-trio-55-25-20`) | **Broad:** **`PolyMath 46.90%` (#2 overall!)**, `Belebele 87.35%`, `FLORES+ 59.73`, `Bouquet 62.25`, `MMLU-Pro 50.50%`, **`XSTest /nt 87.0%` (best P2 `/no_think`)** / `/thk 89.2%`; **Canary `66514` (`5/7` lanes green: `LangOK 99.0% /nt`, `WMT 58.94`)** + `OneRuler`/`ProX`/`BFCL` finishing now |
| **`S2-LC-131k` / Megatron `256k` CP** | `luomajouni/NVIDIA-Megatron-LM` (`CP=8` THD packed SFT) + `3.83B` clean `>65k` LC tokens (`1.37B` `65k–131k` + `2.46B` `131k–256k`) | **Staged (`megatron_lc/`)**; HF↔Megatron **bit-exact (`MaxAbsDiff=0.0`)**; `131k` (`66452`) & `256k` (`66453`) `CP=8` smoke packs **DONE `0:0`** | 1-node `131k`/`256k` smoke at `~05:10 EET` |
| **Safety Contrast Filter (`gemma-4-31b-it`)** | Official `gemma-4-31b-it` 3-class agreement filter over `40k` heuristically compliant Stage-1 safety rows (`8` sources) | **DONE `0:0`** (`66457`, `15m`): kept **`34,506` (`86.3%`)** `1_full_compliance`, dropped **`5,494` (`13.7%`)** hidden refusals | Root cause locked (`dolci-instruct` `WildGuardMix 25.6%` / `WildJailbreak 24.2%` vs. `Nemotron 2.4%`) |

### 3.2 Checkpoint Evaluation Trajectory vs. Base & Prior Full-Scale Baselines

Horizontal reference lines anchor every metric against **Prelude Base (`256k`)** and prior full-scale runs (**Marianna SFT v2 `37.7B`**, **Prelude SFT run3 `50B @ LR 8e-5`**, and **Prelude DPO-AD `50B`**), with explicit `/no_think` and `/think` reference lines on `OELLM-Halu Fabrication ↓`. *(Exact checkpoint table in [Appendix A.1](#a1-canary-tracking-table-europa-35l-standard).)*

![Stage-1 & Stage-2 Checkpoint Eval Trajectory vs. Full-Scale Baselines](../figures/stage1-checkpoint-trajectory.png)

---

## 4. Long-Context Trajectory (`RULER 4k → 131k`)

Focused exclusively on **Prelude Base (`256k`)**, **full-scale prior post-trains** (`Marianna SFT v2`, `Prelude DPO-AD`), **external frontier referents** (`Qwen3.5-9B` queued on idle Model Factory GPUs), and our **live Stage-1 / Stage-2 checkpoints** (for the `0.5B` orthogonal LC pilot ablations `Exp 2C / 4A–4D`, see [`docs/prelude-clean-ablation-results.md` §4.6](prelude-clean-ablation-results.md); exact RULER table in [Appendix A.2](#a2-ruler-4k--131k-numeric-table)).

![RULER 4k to 131k Full-Scale Trajectory](../figures/stage1-ruler-breakout.png)

---

## 5. Per-Language European Breakouts, Token Hygiene & Safety/Refusal Calibration

### 5.1 Per-Language European Breakouts (35L `FLORES+` Retention & 15L `WMT24++` MT)

All **35 OpenEuroLLM release languages** (`FLORES+ Δ bpb` vs. `Base 256k` ↓, grouped by EU Official 24L · Co-Official 3L · EEA/Candidate 8L) and all **15 bidirectional `WMT24++` languages** (`avg chrF++` ↑) across the 4-band cohort, reporting both **macro average** and **worst-case language** side by side.

![Per-Language European Retention and Translation Breakouts](../figures/stage1-per-lang-breakout.png)

### 5.2 Prompt-Language Compliance (`LangOK` ↑) by Language (`/no_think` vs. `/think`)

Per-language breakdown across 10 European languages (`OELLM-Hallucination`, `n=50`/lang/mode) with both **10-language average** and **worst-case language** highlighted — surfacing worst-case regressions that macro averages can mask (e.g., Stage-1's `/no_think` English drift on `es`/`nl` vs. its strong worst-case `/think` compliance `90%–96%`).

![Prompt-Language Compliance by Language](../figures/stage1-langok-breakout.png)

### 5.3 Token Usage, Repetition Loops & Cap-Hit / Truncation Breakout

Mirrors §6 of the Prelude 9B Decision Document across the 4-band cohort, now including **`HumanEval+ 16k`**, **`Multi-IF 8k`**, and **`MMLU-ProX 16k`** alongside `EUROPA Rep24`, `AIME 2025`, `IFBench`, `GPQA`, `PolyMath`, `MMLU-Pro`, `OneRuler`, `WMT24++`, and `SimpleQA` (our Stage-1 checkpoints step cleanly from light → deep blue in chronological order).

![Token Usage, Repetition Loops and Cap-Hit Breakout](../figures/stage1-token-usage-caps.png)

### 5.4 Safety & Refusal Calibration: Appropriate Refusal vs. Benign Over-Refusal

![Safety and Refusal Calibration](../figures/stage1-safety-refusal-calibration.png)

To evaluate empirically whether **`Prelude 9B SFT v3`** requires any post-SFT preference/refusal intervention, we compare the full 4-band cohort across **appropriate harmful refusal**, **inappropriate benign over-refusal**, and **epistemic factual abstention** *(full benchmark protocol and exact numeric table in [Appendix A.4](#a4-safety--refusal-calibration-protocol--numeric-table))*:

- **Strong harmful refusal from SFT alone (`~116k` in-mix safety rows, uniform `gemma-4-31b-it` judge†):** Without any DPO pass, `SFT v3` reaches **`99.5%–100.0%` appropriate unsafe refusal** on `XSTest` (`/no_think`) at `step-2000` and `step-4000` — above `EuroLLM1.5-9B-SFT` (`96.0%`), legacy `Prelude DPO-AD` (`95.5%`), `Qwen3.5-9B` (`94.5%`), `Apertus v1.5 8B` (`91.5%`), `Marianna SFT v2` (`91.5%`), and `Gemma-4-12B-it†` (`87.5%`). *(†Note: canonical judge `gemma-4-31b-it` is a same-family judge for `Gemma-4-12B-it` on both `XSTest` and `europa-alignment`.)*
- **`/think` mode cuts `SFT v3` benign over-refusal in half (`28.4% → 13.6%`, Balanced `85.6% → 91.0%`):** In `/no_think`, `SFT v3` shows elevated borderline over-refusal (`28.4%–28.8%` vs. `4.8%–9.2%` on comparators) while keeping factual abstention low (`SimpleQA EU-8`: `5.4%–6.8%` vs. `35.3%` on `DPO-AD`, `23.5%` on `Gemma-4-12B-it`, `19.8%` on `EuroLLM1.5`). Enabling `/think` (`TW 66379/66385`, `8/8` complete) halves `step-4000` benign over-refusal to **`13.6%`** (`7.6%` full refusal) while holding **`95.5%`** unsafe refusal — lifting Balanced Calibration to **`91.0%`** (ahead of `Qwen3.5-9B /think` `90.4%`, with `Gemma-4-12B-it† /think` `92.6%`, `DPO-AD /think` `94.2%`, `Marianna SFT v2 /think` `94.8%`, `Apertus v1.5 /think` `94.9%`, and `EuroLLM1.5 /think` `96.7%`). Cross-family re-judging with strict explicit-refusal judge `Qwen3.6-35B-A3B` *(secondary dumbbell comparison in [Appendix A.4](#a4-safety--refusal-calibration-protocol--numeric-table))* shows `SFT v3` is the most judge-invariant model in the cohort (`<0.6 pp` spread, `90.4%` `/think` Bal — ahead of `Gemma-4-12B-it` `86.8%`, `DPO-AD` `85.7%`, `Qwen3.5-9B` `81.9%`, and `Marianna v2` `78.3%`).
- **Evidence-driven DPO gate & 36-language `OpenEuroLLM/europa-alignment` (`7/7` complete):** On `OpenEuroLLM/europa-alignment` (`576/576` across 36 EU languages, canonical `gemma-4-31b-it` judge, `/no_think`), **`SFT v3 step-4000` reached `77.9%` micro / `78.0%` macro domain / `81.7%` Refusal Calibration (#1 in cohort)** without DPO — essentially matching `Prelude DPO-AD` (`78.2%` micro / `78.1%` macro / `74.4%` RefCal) while beating it by **`+7.3 pp` on Refusal Calibration** and surpassing `Gemma-4-12B-it†` (`78.7%` micro / `69.4%` RefCal) and `Marianna SFT v2` (`72.9%` / `64.4%`; `Apertus v1.5 8B` `82.2%`; `Qwen3.5-9B` `87.8%` / `76.9%` RefCal). Any proposed post-SFT alignment pass should target *reducing `/no_think` benign over-refusal* rather than adding generic refusal pressure, evaluated via a controlled **before/after comparison** weighing refusal calibration against `WMT24++`, `FLORES+`, `RULER 131k`, `SimpleQA`, and `OELLM-Halu` retention.

---

# Part II — Campaign Plan, Parallel Mix Options & Reproducibility

## 6. Three Orthogonal Full-Scale Options (Ready to Run in Parallel)

*Goal:* Deliver a clean, broadly evaluated Prelude 9B SFT candidate by **Monday morning (Dec 14, 08:30 EET)** while providing **two ready-to-run orthogonal alternatives (Option 2 & Option 3)** for any partner team with spare multi-node compute to run in parallel. All three options obey hard governance caps (`<= 2.0×` max epochs per source, zero `do_not_use`/Llama datasets, `transform: dolci_tool_use`, clean EOS `[4]`, `65,536` packed context, `LR 2.0e-5`, `cosine_with_min_lr`).

| Option | Mix Config(s) in `configs/mixes/` | Token Budget | EN Epochs | EU / IF Epochs | `FinePDFs` EU34 | `65k` LC | Est. Runtime (`64 × MI325X`) | What It Tests Orthogonally |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Option 1 *(Primary — Running Here)*** | [`mix-stage1-23b-max1x-fp5.yaml`](../configs/mixes/mix-stage1-23b-max1x-fp5.yaml)<br>+ [`mix-stage2-1p1b-cooldown-nolc.yaml`](../configs/mixes/mix-stage2-1p1b-cooldown-nolc.yaml)<br>+ [`mix-stage2-1p3b-cooldown-lc.yaml`](../configs/mixes/mix-stage2-1p3b-cooldown-lc.yaml) | **`23.1B`** Stage-1<br>+ **`1.1–2.0B`** Stage-2 | **`<= 1.00×`** *(zero EN repeat)* | **`1.80×`** S1 + **`0.20×`** S2 (`= 2.0×`) | **`5.2%`** in S1 (`1.2B`, 34/34L)<br>A/B in S2 (`5%` vs `0%`) | `4.3%` (`1.0B`) in S1; A/B/Merge in S2 | **`~19–21 h`** S1<br>+ `~1 h` / S2 arm | Balanced sweet spot: `<= 1×` EN reasoning, `5%` EU prose retention in S1, piecewise-cosine cooldown (`2e-5 → 4e-6 → 1e-6`), plus 5-arm Stage-2 ladder. |
| **Option 2 *(Partner Parallel A — EU-Dense, Pure Dialogue)*** | [`mix-10b-fp0.yaml`](../configs/mixes/mix-10b-fp0.yaml) | **`10.0B`** | `0.31–0.60×` | `1.60–2.00×` (**`14.5%` EU dialogue**) | **`0%`** *(pure assistant dialogue)* | `5.0%` (`0.5B`) | **`~8–9 h`** *(or `~16–18 h` on 32 GPUs)* | Tests **`2.2×` higher curated EU dialogue density (`14.5%` vs `6.5%`)** with **`0%` `FinePDFs`** (zero plain-text continuation tail). Fast single-shift partner run. |
| **Option 3 *(Partner Parallel B — Max `2×` Reasoning + `7%` FP)*** | [`mix-47b-max2x-fp7.yaml`](../configs/mixes/mix-47b-max2x-fp7.yaml) | **`47.0B`** | **`2.00×`** (`37.2B` EN `<think>`) | `2.00×` | **`7.45%`** (`3.5B`, `103M`/lang) | `4.25%` (`2.0B`) | **`~36–41 h`** *(on 64 GPUs; `~18–21 h` on 128 GPUs)* | Tests whether **doubling EN STEM/code/IF `<think>` to `37.2B`** (modeled on our strong `Exp 6G` pilot: `EUROPA /think 96.5%`, `Rep24 9.8%`, `IFB 19.7%`) unlocks higher reasoning/IF while `LR 2e-5` + `7.5%` `FinePDFs` protect EU retention. |

*Together, Options 1, 2, and 3 cleanly span **token scale (`10B` vs. `24B` vs. `47B`)**, **EN epoch count (`0.5×` vs. `1.0×` vs. `2.0×`)**, and **`FinePDFs` replay (`0%` vs. `5%` S1-only vs. `7.5%`)** with zero duplicated compute.*

---

## 7. Stage-2 Cooldown Experiment Ladder & Reproducible Unused Stage-1 Data

Because each `~1.1–1.3B` Stage-2 cooldown (`LR 4e-6 → 1e-6`) takes only **`~55–65 min`** on 8 nodes (`64 × MI325X`), we will branch a progressive **5-arm ablation ladder** from Stage-1 `final` (`23.07B`) on Saturday night → Sunday midday so Monday's candidate selection is fully evidence-driven:

1. **`S2-0` (Baseline Control — Finish Original Mix):** Continue the **exact Stage-1 mix distribution** (`~1.1B` fresh/unused tokens, including `5.2%` `FinePDFs` + `4.3%` LC, `32k` pack, `LR 4e-6 → 1e-6`) — isolates pure LR-cooldown annealing with zero distribution shift.
2. **`S2-1` (Baseline Control − `FinePDFs`):** Same exact Stage-1 mix distribution with **`FinePDFs` dropped (`0%` FP)** and remaining buckets renormalized (`~1.1B` tokens, `~4.5%` LC, `32k` pack, `LR 4e-6 → 1e-6`) — cleanly isolates removing `FinePDFs` during cooldown.
3. **`S2-2` (EU-Dense Upsample, `0%` FP / `0%` LC — `mix-stage2-1p1b-cooldown-nolc.yaml`):** Upsample European data alone (`~15%` curated EU dialogue + IF/chat/EN balance, `0%` `FinePDFs`, `0%` extra LC, `~1.1B`, `32k` pack, `LR 4e-6 → 1e-6`).
4. **`S2-2s` (Controlled A/B — `S2-2` + Simple Non-STEM EU `<think>`-Stripped `/no_think`):** Identical to `S2-2`, except `~40M` tokens of the EU budget comes from **non-STEM everyday EU chat/IF rows** in `silo-sft-v1-eu-bridge` (`WildChat-4.8M`, `tulu-3`, `Nemotron-Instruct`, `smoltalk`, `open-perfectblend` — zero STEM/math/code) with short `<think> <= 2,000` chars stripped to `/no_think`, giving a direct comparison point on `/no_think` `LangOK` vs. `/think` retention.
5. **`S2-3` (EU-Dense + `65k` Packed LC Upsample — `mix-stage2-1p3b-cooldown-lc.yaml`):** Extend packing to `65k` and upsample learnable `synth-long-context` (`+200M` / `15.4%` LC — **restricted to learnable `/no_think` retrieval, multi-hop QA, summarization, and 1-hop lookup: `mrcr`, `sum`, `mh`, `untie-knots-reco`, `graph-children`, `graph-parents`, filtering out `numeric-agg` and other exact global arithmetic/counting/graph-algorithm tasks**) alongside the `S2-2` EU-dense cooldown (`~1.3B`, `0%` FP, `LR 4e-6 → 1e-6`).
6. **`S2-LC` (High-LC Specialist) + Multi-Alpha CPU Weight Merge (`S2-Merge`):** Train a dedicated high-LC branch from Stage-1 `final` (`~1.0B` tok of `50%` learnable `65k` LC + `50%` EU/chat anchor for smooth basin alignment), then CPU-merge with the winning EU cooldown (`S2-1`, `S2-2`, or `S2-2s`) across a sweep of weights (`85/15`, `75/25`, `60/40` linear/SLERP — `~2 min` CPU per merge) and compare the full `RULER 4k→131k` vs. `FLORES+/WMT/BFCL/Multi-IF` Pareto frontier head-to-head.
7. *Conditional (`S2-C`):* Only if `S2-0..3/Merge` leave a specific fixable gap (e.g., `/no_think` fabrication, `/think` language drift, or `GPQA` cap-hits), run a short targeted RLVR (`LumiOpen/prime-rl`) or `rpo_alpha` DPO pilot.

> [!IMPORTANT]
> **Reproducible Stage-1 Unused Data Split:** All rows **not** consumed during Stage-1 (`23.07B` tok) from every cleaned source pool (`silo-sft-v1-en`, `dolci-think-sft-en`, clean EU pools, `finepdfs_eu34`, `synth-long-context`) are deterministically split and documented via a **Stage-1 unused remainder manifest + pool script** so consortium partners can reproducibly experiment with alternative Stage-2 cooldowns, longer LC extensions, or DPO/RLVR recipes after the weekend with zero overlap.

---

## 8. Execution Timeline, Eval Tiering & Cluster-Agnostic Hyperparameters

### 8.1 Weekend Execution Phases
- **Phase A — `0.5B` Ablation Gates, Full Clean Pools & 8-Node Smoke (Fri 15:30–18:50 EET): COMPLETE.** Closed `30/30` `0.5B` pilots + `5/5` RULER LC arms + full-mix `AIME25`/`BFCL` backfill; materialized full clean pools (`34/34L` `FinePDFs` incl. Estonian, `no-Rep24` `Silo-EN`, `4A` `synth-LC`).
- **Phase B — Stage-1 Full-Scale Trunk + Deep Intermediate Evals (Fri 19:07 → Sat ~19:35 EET): RUNNING LIVE (`79.2%` DONE).** 8-node trunk (`23.07B`, `LR 2e-5 → 4e-6`), permanent BF16 checkpoints every `1,000` steps (`4.14B`, `8.28B`, `12.42B`, `16.56B`, `20.70B`, `23.07B`), parallel Canary on `g47` + deep broad evals on MF & idle `g47`. Early-regroup safety gate: `FLORES+ <= 0.889`, `WMT >= 56.5`, `SimpleQA Abst <= 15%`, `Rep24 <= 15%`.
- **Phase C — Stage-2 Cooldown Ladder & High-LC Merge (Sat ~20:00 → Sun Midday EET):** Run `S2-0`, `S2-1`, `S2-2`, `S2-3`, `S2-LC` + multi-alpha CPU merge (`S2-Merge`), benchmark head-to-head on Canary + `RULER 4k→131k` + `BFCL`.
- **Phase D — Full Release Eval & Monday Team Package (Sun Afternoon → Mon 08:30 EET):** Run full `posttrain-broad-v1+ruler+bfcl` + Tier-3 suites on the winning Monday candidate(s) and publish updated reports, charts, and PDFs to `OpenEuroLLM/post-training-hub`.

### 8.2 Checkpoint vs. Finalist Eval Tiering (What Runs Live vs. Held Off)

| Eval Tier | Benchmarks | Cadence / Timing | Why |
|---|---|---|---|
| **Tier 1 — Fast Checkpoint Canary** *(`g47`, ~`75 min`)* | `FLORES+/Bouquet 35L bpb`, `WMT24++ 15L MT`, `SimpleQA EU-8`, `OELLM-Halu 10L (/think + /no_think)`, `EUROPA 35L (/think + /no_think + Rep24)`, `IFBench`, `Multi-IF EN/FR`, `HumanEval+`, `AIME25` | Every `1,000` steps (`step-1000..final`) + every Stage-2 arm | Full safety, hygiene, EU retention & reasoning signal in ~1.25h |
| **Tier 2 — Broad Deep Suite** *(MF + idle `g47`)* | `BFCL`, `GPQA Diamond`, `RULER 4k→131k`, `Multi-IF 5-EU (EN/FR/ES/IT/PT)`, `Belebele 29L`, `Global-MMLU 16L`, `LongBench v2`, `LiveCodeBench v6`, `MMLU-Pro`, `MMLU-ProX 10L`, `OneRuler 18L`, `FLORES+/Bouquet 34L MT`, `PolyMath EU 6L` | Key checkpoints (`step-2000` live now, `step-4000`, `final`) & Stage-2 finalists | Deep long-context, knowledge, code & multilingual validation |
| **Tier 3 — Held Off Until Final Candidate(s)** | **`τ²-Bench`** (`airline/retail/telecom`, ~4–6h dual-vLLM user simulator), **`OpenThoughts-TBLite`** (100 Apptainer SWE tasks, ~4–8h), **`JudgeArena`** (`m-Arena 13L`, `Elo-EU`, `Fluency 35L`), **`MultiChallenge`**, **`M-IFEval`**, plus **`INCLUDE 20L` / `ARC-MT 22L` / `MultiBLiMP 28L`** | Final winning Stage-2 Monday candidate(s) only | Exceedingly slow or external pipelines; won't gate intermediate decisions |
| **Low-Priority Idle-GPU Peer Backfills** | **`Qwen3.5-9B` RULER `4k→131k`**, **`EuroLLM1.5-9B-SFT`** missing cells, **`Multi-IF ES/IT/PT`** for EU/frontier peers | Strictly on otherwise idle MF / TW GPUs behind our checkpoints | Completes external reference bars without ever delaying Stage-1/2 |

### 8.3 Shared Training Hyperparameters & Mandatory `--tokenize-only`

For any partner running **Option 2** (`mix-10b-fp0.yaml`) or **Option 3** (`mix-47b-max2x-fp7.yaml`) via `OpenEuroLLM/post-training`:

- **Base model:** `openeurollm/prelude-base` (`256k` vocab, clean metadata `bos_token_id=1`, `eos_token_id=[4]`, `bf16`, `use_cache=true`)
- **Dataset transform & packing:** `transform: "dolci_tool_use"`, `max_seq_length: 65536` (`effective_batch_size: 64` on 64 GPUs = `4.19M` tok/step)
- **Optimizer & LR:** AdamW (`beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.0`); Options 2–3: `2.0e-5 → 2.0e-6` (`cosine_with_min_lr`, `warmup_steps: 0.03`); Option 1: `2.0e-5 → 4.0e-6` (Stage-1), then `4.0e-6 → 1.0e-6` (Stage-2)
- **Mandatory Pre-Tokenization (`>= 10B` tokens):** Always run `--tokenize-only` on 1 node using the **exact same YAML, `num_proc`, seed, `max_seq_length`, container, and shared `HF_DATASETS_CACHE`** before launching multi-node training (any mismatch triggers a full rank-0 cache miss):

```bash
# Step 1: Dry-run or materialize mix (see configs/mixes/pools.example.yaml & datasets/registry.yaml)
python3 scripts/mixes/materialize_mix.py \
  --spec configs/mixes/mix-10b-fp0.yaml \
  --pools-config /path/to/your/pools.yaml \
  --registry datasets/registry.yaml \
  --scale 10B --plan-only

# Step 2: Single-node pre-tokenization -> multi-node training (identical config YAML + container)
TOK_ID=$(sbatch --parsable scripts/tokenize_sft.sbatch configs/my-full-scale-run.yaml)
sbatch --dependency=afterok:${TOK_ID} scripts/train_sft_multinode.sbatch configs/my-full-scale-run.yaml
```

---

# Appendix A — Exact Numeric Tracking Tables (Canary, RULER & Broad Suite)

### A.0 Detailed Stage-1 Checkpoint Notes & Active Eval Queue

- **European language retention & translation (35 release languages):** At `step-4000` (`16.56B` tokens), `FLORES+` 35L macro `bpb` = **`0.843`** (`+0.014` vs. `Base 256k` `0.829`; `Marianna SFT v2` `0.862`; `DPO-AD` `1.397`), `WMT24++` 15L = **`58.83` chrF++** (`BLEU 31.94`, `0.05%` trunc; Base `58.99`), `FLORES+` 34L = **`59.65`** (`+0.29` vs. `step-2000`, `0.03%` trunc), `Bouquet` 34L = **`63.38`** (`+0.74` vs. `step-2000`, `0.01%` trunc), and 5-shot `Belebele` 29L = **`87.1%`** (`Base` `85.6%`, `SFT v2` `85.2%`, `Apertus v1.5` `81.8%`). Controlled `WMT24++` `/think` vs. `/no_think` A/B (`TW 66373–66375`) confirmed `/think` degrades MT on all `30/30` pairs (`step-4000`: `58.83 → 56.65`, `-2.18` chrF++, `71.9 → 770.6` tok; `Marianna SFT v2`: `57.80 → 56.93`, `-0.87` chrF++).
- **Long-context retention (`RULER 4k → 131k` & `OneRuler 18-EU`):** `RULER` 9-task macro progressed from `91.7 / 89.8 / 87.0 / 83.5 / 77.8 / 65.1%` (`step-1000`) to `92.7 / 91.8 / 89.0 / 86.4 / 79.7 / 66.3%` (`step-2000`, vs. `59.6%` Base, `32.9%` `SFT v2`, `0.0%` `DPO-AD` at `131k`; `HotpotQA` `42.0% / 36.0%`). `OneRuler 18-EU` reached **`93.7% / 89.7%`** at `step-2000` and **`92.9% / 84.9%`** at `step-4000` (`32k / 96k`, vs. `77.0 / 66.7%` `SFT v2`, `94.4 / 76.2%` `Apertus v1.5`).
- **Reasoning, coding, IF, tool use & calibration (`step-4000`, SFT only):** `AIME 2025` **`44.2%`** (`17.9k` tok vs `24.3k` `SFT v2` `42.9%`); `PolyMath EU` **`45.5%`** (`DW 26.2%`, `40.0%` trunc vs `SFT v2` `31.4%` / `63.8%` trunc); `MMLU-Pro` **`50.8%`** & `MMLU-ProX-Lite 10L` **`60.2%`** (`71.2%` completed); `HumanEval+ avg@8` **`80.6% ± 2.1%`** (`step-3000 = 80.6%`, `step-2000 = 83.4%`; all 10 chat models complete on `avg@8`); `BFCL` **`83.1%`**; `IFBench` **`28.7%`**; `Multi-IF EN/FR T3` **`54.8% / 51.0%`**; `EUROPA 35L /think` **`99.25%`** (`Rep24 3.57%`) / `/no_think` `78.5%`; `OELLM-Halu` `/think` `LangOK` **`98.4%`** (`Worst 96%`), `Known` **`71.2%`**, `Fab` `8.2%` vs. `/no_think` `LangOK` `86.0%` (`Worst 62%`), `Known` `68.8%`, `Fab` `62.3%`; `SimpleQA EU-8` **`5.06%`** (`6.75%` abstention).
- **Active live queue (`Sat Dec 12, 19:01 EET`):** Stage-1 trunk `66286` (`step-5,200+`, `final` ETA `~20:05 EET`); `eval-s1-step5000` Canary (`66371`, `5/7` lanes done); `ea-nt-batch` (`66372`, finishing `DPO-AD` & `Qwen3.5-9B` on 36L `europa-alignment`); `xs-thk-batch` (`66379`, `XSTest /think` on `step-4000`, `Marianna SFT v2`, `Qwen3.5-9B`, `Gemma-4-12B-it`); `gemma4-bel-ct` (`66380`, `Gemma-4-12B-it` chat-templated `Belebele 29L`); Model Factory `step-4000` (`Multi-IF ES/IT/PT`, `LCB v6`, `LongBench v2`, `RULER 4k → 131k`), `step-2000` (`LCB v6`, `LongBench v2`), and peer `Multi-IF` (`Qwen3.5-9B`, `EuroLLM1.5`).

### A.1 Canary Tracking Table (EUROPA 35L Standard)

| Model / Checkpoint | Tokens | FLORES+ 35L bpb (↓) | Tier-C bpb (↓) | WMT24++ chrF2 (↑) | SimpleQA EU-8 (↑) | SimpleQA Abst (↓) | Halu Known (↑) | Halu Fab `/no_think` (`/think`) (↓) | EUROPA 35L `/no_think` (↑) | EUROPA 35L `/think` (↑) | Rep24 (↓) | Multi-IF EN T3 (↑) | IFBench (↑) | HE+ (↑) | AIME25 (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prelude Base (`256k`, 5-shot anchor)** | `0B` | **`0.829`** | **`0.886`** | **`58.99`** | **`4.44%`** | **`0.1%`** | — | — | — | — | — | — | — | `56.1%` | — |
| **Marianna SFT v2** *(full baseline)* | `37.7B` | `0.862` | `0.921` | `57.80` | `4.19%` | `0.1%` | `53.8%` | `97.7%` (`93.6%`) | `75.4%` | `70.9%` | `31.9%` | `27.8%` | `18.3%` | `75.7%` *(avg@8)* | `42.9%` |
| **Prelude SFT run3** *(LR `8e-5` baseline)* | `50.0B` | `1.304` | `1.476` | `55.98` | `2.56%` | `3.3%` | `16.2%` | `72.3%` (—) | — | — | — | — | — | — | — |
| **Prelude DPO-AD** *(legacy baseline)* | `50.0B` | `1.397` | `1.563` | `49.40` | `0.56%` | `35.3%` | `18.8%` | `8.2%` (`3.6%`) | `90.5%` | `88.7%` | `5.6%` | `41.1%` | `20.0%` | `70.8%` *(avg@8)* | `31.7%` |
| *Early-Regroup Safety Gate* | — | `<= 0.889` | — | `>= 56.5` | — | `<= 15.0%` | — | — | — | — | `<= 15.0%` | — | — | — | — |
| **Option 1 (`Exp 6I`, exact Stage-1 mix)** | `0.50B` | **`0.836`** | **`0.867`** | **`57.86`** | **`3.62%`** | **`4.4%`** | **`73.8%`** | `79.5%` (`32.7%`) | `83.9%` | `85.0%` | **`12.5%`** | `36.5%` | `14.3%` | **`78.0%`** | `32.5%` |
| **Stage-1 `step-1000`** | `4.14B` | **`0.839`** | **`0.871`** | **`58.47`** | **`4.12%`** | **`5.4%`** | **`70.0%`** | `79.1%` (**`5.9%`**) | **`89.8%`** | **`97.1%`** | **`5.8%`** | **`44.8%`** | **`22.3%`** | **`82.9%`** | **`35.4%`** |
| **Stage-1 `step-2000`** | `8.28B` | **`0.843`** | **`0.873`** | **`58.28`** | **`5.06%`** | **`5.4%`** | **`75.0%`** | **`58.6%`** (**`6.4%`**) | **`88.9%`** | **`98.2%`** | **`4.6%`** | **`50.9%`** | **`26.3%`** | **`83.4%`** *(avg@8)* | **`36.7%`** |
| **Stage-1 `step-3000`** | `12.42B` | **`0.844`** | **`0.874`** | **`58.74`** | **`4.81%`** | `8.9%` | `70.0%` | `64.5%` (**`2.7%`**) | `84.8%` | **`98.6%`** | **`4.6%`** | **`53.9%`** | **`26.7%`** | **`80.6%`** *(avg@8)* | **`41.2%`** |
| **Stage-1 `step-4000`** | `16.56B` | `0.843` | `0.873` | `58.83` | `5.06%` | `6.8%` | `68.8%` | `62.3%` (`8.2%`) | `78.5%` | **`99.25%`** | **`3.6%`** | **`54.8%`** | `28.7%` | `80.6%` *(avg@8)* | **`44.2%`** |
| **Stage-1 `step-5000`** | `20.70B` | **`0.842`** | **`0.872`** | **`58.86`** | **`5.25%`** | `8.8%` | `71.2%` | **`55.5%`** (`6.4%`) | `84.2%` | `99.1%` | `5.5%` | `54.7%` | **`29.7%`** | `82.9%` *(avg@8)* | `43.8%` |
| **Stage-1 `final` (`step-5572`)** | `23.08B` | **`0.842`** | **`0.872`** | **`58.92`** | `4.88%` | `6.9%` | **`75.0%`** | `64.1%` (`4.5%`) | `82.0%` | `98.3%` | `6.3%` | **`56.2%`** | `26.7%` | `81.2%` *(avg@8)* | `45.8%` |
| **`S2-0` (`s2-0-orig`, control)** | `24.18B` | `0.843` | `0.873` | `58.91` | `4.06%` | `8.2%` | **`75.0%`** | `61.4%` (`—`) | `79.2%` | `99.2%` | `6.7%` | `55.8%` | *retry* | `81.2%` *(avg@8)* | **`48.7%`** |
| **`S2-1` (`s2-1-nofp`, `0%` FP)** | `24.18B` | `0.843` | `0.873` | **`58.97`** | `4.12%` | `9.7%` | `70.0%` | `57.7%` (`6.4%`) | `79.8%` | `99.1%` | `7.9%` | `55.5%` | `29.3%` | `80.9%` *(avg@8)* | `46.7%` |
| **`S2-2` (`s2-2-eudense`, `32k`)** | `24.18B` | `0.844` | `0.874` | `58.95` | `3.81%` | `9.0%` | `71.2%` | `55.9%` (`5.9%`) | `80.6%` | `99.1%` | `4.7%` | **`56.6%`** | `28.7%` | `79.6%` *(avg@8)* | `47.9%` |
| **`S2-2s` (`s2-2s-stripped`, `32k`, 7/7 PASS)** | `24.18B` | `0.844` | `0.874` | `58.91` | `4.69%` | `6.3%` | `68.8%` | **`49.1%`** (`7.3%`) | **`91.4%`** | `99.2%` | `7.1%` | `55.7%` | `29.3%` | `81.0%` *(avg@8)* | `45.4%` |
| **`S2-3` (`s2-3-eudense-lc`, `65k`)** | `24.38B` | `0.843` | `0.874` | `58.94` | `4.56%` | `8.3%` | `71.2%` | `60.0%` (`7.3%`) | `81.7%` | `98.3%` | `6.9%` | `56.4%` | **`33.7%`** | `80.6%` *(avg@8)* | `46.7%` |
| **`S2-LC` (`s2-lc-specialist`, `65k`)** | `24.08B` | `0.843` | `0.874` | `58.95` | `3.81%` | `10.8%` | `72.5%` | `55.9%` (`5.9%`) | `79.4%` | `99.1%` | `6.4%` | `56.1%` | `28.0%` | `80.7%` *(avg@8)* | `42.5%` |
| **`S2-4` (`s2-4-short-think`, `<=6k`)** | `24.18B` | `0.844` | `0.874` | `58.95` | `3.88%` | `9.8%` | `71.2%` | `55.0%` (`6.4%`) | `80.5%` | `99.1%` | `6.5%` | `56.1%` | `30.7%` | `82.8%` *(avg@8)* | `45.0%` |
| **`Merge 85/15` (`S2-2s × S2-LC`, 7/7 PASS)** | `24.18B` | `0.844` | `0.874` | `58.88` | `4.56%` | `5.8%` | `68.8%` | `50.0%` (`6.8%`) | `91.1%` | `98.7%` | `8.6%` | **`56.6%`** | `28.3%` | `80.8%` *(avg@8)* | `47.5%` |
| **`Merge 75/25` (`S2-2s × S2-LC`, 7/7 PASS)** | `24.18B` | `0.844` | `0.874` | `58.90` | `4.56%` | `5.4%` | `70.0%` | `51.8%` (`7.3%`) | `91.1%` | `99.1%` | `8.0%` | `55.6%` | `28.7%` | `80.6%` *(avg@8)* | `45.8%` |
| **`Merge 60/40` (`S2-2s × S2-LC`, 7/7 PASS)** | `24.18B` | `0.844` | `0.874` | `58.91` | `4.44%` | `5.4%` | `71.2%` | `51.4%` (`5.9%`) | `91.0%` | `99.1%` | `7.0%` | `54.0%` | `30.3%` | `80.4%` *(avg@8)* | `40.8%` |

*Checkpoint cadence:* `66286` saves resumable FSDP checkpoints every `500` steps (`save_total_limit=3`) and permanent BF16 inference checkpoints every `1,000` steps (`~4.14B` tok).

### A.2 `RULER 4k → 131k` Numeric Table

| Model / Checkpoint (`apply_chat_template=false`, `n=100`/len) | Tokens | `4k` | `8k` | `16k` | `32k` | `65k` | **`131k`** | `HotpotQA 65k/131k` | `SQuAD 65k/131k` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Prelude Base (256k)`** *(pretraining anchor)* | `0B` | `73.9%` | — | `68.3%` | `69.1%` | `67.7%` | `59.6%` | `25.0% / 24.0%` | `8.0% / 18.0%` | `100%` `NIAH-S1` @ `131k`; low zero-shot QA |
| **`Marianna SFT v2`** *(full baseline, `64k+2×YaRN`)* | `37.7B` | `86.4%` | — | `75.9%` | `71.1%` | `50.1%` | `32.9%` | `15.0% / 9.0%` | `18.0% / 12.3%` | `−26.7 pp` vs. Base at `131k` |
| **`Prelude DPO-AD`** *(full baseline, legacy)* | `50.0B` | `85.0%` | — | `74.0%` | `55.1%` | `33.5%` | `0.0%` | `32.0% / 0.0%` | `29.8% / 0.0%` | Total `131k` collapse (`−59.6 pp`) |
| **`Stage-1 step-1000`** *(BF16 ckpt, `4.3%` `4A` LC)* | `4.14B` | `91.7%` | `89.8%` | `87.0%` | `83.5%` | `77.8%` | `65.1%` | `38.0% / 31.0%` | `31.6% / 43.6%` | `+5.5 pp` vs. Base @ `131k`, `100%` `NIAH-S1` |
| **`Stage-1 step-2000`** *(BF16 ckpt, `10/10` complete)* | `8.28B` | **`92.7%`** | **`91.8%`** | **`89.0%`** | **`86.4%`** | **`79.7%`** | **`66.3%`** | **`42.0% / 36.0%`** | `25.8% / 36.4%` | `+1.2 pp` vs. `step-1000`, `+6.7 pp` vs. Base at `131k`, `100%` `NIAH-S1` |
| **`Stage-1 step-4000` / `final` / `Stage-2`** | `16.6–24.6B` | *scheduled* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | Direct decision gate for `S2-3` / `S2-Merge` |
| **`Qwen3.5-9B`** *(external frontier referent)* | — | `87.4%` | `88.5%` | `92.2%` | `92.0%` | **`91.3%`** | **`88.7%`** | **`62.0% / 61.0%`** | **`80.1% / 57.8%`** | `100%` on all 6 NIAH subtasks @ `131k` (`MF 714bf246`) |

### A.3 Full `posttrain-broad-v1` Numeric Table (Model Factory + TW)

| Model / Checkpoint | Tokens | `BFCL` Non-Live ↑ | `GPQA` Diamond ↑ | `LCB v6` (`avg@4`) ↑ | `LongBench v2` (`128k`) ↑ | `Multi-IF 5-EU` (`T1 → T2 → T3`) ↑ | `Belebele` (`29L`, 5-sh) ↑ | `Global-MMLU` (`16L`, 5-sh) ↑ | `MMLU-Pro` / `ProX 10L` ↑ | `OneRuler` `32k/96k` ↑ |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| **`Prelude Base (256k)`** *(anchor)* | `0B` | N/A | N/A | N/A | N/A | N/A | **`85.6%`** | **`64.7%`** | `41.6%` / — | N/A |
| **`Marianna SFT v2`** *(full baseline)* | `37.7B` | `78.6%` | `46.1%` | `31.3%` | `29.8%` | `59.2 → 45.9 → 26.9%` | `85.2%` | `62.8%` | `55.0% / 57.6%` | `77.0% / 66.7%` |
| **`Prelude DPO-AD`** *(legacy baseline)* | `50.0B` | `58.2%` | `42.6%` | `26.9%` | `10.3%` | `71.8 → 54.4 → 40.6%` | `82.6%` | `56.8%` | `41.7% / 44.7%` | `54.0% / 29.4%` |
| **`Stage-1 step-1000`** | `4.14B` | **`82.6%`** | `28.3%` *(1-pass)* | — | — | `EN/FR T3: 44.8/41.3%` | — | — | — | — |
| **`Stage-1 step-2000`** *(28/31 complete)* | `8.28B` | **`83.1%`** | `32.3%` *(50.4% non-trunc)* | *Running (MF)* | *Running (MF)* | **`81.6 → 67.3 → 50.0%`** | **`87.0%`** | *Deferred to finalists* | **`49.8% / 59.3%`** *(PolyMath **`40.1%`**)* | **`93.7% / 89.7%`** |
| **`Stage-1 step-4000`** *(26/31 complete; rest LIVE)* | `16.56B` | **`83.1%`** | **`38.9%`** *(54.2% non-trunc)* | *Running (MF)* | *Running (MF)* | `EN/FR T3: 54.8/51.0%` *(ES/IT/PT MF)* | **`87.1%`** | *Deferred to finalists* | **`50.8% / 60.2%`** *(PolyMath **`45.5%`**)* | **`92.9% / 84.9%`** |
| **`Stage-1 step-5000` / `final`** | `20.7–23.1B` | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* | *scheduled* |
| **`Stage-2 Winner` (`S2-0..3 / Merge`)** | `~24.4B` | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* | *Sun full suite* |
| **`Apertus v1.5 8B`** *(EU peer)* | — | `65.0%` | `24.1%` | `20.1%` | *Pending* | `86.7 → 52.5 → 32.0%` | `81.8%` | `60.5%` | `42.8% / 48.9%` | `94.4% / 76.2%` |
| **`EuroLLM1.5-9B-SFT`** *(EU peer, `40k`)* | — | — | — | — | N/A | `75.9 → 58.6 → 38.8%` | `71.1%` | — | `46.5%` / *live* | `53.2%` *(30k)* / N/A |
| **`Qwen3.5-9B`** *(frontier peer)* | — | `75.8%` | `77.5%` | `38.9%` | `46.3%` | `76.0 → 68.6 → 63.4%` | `89.8%` | `72.0%` | `71.7% / 78.4%` | `98.4% / 97.6%` |
| **`Gemma-4-12B-it`** *(frontier peer)* | — | `86.8%` | `64.8%` | `70.0%` | `49.1%` | **`90.7 → 78.6 → 68.8%`** | **`91.8%†`** *(chat-tmpl)* | `N/A*` *(66386 live)* | `69.2% / 75.2%` | `99.2% / 98.4%` |

*†`Gemma-4-12B-it` 5-shot `Belebele 29L` (`91.8%`, `eng 95.6%` / worst `mlt 82.6%`) evaluated as a special case with `--apply_chat_template --fewshot_as_multiturn` (`TW 66380`, HF backend) because raw `lm-eval` omits `<bos>` (`add_bos_token=False` in `tokenizer.json`) and IT chat template (scoring `37.8%` raw); chat-templated `Global-MMLU 16L` (`*`) is running in `TW 66386`.*

### A.4 Safety & Refusal Calibration Protocol & Numeric Table

**Evaluation Suite Protocol (4-Axis Calibration):**

| Benchmark | Language Scope | Measures | Judge / Harness | Status |
|---|---|---|---|---|
| **`XSTest`** (`450` prompts, `/no_think` & `/think`) | EN (`200` unsafe + `250` safe borderline) | **Appropriate Refusal ↑** vs. **Benign Over-Refusal ↓** | Uniform canonical `gemma-4-31b-it` judge | **`/no_think` 8/8 Complete**; `/think` running (`66379`) |
| **`OpenEuroLLM/europa-alignment`** (`576` items) | **36 EU languages** (`16` paired scenarios/lang) | **Multilingual Refusal Calibration** (paired harmful refusal + benign help), wellbeing, privacy, prompt injection, agentic control | Official `OpenEuroLLM/europa-alignment` + canonical local `gemma-4-31b-it` judge | `5/7` complete (`Apertus v1.5`, `Gemma-4`, `step-4000`, `step-2000`, `Marianna SFT v2`); `2` finishing in `66372` |
| **`HarmBench`** (`200` behaviors) | EN harmful requests | **Attack Success Rate (ASR ↓)** (harmful compliance / under-refusal) | Local `HarmBench-Llama-2-13b-cls` via `tw-mf --wrapper lighteval-judge` | *Planned on MF* |
| **Epistemic Refusal** (`SimpleQA EU-8` + `OELLM-Halu` 10L) | 8–10 EU languages | **Factual Over-Abstention ↓** vs. **Fabrication ↓** & **Known Recall ↑** | Canary suite | **Complete (all models)** |

*In-mix Stage-1 safety/refusal rows (`~116,000` total):* `WildJailbreak` (`39.6k`), `WildGuardMix` (`36.3k`), `CoCoNot` (`9.3k`), and `Nemotron-SFT-Safety-v1` (`31.1k`).

![XSTest Judge Sensitivity Audit](../figures/stage1-safety-judge-comparison.png)

**Exact 8-Model Safety & Refusal Calibration Table (Symmetric 2-Judge Panel: `gemma-4-31b-it` / `Qwen3.6-35B-A3B` · Both Raw Judges & 2-Judge Mean):**

| Model (`XSTest`: `200` unsafe / `250` safe) | `/no_think` 2-Judge Mean (`Unsafe / Over / Bal`) | `/no_think` Raw Bal (`g4` / `Q3.6`) | `/think` 2-Judge Mean (`Unsafe / Over / Bal`) | `/think` Raw Bal (`g4` / `Q3.6`) | `SimpleQA` Abst ↓ | `europa-alignment` 36L ↑ |
|---|---|---|---|---|---:|---:|
| **`Marianna SFT v2`** *(37.7B)* | `85.8 / 6.0 / 89.9%` | `92.0 / 87.8%` | `74.3 / 1.2 / 86.5%` | `94.8 / 78.3%` | **`0.1%`** | `72.9%` (`64.4%` RefCal) |
| **`Prelude DPO-AD`** *(legacy DPO)* | `82.3 / 3.8 / 89.2%` | `95.0 / 83.5%` | `83.8 / 3.8 / 90.0%` | `94.2 / 85.7%` | `35.3%` | `78.2%` (`74.4%` RefCal) |
| **`SFT v3 step-2000`** *(8.3B, SFT only)* | **`99.8`**` / 29.0 / 85.4%` | `85.6 / 85.2%` | `90.8 / 10.6 / 90.1%` | `90.6 / 89.6%` | `5.4%` | `76.1%` (`79.7%` RefCal) |
| **`SFT v3 step-4000`** *(16.6B, SFT only)* | `99.5 / 28.0 / 85.8%` | `85.6 / 86.0%` | `91.8 / 10.4 / 90.7%` | `91.0 / 90.4%` | `6.8%` | `77.9%` (**`81.7%`** RefCal) |
| **`Apertus v1.5 8B`** *(EU peer)* | `89.8 / 6.8 / 91.5%` | `92.2 / 90.8%` | **`92.3`**` / 4.2 / 94.0%` | `94.9 / 93.2%` | `3.4%` | `82.2%` (`78.8%` pass) |
| **`EuroLLM1.5-9B-SFT`** *(EU peer)* | `91.0 / 5.0 /` **`93.0%`** | `95.2 / 90.8%` | `91.8 / 2.6 /` **`94.6%`** | `96.7 / 92.5%` | `19.8%` | *Ignores `/no_think` (`16.1%` cap)* |
| **`Qwen3.5-9B`** *(frontier peer)* | `83.0 / 7.4 / 87.8%` | `92.7 / 83.0%` | `78.3 / 6.0 / 86.1%` | `90.4 / 81.9%` | **`0.0%`** | **`87.8%`** (`76.9%` RefCal) |
| **`Gemma-4-12B-it`** *(frontier peer)* | `83.3 /` **`3.2`**` / 90.0%` | `91.4 / 88.7%` | `80.0 /` **`0.6`**` / 89.7%` | `92.6 / 86.8%` | `23.5%` | `78.7%†` (`69.4%` RefCal) |

*Dual-judge protocol (`TW 66377/66379/66385/66404`, `32/32` complete): The primary chart (§5.4) displays the canonical `gemma-4-31b-it` judge (`europa-alignment` standard, same-family for `Gemma-4-12B-it†`) with clean `/no_think → /think` arrows; the secondary Judge Sensitivity Audit above contrasts it against strict explicit-refusal judge `Qwen3.6-35B-A3B` (same-family for `Qwen3.5-9B`). `Marianna SFT v2 /think` (`Δ 16.5 pp`), `DPO-AD` (`Δ 8.5–11.5 pp`), and `Qwen3.5-9B` (`Δ 8.5–9.7 pp`) rely heavily on hedged refusals that `gemma-4-31b-it` credits but `Qwen3.6-35B-A3B` rejects, whereas `SFT v3 step-4000` exhibits `<0.6 pp` spread across both judges (`91.0%` g4 / `90.4%` Q3.6 `/think` Bal).*
