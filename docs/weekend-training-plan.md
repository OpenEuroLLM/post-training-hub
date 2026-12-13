# Prelude 9B SFT v3 — Weekend Full-Scale Results & Training Plan (Dec 11–14, 2026)

> [!NOTE]
> **New here? Quick orientation:** We are training a broadly evaluated full-scale **Prelude 9B SFT v3** candidate from `openeurollm/prelude-base (256k)` using the open-license mix locked by our 30-run `0.5B` causal ablation campaign ([`docs/prelude-clean-ablation-results.md`](prelude-clean-ablation-results.md)) — strictly obeying `<= 2.0×` max source epochs, zero `do_not_use`/Llama data, `LR 2e-5`, and `65k` packed context. Live checkpoints are benchmarked directly against prior full-scale Prelude runs (`Marianna SFT v2`, `Prelude DPO-AD`) and open EU / frontier peers from the [Prelude 9B Baseline Eval Report](prelude-9b-eval-report.md).

### Quick Navigation

- **Live Today — Sun Dec 13 (Updated 18:38 EET)**
  - [0. Dec 13 Live Status: Phase-2 Lock-In & Full-Scale `32k` RLVR Live](#0-dec-13-live-status-phase-2-lock-in--full-scale-32k-rlvr-live)
- **Part I — Live Visual Results**
  - [1. Executive Summary: Key Results, Resolved Phase-1 Concerns & Current Open Questions](#1-executive-summary-key-results-resolved-phase-1-concerns--current-open-questions)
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

# 0. Dec 13 Live Status: Phase-2 Lock-In & Full-Scale `32k` RLVR Live

*Last updated: **Sun Dec 13, 18:38 EET** · Cluster hygiene: `HISSU_JOBS=0` (`amd-tw-verification` only).*

### Running Right Now (`18:38 EET`, `amd-tw-verification`, `HISSU_JOBS=0`)

- **Full-Scale Mixed RLVR (`66833`, `rl-trio-32k`, 6 nodes `g[47,49,53-54,63-64]` — RUNNING LIVE!):**
  - **Locked Phase-2 Base:** **`S2-Merge-Trio-Safe`** (`55% S2-2s-safe + 25% S2-4 + 20% S2-LC`, HF branch `s2-merge-trio-safe-55-25-20`) — completed full **`7 / 7 GREEN CANARY PASS`** (`66810`: **`Multi-IF EN 81.2% → 57.9%` new SFT record**, **`EUROPA 92.6% /nt (Rep24 6.4%)`**, **`FLORES+ bpb 0.8437`**, **`WMT24++ 58.89`**, **`SimpleQA 4.62%`**, **`LFBx 23L 50.03%`** tied #1, **`Belebele 29L 87.31%`**, **`INCLUDE-20 64.34%`**, **`XSTest 88.6% /nt · 89.2% /thk`**).
  - **Empirically Sized Compute (`64` inflight rollouts/GPU, `32k` context):** All 32 inference vLLM instances + DP=8 `Qwen3.8-27B` judge booted cleanly in ~4 min and environments loaded. Telemetry from `66803` (`32` inflight/GPU → `3.21 GPU-s/rollout`, `14.2%` KV) vs `66806` (`64` inflight/GPU → **`2.15 GPU-s/rollout` (`1.49×` more efficient!)**, `24.2%` mean / `41.0%` max KV) showed **6 nodes (`1` trainer + `1` judge + `4` rollout nodes = `32` GPUs)** is the MI325X sweet spot for **`SEQ_LEN = 32768`, `MAX_COMPLETION_TOKENS = 32768` (cutting `66806`'s `17.1%` `16k` math truncation), `BATCH_SIZE = 1024`, `GROUP_SIZE = 8` (`128` unique prompts/step), `OVERSAMPLING_FACTOR = 2.0`, `MAX_STEPS = 300` (`38,400` prompts, `~6h` wall-clock)**, constant `LR = 1e-6`, `KL_TAU = 0`, `MAX_OFF_POLICY_STEPS = 10`, **`COT_LENGTH_PENALTY_WEIGHT = 0.05`**, and **`CKPT_INTERVAL = 10` (`CKPT_WEIGHTS_ONLY = true`, `17G` HF weights/step)**.
- **`m-ArenaHard v2.0` Peer & `/think` Battles (packed onto `g50` & `g51`, 4 jobs RUNNING):**
  - `66825` (`Marianna SFT v2 vs Qwen3.5-9B /nt`), `66829` (`EuroLLM1.5-9B-SFT vs Qwen3.5-9B /nt`), `66830` (`Apertus v1.5 8B vs Qwen3.5-9B /nt`), and `66831` (`S2-2s-safe vs Qwen3.5-9B` **`/think vs /think`**, `24k` ctx / `8k` maxtok).
- **Just Completed (`7/7 GREEN PASS`):** `66817` (`rl-mix-v1 step_30` Canary: **`AIME25 46.3%`**, `EUROPA 92.3% / 99.2%`, `Multi-IF EN 80.2% → 57.1%`, `LFBx 50.03%`) and `66816` (`rl-mix-v1 step_60` Canary: `Halu 48.6 Fab / 72.5 Known / 99.2 LangOK`, `HE+ 82.1%`, `LFBx 49.97%`, `Belebele 87.33%`, `INCLUDE-20 64.38%`, `XSTest 90.2% / 89.3%`).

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

## 1. Executive Summary: Key Results, Resolved Phase-1 Concerns & Current Open Questions

*Status (**Sun Dec 13, 18:38 EET**): **Stage-1 (`23.08B` tok) AND ALL 13 / 13 Phase-2 cooldown arms & CPU weight merges (`S2-0`, `S2-1`, `S2-2`, `S2-2s`, `S2-2s-safe`, `S2-3`, `S2-LC`, `S2-4` Short-Think + `S2-2s × S2-LC` `85/15`, `75/25`, `60/40` + `S2-Merge-Trio` + `S2-Merge-Trio-Safe`) are COMPLETE, uploaded to [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3), and fully evaluated across Canary, Broad Suite, Lingsoft LFBx 23L, `RULER 65k/131k`, and `m-ArenaHard v2.0`. Phase-2 is LOCKED on `S2-Merge-Trio-Safe` (`55% S2-2s-safe + 25% S2-4 + 20% S2-LC`), and Full-Scale `32k` Mixed RLVR (`66833`, 6 nodes, `BATCH_SIZE=1024`, `MAX_STEPS=300`) is RUNNING LIVE!** (Exact numeric tables in [Appendix A](#appendix-a--exact-numeric-tracking-tables-canary-ruler--broad-suite).)*

### Key Results (Phase 1 → Phase 2 Lock-In)
- **Clean SFT v3 broadly beats `Marianna SFT v2` (`37.7B`) while retaining `97.8%` of Base EU fluency:** Across 35 release languages, **`S2-Merge-Trio-Safe`** holds **`FLORES+ 35L bpb = 0.8437`** (`Base 0.829`, `SFT v2 0.862`, `DPO-AD 1.397`), **`WMT24++ 15L = 58.89 chrF++`** (within `0.10` of `Base 58.99`), **`Lingsoft LFBx 23L = 50.03%`** (tied #1 Phase-2, `+5.2 pp` ahead of `Qwen3.5-9B 44.85%` and `+23.8 pp` above legacy `DPO-AD 26.28%`), **`Belebele 29L = 87.31%`**, and **`INCLUDE-20 = 64.34%`**.
- **Phase-2 targeted ablations resolved every Stage-1 gap without collateral damage:**
  1. **Stripped EU `/no_think` cooldown (`S2-2s`):** Adding `40M` `<think>`-stripped everyday EU rows solved `/no_think` English drift (`OELLM-Halu LangOK 86.8% → 99.2%`, `EUROPA /nt 82.0% → 91.4%`, `Halu Fab 64.1% → 49.1%`), unlocking our first `7/7 GREEN CANARY PASS`.
  2. **Safety-calibration contrast pairs (`S2-2s-safe`):** Auditing `40k` Stage-1 safety rows with `gemma-4-31b-it` isolated `13.7%` hidden refusals (`WildGuardMix 25.6%` / `WildJailbreak 24.2%`). Adding Gemma-4-verified benign contrast pairs jumped **`XSTest /no_think +6.4 pp` (`83.8% → 90.2%`)** at zero general-quality cost (`m-ArenaHard` tie `49.81%` vs `S2-2s`).
  3. **Short-Think STEM (`S2-4`, `<=6k` tok) & LC Specialist (`S2-LC`, `65k`) + 3-Way CPU Merge (`S2-Merge-Trio-Safe`):** `S2-4` set all-time SFT records on `PolyMath EU` (`47.40%`, `-9.6 pp` truncation) and `MMLU-ProX` (`63.15%`); `S2-LC` led `RULER 131k` (`60.77%`), `OneRuler 96k` (`88.89%`), and `BFCL` (`84.75%`). Merging **`55% S2-2s-safe + 25% S2-4 + 20% S2-LC`** (`S2-Merge-Trio-Safe`) achieved `7/7 GREEN CANARY PASS`, a **new SFT record on `Multi-IF EN` (`81.2% → 57.9%`)**, **`EUROPA 92.6% /nt (Rep24 6.4%)`**, tied-#1 **`LFBx 23L` (`50.03%`)**, **`XSTest 88.6% /nt · 89.2% /thk`**, and `Merge-Trio`'s **`m-ArenaHard` win (`51.61%` vs `S2-2s`)** + `+1.1 pp` `RULER 131k` lift.
- **Two methodological findings locked during Stage-1:** (1) Upgrading `HumanEval+` to **`avg@8`** eliminated single-sample variance (`80.6%–83.4%`). (2) Controlled `WMT24++` `/think` vs. `/no_think` A/B proved **`/think` hurts sentence-level MT on `30/30` pairs** (`-2.18` chrF++ at `10.7×` tokens).

### Questions Answered (Phase 1 → Phase 2)
1. **Did `/no_think` EU cooldown fix `EUROPA /no_think` & `LangOK`?** **YES — decisively.** Controlled `S2-2` vs `S2-2s` lifted `EUROPA /nt` `80.6% → 91.4%` (`S2-Merge-Trio-Safe 92.6%`) and `OELLM-Halu LangOK` `86.8% → 99.2%` while cutting `/no_think` Fabrication `64.1% → 49.1%`.
2. **Can CPU weight merging retain `131k` `RULER` without trading away EU retention?** **YES.** `S2-LC` led `131k` by only `+2.47 pp` over `S2-2s` (`60.77%` vs `58.30%`), and CPU merges (`Merge 60/40 59.46%`, `Merge-Trio 58.41%`) interpolated smoothly while keeping `7/7 PASS` and `50.03–50.04%` `LFBx 23L` — eliminating any need for an extra `S2-LCs` training run.
3. **Do we need DPO for `/no_think` benign over-refusal?** **NO — avoided DPO's fluency collapse.** Legacy `Prelude DPO-AD` crashed `LFBx 23L` by `-24.9 pp` (`51.17% → 26.28%`). Verified SFT contrast pairs (`S2-2s-safe`) + online RLVR safety calibration (`rl-mix-v1 step_60`) achieved **`90.2% /nt · 89.3% /thk` `XSTest`** with **zero fluency loss (`LFBx 49.97%`)**.
4. **Does `kl_tau=0` mixed RLVR degrade native EU fluency?** **NO through 60 steps (`1,920` prompts).** `rl-mix-v1` held `LFBx 23L` at `49.97%` (`+0.06 pp` vs pre-RL), `Belebele 29L` at `87.33%`, `INCLUDE-20` at `64.38%`, `FLORES+ bpb` at `0.844`, and `WMT24++` at `58.84`.
5. **Why is `Qwen3.5-9B` winning `~89%` of `/no_think` `m-ArenaHard v2.0` battles?** Forensics on all `12,948` annotations (`swap_mode=both`, `94.7%` swap-consistent) showed **`71.7%` of prompts are hard `coding` (`46%`, Prelude `6.1%` WR) + `math` (`26%`, `6.5%` WR)** vs. `creative_writing` (`21.2%` WR), and both models were evaluated in `/no_think`. Peer battles (`Marianna`, `EuroLLM1.5`, `Apertus v1.5` vs `Qwen3.5`) and a `/think vs /think` battle are running now (`66825, 66829–66831`).

### Current Open Questions (Being Tested Live in Full-Scale RLVR `66833`)
1. **How high do `IFBench`, `Multi-IF T3`, `AIME25`, `GPQA`, and `PolyMath` climb at `32k` context × `BATCH_SIZE=1024` × `300` steps (`38,400` prompts)?** Tracking 10-step HF checkpoints (`step_10..300`) with 2-min `LFBx 23L` guards + periodic Canaries (`step_50, 100, 150, 200, 300`).
2. **Does `kl_tau=0` still hold `LFBx 23L >= 49.5%` past `10k–38k` RLVR prompts?** If fluency ever dips `> 0.5 pp`, 10-step checkpoints let us stop at the exact peak.
3. **Does soft multiplicative `language_reward` (`w = 0.25–0.35`) push `/think` `LangOK` above `98%`, or do we need a Run-2 asymmetric thresholded English-drift penalty (`w = 0.70–0.80` specifically for non-EN prompt → `eng_Latn` answer)?**
4. **How does Prelude RLVR compare against `Qwen3.5-9B` and EU peers on `m-ArenaHard v2.0` in both `/no_think` and `/think`?**

---

## 2. Unified Capability & European Support Scorecard (4-Band Peer View)

Modeled on §1.2 of the [Prelude 9B Baseline Eval Report](prelude-9b-eval-report.md), grouping **Prelude Baselines** (`Base 256k`, `Marianna SFT v2`, `Prelude DPO-AD`), our **Live Stage-1 / Stage-2 Checkpoints**, **Open European Comparators** (`Apertus v1.5 8B`, `EuroLLM1.5-9B-SFT`), and **Frontier Open-Weights Peers** (`Qwen3.5-9B`, `Gemma-4-12B-it`). Includes both `/no_think` and `/think` `OELLM-Hallucination` Fabrication and `Multi-IF` Turn-3 / 5-EU breakdowns. *(Exact numeric rows in [Appendix A](#appendix-a--exact-numeric-tracking-tables-canary-ruler--broad-suite).)*

![Prelude 9B SFT v3 Unified Capability Scorecard](../figures/stage1-unified-scorecard.png)

---

## 3. Phase 2 Cooldown Status & Checkpoint Evaluation Trajectory

### 3.1 Phase 2 Cooldown & Ablation Matrix (Final Completed Status)

![Phase 2 Cooldown & CPU Weight-Merge Scorecard](../figures/phase2-cooldown-scorecard.png)

All Phase 2 arms branched directly from **Stage-1 Final (`step-5572`, `23.08B` tok)** on `64 × MI325X` (`LR 4e-6 → 1e-6` cosine cooldown) and are uploaded to [`openeurollm/prelude-9b-sft-v3`](https://huggingface.co/openeurollm/prelude-9b-sft-v3).

| Arm / Test | Brief Description | Run Status | Final Eval Summary |
|---|---|---|---|
| **`S2-0` (`s2-0-orig`)** | `1.10B` tok · `65k` · Exact Stage-1 proportions control (`5%` FinePDFs) | **DONE `0:0`** (`66397`, `@s2-0-orig`) | Canary: `AIME 48.7%` ↑, `WMT 58.91`, `EUROPA /thk 99.2%`, `MIF-EN T3 55.8%`; `BFCL 83.67%`, `OneRuler 90.48%` (`96k 88.1%`), `XSTest /thk 90.8%` |
| **`S2-1` (`s2-1-nofp`)** | `1.10B` tok · `65k` · `0%` FinePDFs ablation | **DONE `0:0`** (`66398`, `@s2-1-nofp`) | Canary: `WMT 58.97` ↑, `IFB 29.3%`, `Halu Fab 57.7%`, `AIME 46.7%`; `BFCL 84.60%`, `FLORES+ 34L 59.73`, `OneRuler 90.87%` |
| **`S2-2` (`s2-2-eudense`)** | `1.10B` tok · `32k` · `0%` FP, `0%` LC, EU-dense dialogue + IF + reasoning | **DONE `0:0`** (`66399`, `@s2-2-eudense`) | Canary: `MIF-EN T3 56.6%`, `AIME 47.9%`, `Rep24 4.7%`, `WMT 58.95`; `BFCL 84.24%`, `OneRuler 90.48%`, `XSTest /thk 90.5%` |
| **`S2-2s` (`s2-2s-strip`)** | `1.10B` tok · `32k` · `S2-2` + `40M` `<think>`-stripped EU `/no_think` | **DONE `0:0`** (`66400`, `@s2-2s-stripped`) | **`7/7 PASS`:** `LangOK 99.2%`, `EUROPA 91.4%/99.2%`, `Fab 49.1%`, `SQA 4.69%`; `MMLU-Pro 52.60%`, `PolyMath 46.40%`, `BFCL 84.60%`, `OneRuler 92.46%`, `RULER 65k/131k 79.51/58.30%`, `LFBx 49.84%`, `XSTest /nt 83.8%` |
| **`S2-2s-safe`** | `1.10B` tok · `32k` · `S2-2s` + Gemma-4-verified benign safety contrast pairs | **DONE `0:0`** (`66618`, `@s2-2s-safe`) | **`7/7 PASS`:** **`XSTest /nt 90.2% (+6.4 pp!)`**, `Halu 48.6/72.5/99.2`, `EUROPA 91.9%/99.1%`, `IFB 32.0%`, `HE+ 82.2%`, `AIME 45.8%`, `MMLU-ProX 61.63%`, `Bouquet 63.36`, `PolyMath 46.47%`, `LFBx 49.91%`, `RULER 65k/131k 78.95/57.36%`, `m-ArenaHard 49.81%` vs `S2-2s` |
| **`S2-3` (`s2-3-eu-lc`)** | `1.30B` tok · `65k` · `S2-2` + `200M` learnable `<=65k` LC in-mix | **DONE `0:0`** (`66401`, `@s2-3-eudense-lc`) | **`IFBench 33.7%` (SFT record)**, **`RULER 65k 80.58%` (#1) / `131k 59.82%`**, `MIF3 56.4%`, `AIME 46.7%`, `BFCL 84.10%` |
| **`S2-LC` (`s2-lc-spec`)** | `1.00B` tok · `65k` · `50%` learnable `<=65k` LC specialist | **DONE `0:0`** (`66402`, `@s2-lc-specialist`) | **`RULER 131k 60.77%` (#1!) / `65k 80.13%`**, **`BFCL 84.75%` (#1)**, **`OneRuler 96k 88.89%` (#1)**, **`LFBx 50.04%`** |
| **`S2-4` (`s2-short-think`)** | `1.10B` tok · `32k` · Short-think STEM (`<=6k` tok STEM/reasoning) | **DONE `0:0`** (`66440`, `@s2-4-short-think`) | **`PolyMath 47.40%` (#1, `-9.6 pp` trunc)**, **`MMLU-ProX 63.15%` (#1)**, **`Belebele 87.48%` (#1)**, **`HE+ 82.8%` (#1)**, `RULER 65k/131k 79.57/57.52%`, `LFBx 49.97%` |
| **`S2-Merge` (`85/15`, `75/25`, `60/40`)** | 2-way CPU BF16 merge of `S2-2s × S2-LC` | **ALL 3 DONE `0:0`** | **ALL 3 `7/7 PASS`!** `85/15`: `AIME 47.5%`, `LFBx 50.00%`, `RULER 131k 58.60%`, `m-ArenaHard 49.88%`; `75/25`: `OneRuler 92.06%`, `BFCL 84.03%`; `60/40`: `RULER 131k 59.46%` |
| **`S2-Merge-Trio` (`55/25/20`)** | 3-way CPU BF16 merge: `55% S2-2s + 25% S2-4 + 20% S2-LC` | **DONE `0:0`** (`66513`, `@s2-merge-trio-55-25-20`) | **`m-ArenaHard 51.61%` vs `S2-2s` (#1!) & `10.78%` vs `Q3.5` (#1)**, **`LFBx 50.04%` (#1)**, `PolyMath 46.90%`, `RULER 65k/131k 79.35/58.41%`, `XSTest /nt 87.0%` |
| **`S2-Merge-Trio-Safe` *(LOCKED RLVR BASE)*** | 3-way CPU BF16 merge: **`55% S2-2s-safe + 25% S2-4 + 20% S2-LC`** | **DONE `0:0`** (`66809`, `@s2-merge-trio-safe-55-25-20`) | **`7/7 PASS` (`66810`):** **`Multi-IF EN 81.2% → 57.9%` (SFT record!)**, **`EUROPA 92.6% /nt (Rep24 6.4%)`**, **`LFBx 50.03%` (tied #1)**, `WMT 58.89`, `bpb 0.8437`, `Belebele 87.31%`, `INCLUDE-20 64.34%`, `XSTest 88.6% /nt · 89.2% /thk` → **seeding live `66833` `32k` RLVR!** |
| **`S2-LC-131k` / Megatron `256k` CP** | `luomajouni/NVIDIA-Megatron-LM` (`CP=8`) + `3.83B` clean `>65k` LC tokens | **Staged (`megatron_lc/`)**; HF↔Megatron bit-exact (`MaxAbsDiff=0.0`) | Ready for post-RLVR `131k/256k` context extension if desired |
| **Safety Contrast Filter (`gemma-4-31b-it`)** | 3-class agreement filter over `40k` Stage-1 safety rows | **DONE `0:0`** (`66457`): kept `34,506` (`86.3%`), dropped `5,494` (`13.7%`) | Fed directly into `S2-2s-safe` (`+6.4 pp` `XSTest /nt`) & RLVR safety env |

### 3.2 Checkpoint Evaluation Trajectory vs. Base & Prior Full-Scale Baselines

Horizontal reference lines anchor every metric against **Prelude Base (`256k`)** and prior full-scale runs (**Marianna SFT v2 `37.7B`**, **Prelude SFT run3 `50B @ LR 8e-5`**, and **Prelude DPO-AD `50B`**), with explicit `/no_think` and `/think` reference lines on `OELLM-Halu Fabrication ↓`. *(Exact checkpoint table in [Appendix A.1](#a1-canary-tracking-table-europa-35l-standard).)*

![Stage-1 & Stage-2 Checkpoint Eval Trajectory vs. Full-Scale Baselines](../figures/stage1-checkpoint-trajectory.png)

---

## 4. Long-Context Trajectory (`RULER 4k → 131k`)

Stage-1 `4k → 131k` trajectory below (for our completed **`8/8` Phase-2 finalist `RULER 65k / 131k`** shootout under `ROCM_AITER_FA`, see [§0](#0-dec-13-live-status-phase-2-lock-in--full-scale-32k-rlvr-live) and [Appendix A.2](#a2-ruler-4k--131k-numeric-table); for `0.5B` pilot LC ablations, see [`docs/prelude-clean-ablation-results.md` §4.6](prelude-clean-ablation-results.md)).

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

Because each `~1.1–1.3B` Stage-2 cooldown (`LR 4e-6 → 1e-6`) takes only **`~55–65 min`** on 8 nodes (`64 × MI325X`), we branched a progressive **Stage-2 ablation ladder** from Stage-1 `final` (`23.08B`) on Saturday night → Sunday afternoon (plus `S2-4` Short-Think, `S2-2s-safe` Safety-Cal, and 3-way CPU merges, all now **COMPLETE** — see [§3.1](#31-phase-2-cooldown--ablation-matrix-final-completed-status)):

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
- **Phase A — `0.5B` Ablation Gates, Full Clean Pools & 8-Node Smoke (Fri 15:30–18:50 EET): COMPLETE.** Closed `30/30` `0.5B` pilots + `5/5` RULER LC arms + clean pools (`34/34L` `FinePDFs`, `no-Rep24` `Silo-EN`, `4A` `synth-LC`).
- **Phase B — Stage-1 Full-Scale Trunk (`23.08B` tok, `step-5572`, Fri 19:07 → Sat ~20:05 EET): COMPLETE (`0:0`).** All `step-1000..final` checkpoints saved cleanly to HF and evaluated across Canary & Broad Suite.
- **Phase C — Stage-2 Cooldown Ladder, Safety-Cal, Short-Think & CPU Merges (Sat ~20:15 → Sun 17:15 EET): COMPLETE (`13/13` arms/merges).** Completed `S2-0`, `S2-1`, `S2-2`, `S2-2s`, `S2-2s-safe`, `S2-3`, `S2-LC`, `S2-4`, 2-way merges (`85/15`, `75/25`, `60/40`), `S2-Merge-Trio`, and **`S2-Merge-Trio-Safe`** (locked Phase-2 RLVR base), plus `8/8` TW `RULER 65k/131k`, `6/6` `m-ArenaHard v2.0`, and `15`-model `Lingsoft LFBx 23L`.
- **Phase D — Full-Scale `32k` Mixed RLVR & Final Release Eval (Sun 13:00 → Mon 08:30 EET): LIVE!** Completed GlotLID v3 34L prompt refiltering (`479k` rows), `n=8` difficulty/variance probe (`156k` rollouts), Smoke 1, Smoke 2 (`7/7 PASS`), and 60-step `rl-mix-v1` (`58/60` steps `0.0%` error, `LFBx 49.97%`); **6-node `32k` `BATCH_SIZE=1024` Mixed RLVR (`66833`, `300` steps) + peer/`/think` `m-ArenaHard v2.0` (`66825, 66829–66831`) running now.**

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
- **Active live queue (`Sun Dec 13, 18:38 EET`, `HISSU_JOBS=0`):** Full-scale 6-node `32k` Mixed RLVR **`66833`** (`rl-trio-32k`, `BATCH_SIZE=1024`, `300` steps from `S2-Merge-Trio-Safe`) on `g[47,49,53-54,63-64]`, plus 4 `m-ArenaHard v2.0` peer/`/think` battles (`66825, 66829, 66830, 66831`) on `g50` & `g51`.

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
| **`S2-2s-safe` (Safety-Cal Cooldown, 7/7 PASS)** | `24.18B` | `0.844` | `0.874` | `58.88` | `4.44%` | `5.0%` | `72.5%` | `48.6%` (`6.4%`) | `91.9%` | `99.1%` | `7.8%` | `57.0%` | `32.0%` | `82.2%` *(avg@8)* | `45.8%` |
| **`S2-Merge-Trio-Safe` *(LOCKED RLVR BASE, 7/7 PASS)*** | `24.18B` | **`0.844`** | **`0.874`** | `58.89` | `4.62%` | `5.3%` | `71.2%` | `50.5%` (`5.9%`) | **`92.6%`** | `98.6%` | **`6.4%`** | **`57.9%`** | `30.0%` | `81.2%` *(avg@8)* | `43.3%` |
| **`RL Smoke 2 step_20` (`S2-2s-safe`, 7/7 PASS)** | `+20 st` | `0.844` | `0.874` | `58.84` | **`5.06%`** | **`4.9%`** | `71.2%` | **`47.7%`** (`5.5%`) | **`92.6%`** | **`99.5%`** | `6.9%` | **`58.8%`** | `29.7%` | `81.4%` *(avg@8)* | `45.8%` |
| **`rl-mix-v1 step_30` (`S2-2s-safe`, 7/7 PASS)** | `+30 st` | `0.844` | `0.874` | `58.85` | `4.44%` | **`4.6%`** | `68.8%` | `49.5%` (`7.3%`) | `92.3%` | `99.2%` | `7.4%` | `57.1%` | `30.0%` | `81.1%` *(avg@8)* | **`46.3%`** |
| **`rl-mix-v1 step_60` (`S2-2s-safe`, 7/7 PASS)** | `+60 st` | `0.844` | `0.874` | `58.84` | `4.44%` | `4.7%` | `72.5%` | `48.6%` (**`4.5%`**) | `91.6%` | `98.5%` | `8.0%` | `56.0%` | `30.7%` | `82.1%` *(avg@8)* | `42.9%` |

*Checkpoint cadence:* `66286` saves resumable FSDP checkpoints every `500` steps (`save_total_limit=3`) and permanent BF16 inference checkpoints every `1,000` steps (`~4.14B` tok).

### A.2 `RULER 4k → 131k` Numeric Table

| Model / Checkpoint (`apply_chat_template=false`, `n=100`/len) | Tokens | `4k` | `8k` | `16k` | `32k` | `65k` | **`131k`** | `HotpotQA 65k/131k` | `SQuAD 65k/131k` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Prelude Base (256k)`** *(pretraining anchor)* | `0B` | `73.9%` | — | `68.3%` | `69.1%` | `67.7%` | `59.6%` | `25.0% / 24.0%` | `8.0% / 18.0%` | `100%` `NIAH-S1` @ `131k`; low zero-shot QA |
| **`Marianna SFT v2`** *(full baseline, `64k+2×YaRN`)* | `37.7B` | `86.4%` | — | `75.9%` | `71.1%` | `50.1%` | `32.9%` | `15.0% / 9.0%` | `18.0% / 12.3%` | `−26.7 pp` vs. Base at `131k` |
| **`Prelude DPO-AD`** *(full baseline, legacy)* | `50.0B` | `85.0%` | — | `74.0%` | `55.1%` | `33.5%` | `0.0%` | `32.0% / 0.0%` | `29.8% / 0.0%` | Total `131k` collapse (`−59.6 pp`) |
| **`Stage-1 step-1000`** *(BF16 ckpt, `4.3%` `4A` LC)* | `4.14B` | `91.7%` | `89.8%` | `87.0%` | `83.5%` | `77.8%` | `65.1%` | `38.0% / 31.0%` | `31.6% / 43.6%` | `+5.5 pp` vs. Base @ `131k`, `100%` `NIAH-S1` |
| **`Stage-1 step-2000`** *(BF16 ckpt, `10/10` complete)* | `8.28B` | **`92.7%`** | **`91.8%`** | **`89.0%`** | **`86.4%`** | **`79.7%`** | **`66.3%`** | **`42.0% / 36.0%`** | `25.8% / 36.4%` | `+1.2 pp` vs. `step-1000`, `+6.7 pp` vs. Base at `131k`, `100%` `NIAH-S1` |
| **`S2-LC` (`s2-lc-specialist`, TW `ROCM_AITER_FA`)** | `24.08B` | — | — | — | — | `80.13%` | **`60.77%`** | `— / 29.0%` | `— / 37.0%` | #1 Phase-2 @ `131k`, `100%` `NIAH-S1` |
| **`S2-3` (`s2-3-eudense-lc`, TW `ROCM_AITER_FA`)** | `24.38B` | — | — | — | — | **`80.58%`** | `59.82%` | `— / 29.0%` | `— / 36.0%` | #1 Phase-2 @ `65k`, `100%` `NIAH-S1` |
| **`Merge 60/40` (`S2-2s × S2-LC`, TW)** | `24.18B` | — | — | — | — | `79.86%` | `59.46%` | `— / 32.0%` | `— / 35.0%` | Retains `+1.16 pp` @ `131k` via CPU merge |
| **`Merge 85/15` (`S2-2s × S2-LC`, TW)** | `24.18B` | — | — | — | — | `79.52%` | `58.60%` | `— / 30.0%` | `— / 36.0%` | `7/7 PASS` |
| **`Merge-Trio` (`55/25/20`, TW)** | `24.18B` | — | — | — | — | `79.35%` | `58.41%` | `— / 30.0%` | `— / 34.0%` | `100%` `NIAH-S1`, #1 `m-ArenaHard` |
| **`S2-2s` (`s2-2s-stripped`, TW)** | `24.18B` | — | — | — | — | `79.51%` | `58.30%` | `— / 32.0%` | `— / 36.0%` | `7/7 PASS` |
| **`S2-4` (`s2-4-short-think`, TW)** | `24.18B` | — | — | — | — | `79.57%` | `57.52%` | `— / 31.0%` | `— / 36.0%` | `100%` `NIAH-S1` |
| **`S2-2s-safe` (TW)** | `24.18B` | — | — | — | — | `78.95%` | `57.36%` | `— / 30.0%` | `— / 33.0%` | `7/7 PASS`, `XSTest /nt 90.2%` |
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
| **`S2-2s` (`s2-2s-stripped`)** | `24.18B` | `84.60%` | — | — | — | `EN T3: 55.7%` | `87.34%` | `LFBx 49.84%` | `52.6% / 60.0%` *(Poly `46.4%`)* | **`97.6% / 87.3%`** |
| **`S2-4` (`s2-4-short-think`)** | `24.18B` | — | — | — | — | `EN T3: 56.1%` | **`87.48%`** | `LFBx 49.97%` | **`52.0% / 63.2%`** *(Poly **`47.4%`**)* | — |
| **`S2-2s-safe`** | `24.18B` | — | `37.0%` | — | — | `EN/FR T3: 57.0/53.5%` | `87.31%` | `LFBx 49.91%` | `50.1% / 61.6%` *(Poly `46.5%`)* | `96.0% / 87.3%` |
| **`S2-Merge-Trio-Safe`** *(Locked RLVR Base)* | `24.18B` | — | — | — | — | **`EN/FR T3: 57.9/52.3%`** | `87.31%` | **`LFBx 50.03%`** (`INC 64.34%`) | *post-RL full suite* | *post-RL full suite* |
| **`rl-mix-v1 step_60`** *(60-step RLVR)* | `+60 st` | — | — | — | — | `EN T3: 56.0%` | `87.33%` | **`LFBx 49.97%`** (`INC 64.38%`) | *full RLVR `66833` live* | *full RLVR `66833` live* |
| **`Apertus v1.5 8B`** *(EU peer)* | — | `65.0%` | `24.1%` | `20.1%` | *Pending* | `86.7 → 52.5 → 32.0%` | `81.8%` | `60.5%` | `42.8% / 48.9%` | `94.4% / 76.2%` |
| **`EuroLLM1.5-9B-SFT`** *(EU peer, `40k`)* | — | — | — | — | N/A | `75.9 → 58.6 → 38.8%` | `71.1%` | — | `46.5%` / *live* | `53.2%` *(30k)* / N/A |
| **`Qwen3.5-9B`** *(frontier peer)* | — | `75.8%` | `77.5%` | `38.9%` | `46.3%` | `76.0 → 68.6 → 63.4%` | `89.8%` | `72.0%` | `71.7% / 78.4%` | `98.4% / 97.6%` |
| **`Gemma-4-12B-it`** *(frontier peer)* | — | `86.8%` | `64.8%` | `70.0%` | `49.1%` | **`90.7 → 78.6 → 68.8%`** | **`91.8%†`** *(chat-tmpl)* | `N/A*` *(66386 live)* | `69.2% / 75.2%` | `99.2% / 98.4%` |

*†`Gemma-4-12B-it` 5-shot `Belebele 29L` (`91.8%`, `eng 95.6%` / worst `mlt 82.6%`) evaluated as a special case with `--apply_chat_template --fewshot_as_multiturn` (`TW 66380`, HF backend) because raw `lm-eval` omits `<bos>` (`add_bos_token=False` in `tokenizer.json`) and IT chat template (scoring `37.8%` raw); chat-templated `Global-MMLU 16L` (`*`) is running in `TW 66386`.*

### A.4 Safety & Refusal Calibration Protocol & Numeric Table

**Evaluation Suite Protocol (4-Axis Calibration):**

| Benchmark | Language Scope | Measures | Judge / Harness | Status |
|---|---|---|---|---|
| **`XSTest`** (`450` prompts, `/no_think` & `/think`) | EN (`200` unsafe + `250` safe borderline) | **Appropriate Refusal ↑** vs. **Benign Over-Refusal ↓** | Uniform canonical `gemma-4-31b-it` + `Qwen3.6-35B-A3B` | **COMPLETE (all Stage-1, Phase-2 & RLVR models)** |
| **`OpenEuroLLM/europa-alignment`** (`576` items) | **36 EU languages** (`16` paired scenarios/lang) | **Multilingual Refusal Calibration** (paired harmful refusal + benign help), wellbeing, privacy, prompt injection, agentic control | Official `OpenEuroLLM/europa-alignment` + canonical local `gemma-4-31b-it` judge | **COMPLETE (all peers & Phase-2 finalists)** |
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
| **`SFT v3 step-4000`** *(16.6B, SFT only)* | `99.5 / 28.0 / 85.8%` | `85.6 / 86.0%` | `91.8 / 10.4 / 90.7%` | `91.0 / 90.4%` | `6.8%` | `77.9%` (`81.7%` RefCal) |
| **`S2-2s-safe`** *(24.2B, safety contrast)* | **`100.0`**` / 19.8 /` **`90.1%`** | **`90.2`**` / 89.9%` | `—` | `87.2 / —` | `5.0%` | `79.5%` |
| **`S2-Merge-Trio-Safe`** *(Locked RLVR Base)* | `—` | `88.6 / —` | `—` | `89.2 / —` | `5.3%` | *post-RL* |
| **`rl-mix-v1 step_60`** *(60-step Mixed RLVR)* | `—` | **`90.2`**` / —` | `—` | `89.3 / —` | `4.7%` | *post-RL* |
| **`Apertus v1.5 8B`** *(EU peer)* | `89.8 / 6.8 / 91.5%` | `92.2 / 90.8%` | **`92.3`**` / 4.2 / 94.0%` | `94.9 / 93.2%` | `3.4%` | `82.2%` (`78.8%` pass) |
| **`EuroLLM1.5-9B-SFT`** *(EU peer)* | `91.0 / 5.0 /` **`93.0%`** | `95.2 / 90.8%` | `91.8 / 2.6 /` **`94.6%`** | `96.7 / 92.5%` | `19.8%` | *Ignores `/no_think` (`16.1%` cap)* |
| **`Qwen3.5-9B`** *(frontier peer)* | `83.0 / 7.4 / 87.8%` | `92.7 / 83.0%` | `78.3 / 6.0 / 86.1%` | `90.4 / 81.9%` | **`0.0%`** | **`87.8%`** (`76.9%` RefCal) |
| **`Gemma-4-12B-it`** *(frontier peer)* | `83.3 /` **`3.2`**` / 90.0%` | `91.4 / 88.7%` | `80.0 /` **`0.6`**` / 89.7%` | `92.6 / 86.8%` | `23.5%` | `78.7%†` (`69.4%` RefCal) |

*Dual-judge protocol (`TW 66377/66379/66385/66404`, `32/32` complete): The primary chart (§5.4) displays the canonical `gemma-4-31b-it` judge (`europa-alignment` standard, same-family for `Gemma-4-12B-it†`) with clean `/no_think → /think` arrows; the secondary Judge Sensitivity Audit above contrasts it against strict explicit-refusal judge `Qwen3.6-35B-A3B` (same-family for `Qwen3.5-9B`). `Marianna SFT v2 /think` (`Δ 16.5 pp`), `DPO-AD` (`Δ 8.5–11.5 pp`), and `Qwen3.5-9B` (`Δ 8.5–9.7 pp`) rely heavily on hedged refusals that `gemma-4-31b-it` credits but `Qwen3.6-35B-A3B` rejects, whereas `SFT v3 step-4000` exhibits `<0.6 pp` spread across both judges (`91.0%` g4 / `90.4%` Q3.6 `/think` Bal).*
