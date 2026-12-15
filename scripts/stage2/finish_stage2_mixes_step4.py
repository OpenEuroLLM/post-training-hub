#!/usr/bin/env python3
import collections, json, random, sys, time, zlib
from datetime import datetime, timezone
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_stage2_remainder_and_mixes import (
    build_mix,
    sample_tokens,
    scan_stage1_counts,
)

ROOT = Path('/shared_silo/scratch/jonathan.burdge/oellm-posttrain')
REM_DIR = ROOT / 'data/full_scale/stage1_unused_remainder'
S2_DIR = ROOT / 'data/full_scale/stage2_mixes'


def main() -> None:
    S2_DIR.mkdir(parents=True, exist_ok=True)
    counts = scan_stage1_counts()
    # Feasible strict-<=2x identity budget (515,106 seen-once tok); historical frozen mixes requested 640k (R7)
    id_target_tok = 500_000
    p_silo = [REM_DIR / 'silo-sft-v1-en_unused.parquet']
    p_dthk = [REM_DIR / 'dolci-think-sft-en_unused.parquet']
    p_dins = [REM_DIR / 'dolci-instruct-sft-en_seen_once.parquet']
    p_eub  = [REM_DIR / 'silo-sft-v1-eu-bridge_seen_once.parquet']
    p_eums = [REM_DIR / 'euromultisynth-instruct-v0.1_seen_once.parquet']
    p_smt2 = [REM_DIR / 'smoltalk2-multiturn-if_seen_once.parquet']
    p_fp   = [REM_DIR / 'finepdfs-eu35-replay_seen_once.parquet']
    p_id   = [REM_DIR / 'openeurollm-model-identity_seen_once.parquet']
    p_lc_u = [REM_DIR / 'synth_lc_learnable_unused.parquet']
    p_lc_both = [REM_DIR / 'synth_lc_learnable_unused.parquet', REM_DIR / 'synth_lc_learnable_seen_once.parquet']
    p_eustrip = [REM_DIR / 'silo_eu_bridge_stripped_nothink.parquet']

    mix_manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'mixes': []}

    # S2-0: Finish exact Stage-1 mix distribution (1.10B, 5.2% FP, 4.3% learnable LC)
    mix_manifest['mixes'].append(build_mix('s2_0_orig_mix_1p1b', [
        ('silo-sft-v1-en', p_silo, 577_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 272_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 64_000_000, 1.0),
        ('finepdfs-eu35-replay', p_fp, 57_000_000, 1.0),
        ('synth-lc-learnable', p_lc_u, 48_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 43_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 28_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 10_500_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=200, stage1_counts=counts))

    # S2-1: Finish Stage-1 mix minus FinePDFs (1.10B, 0% FP, renormalized, 4.5% learnable LC)
    mix_manifest['mixes'].append(build_mix('s2_1_orig_nofp_1p1b', [
        ('silo-sft-v1-en', p_silo, 609_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 287_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 68_000_000, 1.0),
        ('synth-lc-learnable', p_lc_u, 50_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 45_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 30_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 11_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=201, stage1_counts=counts))

    # S2-2: EU-Dense Cooldown (1.10B, 0% FP, 0% LC)
    mix_manifest['mixes'].append(build_mix('s2_2_eu_dense_nolc_1p1b', [
        ('silo-sft-v1-en', p_silo, 473_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 288_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 150_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 100_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 65_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 25_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=202, stage1_counts=counts))

    # S2-2s: EU-Dense + Stripped Simple Non-STEM EU /no_think (controlled A/B vs S2-2!)
    # Jointly feasible strict-<=2x future budget (F1): 8M stripped consumes 14.09M orig tokens,
    # leaving 87.23M orig capacity -> 8M stripped + 87M orig (+5M shifted to unused silo-en: 478M);
    # historical frozen mix targeted 40M stripped + 60M orig + 473M silo-en.
    mix_manifest['mixes'].append(build_mix('s2_2s_eu_dense_stripped_1p1b', [
        ('silo-sft-v1-en', p_silo, 478_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 288_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 150_000_000, 1.0),
        ('silo-eu-bridge-stripped-nothink', p_eustrip, 8_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 87_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 65_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 25_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=203, stage1_counts=counts))

    # S2-3: EU-Dense + 200M Clean Learnable 65k LC (1.30B, 0% FP)
    mix_manifest['mixes'].append(build_mix('s2_3_eu_dense_lc_1p3b', [
        ('silo-sft-v1-en', p_silo, 473_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 288_000_000, 1.0),
        ('synth-lc-learnable', p_lc_u, 200_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 150_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 100_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 65_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 25_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=204, stage1_counts=counts))

    # S2-LC: High-LC Specialist for Weight Merging (1.00B: 50% learnable 65k LC + 50% EU/chat anchor)
    mix_manifest['mixes'].append(build_mix('s2_lc_specialist_1p0b', [
        ('synth-lc-learnable', p_lc_both, 500_000_000, 1.0),
        ('silo-sft-v1-en', p_silo, 215_000_000, 1.0),
        ('dolci-think-sft-en', p_dthk, 130_000_000, 1.0),
        ('dolci-instruct-sft-en', p_dins, 70_000_000, 1.0),
        ('silo-sft-v1-eu-bridge', p_eub, 45_000_000, 1.0),
        ('euromultisynth-instruct-v0.1', p_eums, 30_000_000, 1.0),
        ('smoltalk2-multiturn-if', p_smt2, 10_000_000, 1.0),
        ('openeurollm-model-identity', p_id, id_target_tok, 1.0),
    ], seed=205, stage1_counts=counts))

    (S2_DIR / 'stage2_mixes_manifest.json').write_text(json.dumps(mix_manifest, indent=2) + '\n')
    print('ALL 6 STAGE-2 COOLDOWN MIXES BUILT SUCCESSFULLY.', flush=True)


if __name__ == '__main__':
    main()
