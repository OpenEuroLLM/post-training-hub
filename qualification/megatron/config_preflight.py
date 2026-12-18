from pathlib import Path
import argparse
import sys
import json
import hashlib
import os
import traceback

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
p.add_argument("--config", type=Path, required=True)
p.add_argument("--control", type=Path, required=True)
p.add_argument("--samples", type=int, default=16)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
root = a.root.resolve()
sys.path[:0] = [str(root / "megatron-native"), str(root / "megatron-bridge/src")]
result = {
    "scope": "native config-only Qwen3 provider and full argument parse/validation; no model allocation",
    "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "control_sha256": hashlib.sha256(a.control.read_bytes()).hexdigest(),
    "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
}
try:
    from transformers import AutoConfig
    from megatron.bridge import AutoBridge

    hf = AutoConfig.from_pretrained(a.config.parent, local_files_only=True)
    provider = AutoBridge.from_hf_config(hf).to_megatron_provider(load_weights=False)
    attrs = [
        "num_layers",
        "hidden_size",
        "ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "kv_channels",
        "vocab_size",
        "make_vocab_size_divisible_by",
        "should_pad_vocab",
        "layernorm_epsilon",
        "normalization",
        "qk_layernorm",
        "rotary_base",
        "rotary_percent",
        "rotary_interleaved",
        "share_embeddings_and_output_weights",
        "add_bias_linear",
        "add_qkv_bias",
        "gated_linear_unit",
        "seq_length",
    ]
    result["provider"] = {k: getattr(provider, k, None) for k in attrs}
    expected = {
        "num_layers": 36,
        "hidden_size": 4096,
        "ffn_hidden_size": 12288,
        "num_attention_heads": 32,
        "num_query_groups": 8,
        "kv_channels": 128,
        "vocab_size": 262145,
        "make_vocab_size_divisible_by": 1,
        "should_pad_vocab": False,
        "layernorm_epsilon": 1e-6,
        "normalization": "RMSNorm",
        "qk_layernorm": True,
        "rotary_base": 20000000,
        "rotary_percent": 1.0,
        "rotary_interleaved": False,
        "share_embeddings_and_output_weights": False,
        "add_bias_linear": False,
        "add_qkv_bias": False,
        "gated_linear_unit": True,
        "seq_length": 262144,
    }
    assert result["provider"] == expected, {"expected": expected, "actual": result["provider"]}
    result["provider_matches_released_architecture"] = True
    from megatron.training.arguments import parse_args, validate_args

    control = json.loads(a.control.read_text())
    sys.argv = ["pretrain_gpt.py"] + control["megatron_args"]
    os.environ["WORLD_SIZE"] = "8"
    os.environ["RANK"] = "0"
    args = validate_args(parse_args())
    args.tokenizer_model = str(root / "tokenizer-released")
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer

    tokenizer = build_tokenizer(args)
    assert tokenizer.vocab_size == args.padded_vocab_size == 262145
    result["tokenizer"] = {
        "vocab_size": tokenizer.vocab_size,
        "padded_vocab_size": args.padded_vocab_size,
        "eod": tokenizer.eod,
    }
    result["tokenizer_build_passed"] = True
    # Exercise the actual JSONL loader, split builder and index mapping, not an
    # injected row list. The authored extra keys must not disturb native loading.
    import torch
    from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
    from megatron.core.datasets.blended_megatron_dataset_builder import (
        BlendedMegatronDatasetBuilder,
    )
    from megatron.training.datasets.packed_sft_dataset import PackedSFTDataset
    from megatron.training.datasets.data_samplers import MegatronPretrainingSampler

    rows_path = root / control["common_rows"]
    frozen_rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    data_config = GPTDatasetConfig(
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=([str(rows_path)], None),
        split=args.split,
        tokenizer=tokenizer,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=False,
        create_attention_mask=False,
    )
    train, valid, test = BlendedMegatronDatasetBuilder(
        PackedSFTDataset, [a.samples, 0, 0], lambda: True, data_config
    ).build()
    assert valid is None and test is None
    assert train.indices.tolist() == list(range(16)) and len(train) == a.samples
    for index in range(a.samples):
        row = frozen_rows[index % len(frozen_rows)]
        got = train[index]
        assert got["tokens"].tolist() == row["tokens"][:-1]
        assert got["labels"].tolist() == row["tokens"][1:]
        assert got["loss_mask"].tolist() == row["loss_mask"][1:]
        assert got["position_ids"].tolist() == list(range(512))
        assert got["cu_seqlens"].dtype == torch.int32
        assert got["cu_seqlens"].tolist() == got["cu_seqlens_padded"].tolist() == [0, 512]
    rank_indices = {
        str(rank): list(
            MegatronPretrainingSampler(
                total_samples=a.samples,
                consumed_samples=0,
                micro_batch_size=1,
                data_parallel_rank=rank,
                data_parallel_size=2,
            )
        )
        for rank in range(2)
    }
    assert rank_indices == {
        "0": [[i] for i in range(0, a.samples, 2)],
        "1": [[i] for i in range(1, a.samples, 2)],
    }
    result["native_dataset_builder"] = {
        "passed": True,
        "rows": len(train),
        "indices": train.indices.tolist(),
        "data_parallel_rank_indices": rank_indices,
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "actual_gpu_get_batch_executed": False,
    }

    keys = [
        "world_size",
        "data_parallel_size",
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "seq_length",
        "vocab_size",
        "padded_vocab_size",
        "make_vocab_size_divisible_by",
        "layernorm_epsilon",
        "rotary_base",
        "calculate_per_token_loss",
        "packed_sft",
        "dataloader_type",
        "split",
        "train_iters",
        "micro_batch_size",
        "global_batch_size",
        "use_distributed_optimizer",
        "lr",
        "weight_decay",
        "adam_beta1",
        "adam_beta2",
        "adam_eps",
        "clip_grad",
        "accumulate_allreduce_grads_in_fp32",
        "main_grads_dtype",
        "main_params_dtype",
        "params_dtype",
    ]
    result["validated_args"] = {k: getattr(args, k, None) for k in keys}
    assert args.layernorm_epsilon == 1e-6
    assert args.accumulate_allreduce_grads_in_fp32
    assert args.data_parallel_size == 2 and args.split == "100,0,0"
    assert args.dataloader_type == "single" and args.calculate_per_token_loss
    result["argument_validation_passed"] = True
except Exception as e:
    result["error"] = f"{type(e).__name__}: {e}"
    result["traceback"] = traceback.format_exc()
a.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
print(json.dumps(result, indent=2, default=str))
raise SystemExit(0 if result.get("argument_validation_passed") else 1)
