from pathlib import Path
import ast
import types
import json
import hashlib
import argparse
from typing import Optional, Tuple

import torch
from transformers.loss.loss_utils import fixed_cross_entropy

parser = argparse.ArgumentParser(
    description="CPU native loss helper check; no distributed model execution."
)
parser.add_argument("--megatron", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
SOURCE = args.megatron.resolve()


def extract(path, names, ns):
    tree = ast.parse(path.read_text())
    tree.body = [
        n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ]
    exec(compile(tree, str(path), "exec"), ns)
    return ns


p = SOURCE / "pretrain_gpt.py"
ns = extract(
    p,
    {"loss_func"},
    dict(
        torch=torch,
        Optional=Optional,
        GPTModel=object,
        get_args=lambda: types.SimpleNamespace(
            check_for_nan_in_loss_and_grad=False, check_for_spiky_loss=False
        ),
        has_nvidia_modelopt=False,
        get_rerun_state_machine=lambda: None,
    ),
)
# Native losses with deliberately unequal1/3 supervised-token counts.
losses = [torch.tensor([1.0, 9.0, 9.0]), torch.tensor([3.0, 3.0, 3.0])]
masks = [torch.tensor([1.0, 0.0, 0.0]), torch.tensor([1.0, 1.0, 1.0])]
raw = [ns["loss_func"](m, x) for m, x in zip(masks, losses)]
mean_of_means = sum(v[0] / v[1] for v in raw) / 2
global_mean = sum(v[0] for v in raw) / sum(v[1] for v in raw)
assert mean_of_means == 2 and global_mean == 2.5
p = SOURCE / "megatron/core/tensor_parallel/cross_entropy.py"
C = extract(p, {"VocabParallelCrossEntropy"}, dict(torch=torch, Tuple=Tuple))[
    "VocabParallelCrossEntropy"
]


def native_ce(logits):
    x, mx = C.calculate_logits_max(logits.clone())
    _, _, prediction, sum_exp, exp = C.calculate_predicted_logits(
        x, torch.tensor([0]), mx, 0, logits.shape[-1]
    )
    return C.calculate_cross_entropy_loss(exp, prediction, sum_exp)[1]


base = torch.tensor([[2.0, 1.0, 0.0]])
padded = torch.tensor([[2.0, 1.0, 0.0, 0.0]])
base_loss = native_ce(base)
pad_loss = native_ce(padded)
assert torch.allclose(base_loss, fixed_cross_entropy(base, torch.tensor([0])))
assert pad_loss > base_loss
result = {
    "scope": "actual native loss_func and CE helpers CPU execution with import/global dependencies isolated; source-reviewed schedule/global reduction, no distributed forward/backward",
    "uneven_token_counts": {
        "microbatch_loss_sums": [float(v[0]) for v in raw],
        "microbatch_supervised_tokens": [int(v[1]) for v in raw],
        "default_mean_of_means": float(mean_of_means),
        "global_supervised_token_mean": float(global_mean),
    },
    "padded_vocab": {
        "original_logits": base.tolist(),
        "extra_zero_logit": padded.tolist(),
        "original_ce": float(base_loss),
        "padded_ce": float(pad_loss),
        "native_matches_transformers_original_ce": True,
        "added_zero_row_changes_denominator": True,
    },
    "source_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            SOURCE / "pretrain_gpt.py",
            SOURCE / "megatron/core/tensor_parallel/cross_entropy.py",
            Path(__file__),
        ]
    },
}
args.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
