"""Explicit SFT adapter selection; native repositories still own training science."""

from copy import deepcopy

from .config import fields
from .errors import HubError

MEGATRON_OWNER = {"repository": "LumiOpen/model-factory-projects",
                  "revision": "74d1dcff4bd53ba33b0f2747f9c12c0e809eaf60"}
MEGATRON_SOURCE = {
    "fork": {"repository": "luomajouni/NVIDIA-Megatron-LM",
             "revision": "8d68724001ab4bf1cf000248dd8fe277ac3c4991",
             "additional_uncommitted_changes": True},
    "base": {"repository": "NVIDIA/Megatron-LM",
             "revision": "6c910959b27df154d7adbba80f041bd73ed24260"},
    "vendor_patch": {"path": "workflows/third_party/sft-megatron/fork.patch",
                     "sha256": "93979f1426ebf85e8183de2474a28e207fd72f87fc27849c08a9984c93d03c02"},
    "packer": {"path": "workflows/third_party/sft-megatron/pack_sft_data.py",
               "sha256": "fe5bb60426fbb1bd6a88f654a146e0ea41825b4a3fae52531da0e3d8f5c2bf47"},
    "converter": {"repository": "jmokoistinen/Megatron-Bridge",
                  "revision": "f6c7a064ce97964c8874fdf646b83ca5d4823b62",
                  "optional_modelopt_patch_sha256": "2b7256c102f88f5e628df10e91765e84714c5e176097b5758c8a29866ce290f5"},
}


def _need(condition, message):
    if not condition:
        raise HubError("SFT_IMPLEMENTATION", message, "implementation")


def resolve_implementation(authored):
    """A family name never aliases a different model fork or repository revision."""
    from .campaign import REVISION, UPSTREAM

    name = authored.get("implementation", "post-training-trl")
    _need(isinstance(name, str) and name in {"post-training-trl", "megatron-prelude"},
          "Choose post-training-trl (the default) or megatron-prelude; other forks need their own adapter.")
    megatron = name == "megatron-prelude"
    owner = MEGATRON_OWNER if megatron else {"repository": UPSTREAM, "revision": REVISION}
    _need(authored["owner"] == owner, "The selected implementation requires its exact native owner revision.")
    result = {"name": name, "framework": "megatron" if megatron else "trl",
              "owner": deepcopy(owner), "preparation_supported": True,
              "runtime_qualified": False, "release_eligible": False}
    if megatron:
        result["source"] = deepcopy(MEGATRON_SOURCE)
        result["limitation"] = "Native Megatron preparation and execution are available for explicit exploration; actual adapter runtime and release qualification remain open. Native resume is unsupported."
    return result


def validate_megatron_recipe(config):
    """Reject known unsupported contracts without translating native arguments."""
    fields(config, {"megatron_args"}, {"megatron_args"}, "native_config")
    args = config["megatron_args"]
    _need(isinstance(args, list) and bool(args) and all(isinstance(arg, str) and arg for arg in args),
          "Supply native megatron_args as a nonempty list of strings.")
    flags = [arg for arg in args if arg.startswith("--")]
    _need(len(flags) == len(set(flags)) and all("=" not in flag for flag in flags),
          "Use separate native option/value entries and no repeated options.")
    required = {"--vocab-size": "262145",
                "--make-vocab-size-divisible-by": "1"}
    for flag, value in required.items():
        _need(flag in args and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1] == value,
              "The current megatron-prelude boundary requires " + flag + " " + value + "; vocabulary padding changes are unsupported.")
    for flag in ("--tensor-model-parallel-size", "--pipeline-model-parallel-size", "--context-parallel-size"):
        _need(flag in args and args.index(flag) + 1 < len(args), "Set an explicit positive native " + flag + ".")
        value = args[args.index(flag) + 1]
        _need(value.isascii() and value.isdecimal() and bool(value.lstrip("0")), "Set an explicit positive native " + flag + ".")
    for flag in ("--packed-sft", "--calculate-per-token-loss", "--reset-position-ids", "--reset-attention-mask"):
        _need(flag in flags, "Preserve explicit packed-row boundaries and global supervised-token loss: require " + flag + ".")
    for flag, placeholder in {"--tokenizer-model": "TOKENIZER_DIRECTORY",
                              "--data-path": "FROZEN_COMMON_ROWS_JSONL",
                              "--load": "IDENTIFIED_CONVERTED_CHECKPOINT"}.items():
        _need(flag in args and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1] == placeholder,
              "Keep site paths out of native science: bind " + flag + " through " + placeholder + ".")
    _need(not ({"--save", "--data-cache-path", "--tensorboard-dir", "--log-dir"} & set(flags)),
          "Output/cache/log paths belong to site bindings.")
    _need("--seq-length" in flags and args.index("--seq-length") + 1 < len(args),
          "Set an explicit positive native --seq-length.")
    value = args[args.index("--seq-length") + 1]
    _need(value.isascii() and value.isdecimal(), "Set an explicit positive native --seq-length.")
    try:
        sequence_length = int(value)
    except ValueError as exc:
        raise HubError("SFT_IMPLEMENTATION", "Native --seq-length is not a supported integer.", "native_config") from exc
    _need(sequence_length > 0, "Set an explicit positive native --seq-length.")
    return sequence_length


def require_preparation(implementation):
    _need(implementation["preparation_supported"],
          implementation.get("limitation", "Native preparation is unavailable."))
