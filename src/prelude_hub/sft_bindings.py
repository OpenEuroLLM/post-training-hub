"""Dependency-free path contracts for provisional native SFT routing."""

from .errors import HubError

TRL_PATHS = {"post_training_checkout", "model_path", "tokenizer_path", "train_data",
             "chat_template", "output_root", "site_config"}
MEGATRON_PATHS = {"megatron_checkout", "megatron_source_archive", "megatron_checkpoint",
                  "megatron_checkpoint_receipt", "bridge_checkout", "model_path", "tokenizer_path",
                  "train_data", "chat_template", "output_root", "site_config"}


def binding_implementation(value):
    """Route the worker from bindings; it must confirm authored identity before preparing."""
    owners = {"post_training_checkout", "megatron_checkout"} & value.keys()
    if len(owners) != 1:
        raise HubError("SFT_EXECUTION", "Bindings require exactly one native owner path: post_training_checkout or megatron_checkout.", "bindings")
    return "megatron-prelude" if "megatron_checkout" in owners else "post-training-trl"


def needs_source_materialization(path):
    return path.suffix.lower() == ".parquet" or path.name.endswith(".sources.json")
