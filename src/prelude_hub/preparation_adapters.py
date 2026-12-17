"""Explicit CPU preparation adapters, independent of model training and sites."""
from copy import deepcopy
from pathlib import Path

from .consumer import prepare_prelude
from .errors import HubError
from .pinned_files import verify_files
from .identity import bytes_digest, digest
from .preparation import CHAT_TEMPLATE, build_tokenizer, prepare


PRELUDE_POLICY = "one-assistant-prefix@1"


def _template_bytes(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise HubError("PREPARATION_TEMPLATE", "Retain the template as a regular local file.", str(path))
    try:
        raw = path.read_bytes()
        raw.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise HubError("PREPARATION_TEMPLATE", "The retained template must be readable UTF-8.", str(path)) from exc
    return raw


class PreludePreparer:
    """Use the independently qualified Prelude consumer and pinned local files.

    Prefix expansion, reasoning preservation and rejection of truncation belong
    to this consumer's fixed policy. A different policy needs a different adapter.
    """
    def __init__(self, tokenizer: Path, files: dict, template: Path, max_tokens: int = 8192):
        if type(max_tokens) is not int or max_tokens <= 0:
            raise HubError("PREPARATION_POLICY", "max_tokens must be a positive integer.", "max_tokens")
        self.tokenizer, self.template = Path(tokenizer), Path(template)
        self.files, self.max_tokens = deepcopy(files), max_tokens
        verify_files(self.tokenizer, self.files)
        self.template_sha256 = bytes_digest(_template_bytes(self.template))

    def _verify(self) -> str:
        verify_files(self.tokenizer, self.files)
        raw = _template_bytes(self.template)
        if bytes_digest(raw) != self.template_sha256:
            raise HubError("PREPARATION_TEMPLATE", "Template bytes changed after the preparation adapter was bound.", str(self.template),
                           "Restore the retained template or create a new adapter and freeze a new experiment.")
        return raw.decode("utf-8")

    def descriptor(self) -> dict:
        self._verify()
        return {"contract": "prelude.preparation@1", "implementation": "prelude-consumer-preparation@1",
            "simulation": False, "configuration": {"tokenizer_files": deepcopy(self.files),
                "upstream_template_sha256": self.template_sha256, "policy": PRELUDE_POLICY,
                "max_tokens": self.max_tokens}}

    def prepare(self, records: list[dict], policy=None) -> dict:
        if policy is not None and policy != PRELUDE_POLICY:
            raise HubError("PREPARATION_POLICY", "Prelude preparation supports only its fixed one-assistant-prefix@1 policy.",
                           "policy", "Omit the recipe policy; configure max_tokens on the preparation adapter.")
        upstream_template = self._verify()
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(self.tokenizer), local_files_only=True, trust_remote_code=False)
        except Exception as exc:
            raise HubError("TOKENIZER_RUNTIME", f"The current tokenizer environment cannot load the pinned files ({type(exc).__name__}).", str(self.tokenizer),
                           "Use the locked qualification/gpu environment: uv run --project qualification/gpu --locked python. Preserve tokenizer metadata unchanged.") from exc
        bundle = prepare_prelude(records, tokenizer, upstream_template, max_tokens=self.max_tokens)
        for example in bundle["examples"]:
            example["input_tokens"] = len(example["input_ids"])
            example["supervised_tokens"] = sum(label != -100 for label in example["labels"])
        bundle["receipt"]["examples_digest"] = digest(bundle["examples"])
        return bundle


class ReferenceGpuPreparer:
    """Preserve reference preparation while exposing its real tokenizer identities.

    The byte tokenizer remains a synthetic reference tokenizer; using it with
    real GPU compute does not qualify the Prelude model's tokenizer or quality.
    """
    def descriptor(self) -> dict:
        tokenizer = build_tokenizer()
        return {"contract": "prelude.preparation@1", "implementation": "reference-gpu-preparation@1",
            "simulation": False, "configuration": {"tokenizer_kind": "reference-byte-bpe@1",
                "tokenizer_digest": digest(tokenizer.backend_tokenizer.to_str()), "template_digest": digest(CHAT_TEMPLATE)}}

    def prepare(self, records: list[dict], policy=None) -> dict:
        if policy is not None and not isinstance(policy, dict):
            raise HubError("PREPARATION_POLICY", "Reference preparation uses the existing dictionary policy.", "policy")
        bundle = prepare(records, policy)
        bundle["receipt"].update(tokenizer=bundle["receipt"]["tokenizer_digest"], template=bundle["receipt"]["template_digest"])
        return bundle
