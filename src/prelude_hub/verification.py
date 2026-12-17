"""Reuse stable file digests only within one synchronous service operation.

The cache is a context-local optimization, never retained evidence. Readers still
open every path safely and check its current stat identity before reusing a hash.
Nested validators share the operation; the outermost exit discards every entry,
including on failure. Unscoped readers always hash bytes normally.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import get_ident


_files: ContextVar[tuple[int, dict] | None] = ContextVar("verified_files", default=None)


def verified_files() -> dict | None:
    current = _files.get()
    # Explicitly copied contexts must not share verification with another thread.
    return current[1] if current is not None and current[0] == get_ident() else None


@contextmanager
def verification_scope():
    if verified_files() is not None:
        yield
        return
    token = _files.set((get_ident(), {}))
    try:
        yield
    finally:
        _files.reset(token)


def verification_operation(function):
    @wraps(function)
    def scoped(*args, **kwargs):
        with verification_scope():
            return function(*args, **kwargs)
    return scoped
