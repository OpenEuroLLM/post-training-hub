"""Reuse stable file digests only within one synchronous service operation.

The cache is a context-local optimization, never retained evidence. Readers still
open every path safely and check its current stat identity before reusing a hash.
Nested validators share the operation; the outermost exit discards every entry,
including on failure. Unscoped readers always hash bytes normally.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import os
from threading import Thread, current_thread


@dataclass
class _Verification:
    process: int
    thread: Thread
    files: dict = field(default_factory=dict)
    active: bool = True


_files: ContextVar[_Verification | None] = ContextVar("verified_files", default=None)


def verified_files() -> dict | None:
    current = _files.get()
    # A copied context must not outlive its operation or cross a thread/fork.
    return (current.files if current is not None and current.active
            and current.process == os.getpid() and current.thread is current_thread() else None)


@contextmanager
def verification_scope():
    if verified_files() is not None:
        yield
        return
    current = _Verification(os.getpid(), current_thread())
    token = _files.set(current)
    try:
        yield
    finally:
        current.active = False
        current.files.clear()
        _files.reset(token)


def verification_operation(function):
    @wraps(function)
    def scoped(*args, **kwargs):
        with verification_scope():
            return function(*args, **kwargs)
    return scoped
