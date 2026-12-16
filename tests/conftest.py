"""The default suite must not use external services or require credentials."""

import socket

import pytest


@pytest.fixture(autouse=True)
def offline_tests(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Default tests are offline; use an explicit opt-in qualification command.")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
