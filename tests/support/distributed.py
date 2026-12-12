"""Helpers for tests that spawn a real `torch.distributed` process group."""

import socket


def free_port() -> int:
    """A TCP port nothing on this host is listening on, so parallel runs cannot collide."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
