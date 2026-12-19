"""Unified ZeroMQ PUB bridge for sending real-time BCI commands to Unity VR."""

from __future__ import annotations

import threading
from time import sleep

import zmq

from config import UNITY_ZMQ_PORT


class UnitySender:
    """Thread-safe ZeroMQ PUB server compatible with Unity SubscriberSocket scripts.

    Supports both direct command publishing and an optional periodic ``CONNECTED``
    heartbeat to mitigate ZeroMQ's slow-joiner behavior when Unity starts after Python.
    """

    def __init__(self, port: int = UNITY_ZMQ_PORT, heartbeat: bool = False):
        self.port = port
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 100)
        self.conectado = False
        self._running = False
        self._lock = threading.Lock()
        self._hb_thread = None

        try:
            self.socket.bind(f"tcp://*:{self.port}")
            self.conectado = True
        except zmq.ZMQError:
            try:
                self.socket.connect(f"tcp://127.0.0.1:{self.port}")
                self.conectado = True
            except Exception as exc:
                print(f"[UNITY ZMQ] Failed to bind/connect on port {self.port}: {exc}")
                self.conectado = False

        if self.conectado:
            sleep(0.15)
            self.send("CONNECTED")
            if heartbeat:
                self._running = True
                self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
                self._hb_thread.start()

    def _heartbeat_loop(self) -> None:
        while self._running:
            self.send("CONNECTED")
            sleep(1.0)

    def send(self, cmd: str) -> None:
        """Publish an uppercase string command without blocking the caller."""
        if not self.conectado:
            return
        msg = str(cmd).strip().upper()
        with self._lock:
            try:
                self.socket.send_string(msg, flags=zmq.NOBLOCK)
            except Exception as exc:
                print(f"[UNITY ZMQ] Failed to send '{msg}': {exc}")

    def close(self) -> None:
        """Stop heartbeat and release ZeroMQ resources cleanly."""
        self._running = False
        self.conectado = False
        with self._lock:
            try:
                self.socket.close(linger=0)
            except Exception:
                pass
            try:
                self.context.term()
            except Exception:
                pass

    stop = close


# Alias preserved for backwards compatibility with earlier GUI versions
UnitySenderSeguro = UnitySender
