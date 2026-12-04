"""Frame sources: USB, video file, frame directory, Bambu RTSPS, Bambu JPEG (P1/A1)."""
from __future__ import annotations

import abc
import asyncio
import socket
import ssl
import struct
import time
from pathlib import Path
from typing import AsyncIterator, Optional

import cv2

from .domain import Frame
from .sessions.store import Session


class FrameSource(abc.ABC):
    source_id = "source"

    @abc.abstractmethod
    def frames(self) -> AsyncIterator[Frame]: ...

    def close(self) -> None:  # pragma: no cover
        pass


class UsbSource(FrameSource):
    """USB webcam sampled to `fps`."""

    def __init__(self, index: int = 0, fps: float = 2.0):
        self.index, self.fps = index, fps
        self.source_id = f"usb:{index}"
        self._stop = False

    async def frames(self):
        cap = cv2.VideoCapture(self.index)
        t0 = time.time()
        try:
            while not self._stop:
                ok, img = await asyncio.to_thread(cap.read)
                if ok:
                    yield Frame(time.time() - t0, img, self.source_id)
                await asyncio.sleep(1.0 / self.fps)
        finally:
            cap.release()

    def close(self):
        self._stop = True


class VideoFileSource(FrameSource):
    """Replay a video file at `fps`; `speed=None` means as fast as possible."""

    def __init__(self, path: str, fps: float = 2.0, speed: Optional[float] = 1.0):
        self.path, self.fps, self.speed = path, fps, speed
        self.source_id = f"file:{Path(path).name}"

    async def frames(self):
        cap = cv2.VideoCapture(self.path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / self.fps)))
        i = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    yield Frame(i / src_fps, img, self.source_id)
                    await asyncio.sleep(0 if not self.speed else 1.0 / (self.fps * self.speed))
                i += 1
        finally:
            cap.release()


class FrameDirSource(FrameSource):
    """Replay a recorded session's frames/ directory."""

    def __init__(self, session_dir: str, speed: Optional[float] = 1.0, fps: float = 2.0):
        self.session = Session(Path(session_dir))
        self.speed, self.fps = speed, fps
        self.source_id = f"session:{self.session.id}"

    async def frames(self):
        for ts, img in self.session.iter_frames():
            yield Frame(ts, img, self.source_id)
            await asyncio.sleep(0 if not self.speed else 1.0 / (self.fps * self.speed))


class BambuRtspsSource(FrameSource):
    """EXPERIMENTAL (X1 series): rtsps://bblp:<code>@<ip>:322/streaming/live/1. Not verified on hardware."""

    def __init__(self, host: str, access_code: str, fps: float = 2.0):
        self.url = f"rtsps://bblp:{access_code}@{host}:322/streaming/live/1"
        self.fps = fps
        self.source_id = f"bambu_rtsps:{host}"
        self._stop = False

    async def frames(self):
        cap = cv2.VideoCapture(self.url)
        t0 = time.time()
        last = 0.0
        try:
            while not self._stop:
                ok, img = await asyncio.to_thread(cap.read)
                if not ok:
                    await asyncio.sleep(1)
                    continue
                now = time.time() - t0
                if now - last >= 1.0 / self.fps:
                    last = now
                    yield Frame(now, img, self.source_id)
        finally:
            cap.release()

    def close(self):
        self._stop = True


def build_p1_auth_packet(access_code: str) -> bytes:
    """80-byte login packet for the P1/A1 port-6000 camera protocol (community-documented)."""
    user = b"bblp".ljust(32, b"\x00")
    pwd = access_code.encode("ascii").ljust(32, b"\x00")
    return struct.pack("<IIII", 0x40, 0x3000, 0, 0) + user + pwd


class BambuJpegSource(FrameSource):
    """EXPERIMENTAL (P1/A1): TLS socket on port 6000 yielding JPEG frames. Not verified on hardware."""

    def __init__(self, host: str, access_code: str, fps: float = 2.0):
        self.host, self.access_code, self.fps = host, access_code, fps
        self.source_id = f"bambu_jpeg:{host}"
        self._stop = False

    def _recv(self, sock, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("camera socket closed")
            buf += chunk
        return buf

    def _read_jpeg(self, sock) -> bytes:
        header = self._recv(sock, 16)
        size = struct.unpack("<I", header[:4])[0]
        data = self._recv(sock, size)
        if not (data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"):
            raise ValueError("invalid JPEG frame")
        return data

    async def frames(self):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        t0 = time.time()
        last = 0.0
        raw = socket.create_connection((self.host, 6000), timeout=10)
        sock = ctx.wrap_socket(raw, server_hostname=self.host)
        try:
            sock.sendall(build_p1_auth_packet(self.access_code))
            import numpy as np
            while not self._stop:
                data = await asyncio.to_thread(self._read_jpeg, sock)
                now = time.time() - t0
                if now - last >= 1.0 / self.fps:
                    last = now
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        yield Frame(now, img, self.source_id)
        finally:
            sock.close()

    def close(self):
        self._stop = True


def build_source(cfg: dict, fps: float = 2.0) -> FrameSource:
    t = cfg.get("type")
    if t == "usb":
        return UsbSource(int(cfg.get("index", 0)), fps)
    if t == "video":
        return VideoFileSource(cfg["path"], fps, cfg.get("speed", 1.0))
    if t == "session":
        return FrameDirSource(cfg["path"], cfg.get("speed", 1.0), fps)
    if t == "bambu_rtsps":
        return BambuRtspsSource(cfg["host"], cfg["access_code"], fps)
    if t == "bambu_jpeg":
        return BambuJpegSource(cfg["host"], cfg["access_code"], fps)
    raise ValueError(f"unknown source type {t!r}")
