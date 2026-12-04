"""XSR-StreamSync: Overlapped 4-Fragment Streaming DiLoCo + Error-Feedback INT8 over Raw TCP.

Protocol (24-byte fixed binary header, network byte order `!4sBBHIIII`):
  - magic       : 4s   = b"XSRS"
  - op          : u8   = OP_* constant
  - frag_id     : u8   = 0..P-1 (or 255 for full model / control)
  - flags       : u16  = PAYLOAD_NONE(0) | PAYLOAD_FP32(1) | PAYLOAD_EF_INT8(2) | PAYLOAD_JSON(3)
  - round_id    : u32  = fragment version (or worker's anchor version on SYNC_FRAG)
  - n_frames    : u32  = audio frames / steps contributed since last sync
  - payload_len : u32  = byte length of following payload
  - crc32       : u32  = zlib.crc32(payload) & 0xFFFFFFFF

Math (zero double-counting, zero dropped in-flight steps):
  1. At snapshot time t_0, worker snapshots local fragment `snap = local` and computes
     pseudo-gradient `delta = anchor - snap`.
  2. Worker compresses `delta` with per-tensor `EFInt8Compressor` (exact FP32 residual kept
     locally so sum(dequant_t) + residual == sum(delta_t) to <1e-5) and queues it to the
     background TCP thread (non-blocking; GPU keeps computing steps t_0+1 .. t_0+s).
  3. Hub receives `q_in`, updates FP32 master with staleness-dampened Outer Nesterov, computes
     `diff_out = master_new - hub_shadow[worker][frag]`, compresses `diff_out` with its own
     per-worker `EFInt8Compressor`, updates `hub_shadow[worker][frag] += dequant(q_out)`, and
     returns `q_out` (~10 MB on 40.5M XSR_S_MR -> ~90 ms on 1 GbE).
  4. At the next step boundary (t_0 + s), worker reconstructs `anchor_new = anchor + dequant(q_out)`
     and applies the zero-shock merge:
         local <- local + (anchor_new - snap)   [= anchor_new - delta_inflight]
         anchor <- anchor_new
     Every local gradient step is counted EXACTLY once, with zero rollback and ~0% GPU stall.
"""
from __future__ import annotations

import json
import queue
import socket
import struct
import threading
import time
import zlib
from collections.abc import Iterable

import numpy as np
import torch

MAGIC = b"XSRS"
HEADER_FMT = "!4sBBHIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 24

OP_HELLO_INIT = 1
OP_SYNC_FRAG = 2
OP_BENCH_ECHO = 3
OP_OK_RESP = 10
OP_FULL_RESET_RESP = 11
OP_ERR_RESP = 12

PAYLOAD_NONE = 0
PAYLOAD_FP32 = 1
PAYLOAD_EF_INT8 = 2
PAYLOAD_JSON = 3


def tune_socket(sock: socket.socket) -> None:
    """Configure low-latency TCP socket with keepalives while preserving kernel window autotuning."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if hasattr(socket, "TCP_KEEPIDLE"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
        if hasattr(socket, "TCP_KEEPINTVL"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
        if hasattr(socket, "TCP_KEEPCNT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
    except OSError:
        pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise ConnectionError(f"peer closed connection after {got}/{n} bytes")
        got += r
    return bytes(buf)


def send_frame(
    sock: socket.socket,
    op: int,
    frag_id: int,
    flags: int,
    round_id: int,
    n_frames: int,
    payload: bytes | memoryview = b"",
) -> None:
    crc = zlib.crc32(payload) & 0xFFFFFFFF if payload else 0
    hdr = struct.pack(
        HEADER_FMT,
        MAGIC,
        op & 0xFF,
        frag_id & 0xFF,
        flags & 0xFFFF,
        round_id & 0xFFFFFFFF,
        n_frames & 0xFFFFFFFF,
        len(payload),
        crc,
    )
    sock.sendall(hdr)
    if payload:
        sock.sendall(payload)


def recv_frame(sock: socket.socket) -> tuple[int, int, int, int, int, bytes]:
    hdr = _recv_exact(sock, HEADER_SIZE)
    magic, op, frag_id, flags, round_id, n_frames, plen, crc = struct.unpack(HEADER_FMT, hdr)
    if magic != MAGIC:
        raise ValueError(f"invalid XSRS magic: {magic!r}")
    payload = _recv_exact(sock, plen)
    if plen:
        got_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if got_crc != crc:
            raise ValueError(f"CRC32 mismatch on frag={frag_id}: got {got_crc:#x} != {crc:#x}")
    return op, frag_id, flags, round_id, n_frames, payload


def partition_named_tensors(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    n_frags: int = 4,
) -> list[list[str]]:
    """Deterministic greedy size-balanced partition of trainable parameter names into P fragments."""
    items = [(name, int(t.numel())) for name, t in named_tensors]
    if not items:
        return [[] for _ in range(max(1, n_frags))]
    n_frags = max(1, min(n_frags, len(items)))
    # Largest-first greedy bin-packing, deterministic tie-break on name.
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    buckets: list[list[str]] = [[] for _ in range(n_frags)]
    sizes = [0] * n_frags
    for name, numel in items:
        idx = min(range(n_frags), key=lambda i: (sizes[i], i))
        buckets[idx].append(name)
        sizes[idx] += numel
    for b in buckets:
        b.sort()
    return buckets


class EFInt8Compressor:
    """Per-tensor symmetric INT8 compressor with exact FP32 error-feedback residual accumulation.

    Guarantee: for any sequence of FP32 deltas d_1..d_N,
        sum(dequant(q_t)) + residual_N == sum(d_t)  (up to FP32 machine precision).
    """

    def __init__(self) -> None:
        self.residuals: dict[str, np.ndarray] = {}

    def reset(self, names: Iterable[str] | None = None) -> None:
        if names is None:
            self.residuals.clear()
        else:
            for k in names:
                self.residuals.pop(k, None)

    def compress_fragment(
        self,
        names: list[str],
        deltas: dict[str, np.ndarray],
        commit: bool = True,
    ) -> tuple[bytes, dict[str, np.ndarray]]:
        """Compress a fragment of FP32 numpy arrays -> (wire_bytes, dequantized_dict)."""
        wire, deq, next_res = self.compress_fragment_staged(names, deltas)
        if commit:
            self.residuals.update(next_res)
        return wire, deq

    def compress_fragment_staged(
        self,
        names: list[str],
        deltas: dict[str, np.ndarray],
    ) -> tuple[bytes, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Stage EF-INT8 compression without mutating residuals until ACK."""
        parts: list[bytes] = [struct.pack("<I", len(names))]
        deq: dict[str, np.ndarray] = {}
        next_res: dict[str, np.ndarray] = {}
        for name in names:
            arr = np.asarray(deltas[name], dtype=np.float32)
            res = self.residuals.get(name)
            if res is None or res.shape != arr.shape:
                eff = arr.copy()
            else:
                eff = res + arr
            amax = float(np.max(np.abs(eff))) if eff.size else 0.0
            if amax < 1e-12:
                scale = 0.0
                q = np.zeros(eff.shape, dtype=np.int8)
                dq = np.zeros(eff.shape, dtype=np.float32)
                next_res[name] = eff
            else:
                scale = amax / 127.0
                q = np.clip(np.rint(eff / scale), -127, 127).astype(np.int8)
                dq = q.astype(np.float32) * np.float32(scale)
                next_res[name] = eff - dq
            parts.append(struct.pack("<fI", scale, q.size))
            parts.append(q.tobytes())
            deq[name] = dq
        return b"".join(parts), deq, next_res


def decompress_ef_int8(
    payload: bytes,
    names: list[str],
    shapes: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    """Decode EF-INT8 fragment payload back into FP32 numpy arrays."""
    mv = memoryview(payload)
    (count,) = struct.unpack_from("<I", mv, 0)
    if count != len(names):
        raise ValueError(f"EF-INT8 tensor count mismatch: got {count} != {len(names)}")
    off = 4
    out: dict[str, np.ndarray] = {}
    for name in names:
        scale, numel = struct.unpack_from("<fI", mv, off)
        off += 8
        q = np.frombuffer(mv[off : off + numel], dtype=np.int8)
        off += numel
        shape = shapes[name]
        if scale == 0.0:
            out[name] = np.zeros(shape, dtype=np.float32)
        else:
            out[name] = (q.astype(np.float32) * np.float32(scale)).reshape(shape)
    return out


def pack_fp32_fragment(names: list[str], arrays: dict[str, np.ndarray]) -> bytes:
    parts: list[bytes] = [struct.pack("<I", len(names))]
    for name in names:
        a = np.ascontiguousarray(arrays[name], dtype=np.float32)
        parts.append(struct.pack("<I", a.size))
        parts.append(a.tobytes())
    return b"".join(parts)


def unpack_fp32_fragment(
    payload: bytes,
    names: list[str],
    shapes: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    mv = memoryview(payload)
    (count,) = struct.unpack_from("<I", mv, 0)
    if count != len(names):
        raise ValueError(f"FP32 tensor count mismatch: got {count} != {len(names)}")
    off = 4
    out: dict[str, np.ndarray] = {}
    for name in names:
        (numel,) = struct.unpack_from("<I", mv, off)
        off += 4
        nbytes = numel * 4
        arr = np.frombuffer(mv[off : off + nbytes], dtype=np.float32).reshape(shapes[name]).copy()
        off += nbytes
        out[name] = arr
    return out


class StreamSyncClient:
    """Overlapped background Streaming DiLoCo + EF-INT8 client for a PyTorch model.

    Works identically on CUDA (RTX 3090/4090), Apple Silicon MPS (M3 Ultra), and CPU.
    """

    def __init__(
        self,
        hub_addr: str,
        model: torch.nn.Module,
        worker_id: str,
        n_frags: int = 4,
        h_frag: int = 8,
        timeout_s: float = 60.0,
    ) -> None:
        host, port_s = hub_addr.rsplit(":", 1)
        self.host = host
        self.port = int(port_s)
        self.worker_id = worker_id
        self.model = model
        self.h_frag = max(1, int(h_frag))
        self.timeout_s = float(timeout_s)

        self.params: dict[str, torch.nn.Parameter] = {
            n: p for n, p in model.named_parameters() if p.requires_grad
        }
        self.shapes: dict[str, tuple[int, ...]] = {
            n: tuple(p.shape) for n, p in self.params.items()
        }
        self.frags: list[list[str]] = partition_named_tensors(self.params.items(), n_frags=n_frags)
        self.n_frags = len(self.frags)
        self.all_names: list[str] = [n for f in self.frags for n in f]

        # Exact FP32 anchor matching the hub's per-worker shadow.
        self.anchor: dict[str, np.ndarray] = {}
        self.frag_ver: list[int] = [0] * self.n_frags
        self.compressor = EFInt8Compressor()

        # Background I/O queues (at most 1 in-flight sync at a time so socket stays pipelined cleanly).
        self._tx_q: queue.Queue = queue.Queue(maxsize=2)
        self._rx_q: queue.Queue = queue.Queue()
        self._stop_ev = threading.Event()
        self._sock: socket.socket | None = None
        self._in_flight: int | None = None
        self._in_flight_snap: dict[str, np.ndarray] | None = None
        self._in_flight_next_res: dict[str, np.ndarray] | None = None
        self._next_frag = 0
        self._frames_per_frag = [0] * self.n_frags

        # Telemetry
        self.syncs_completed = 0
        self.resets_received = 0
        self.reconnects = 0
        self.connected = True
        self.hub_total_syncs = 0
        self.total_tx_bytes = 0
        self.total_rx_bytes = 0
        self.last_rtt_ms = 0.0
        self.last_error: str | None = None

        self._hello_meta = {
            "worker_id": self.worker_id,
            "n_frags": self.n_frags,
            "frags": self.frags,
            "shapes": {k: list(v) for k, v in self.shapes.items()},
            "cfg": self.model.cfg.to_dict() if hasattr(self.model, "cfg") and hasattr(self.model.cfg, "to_dict") else None,
            "buffers": {
                k: v.detach().float().cpu().tolist()
                for k, v in self.model.named_buffers()
                if v.numel() <= 256
            },
        }
        self._connect_and_hello()
        self._io_thread = threading.Thread(
            target=self._io_loop, name=f"streamsync-{worker_id}", daemon=True
        )
        self._io_thread.start()

    def _open_socket(self) -> socket.socket:
        s = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        tune_socket(s)
        s.settimeout(self.timeout_s)
        return s

    def _close_sock(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _hello_handshake(self, sock: socket.socket) -> tuple[dict[str, np.ndarray] | None, list[int], int]:
        """Run OP_HELLO_INIT over `sock`; returns (master_arrs_or_None_if_need_seed, frag_ver, hub_syncs)."""
        send_frame(
            sock,
            OP_HELLO_INIT,
            255,
            PAYLOAD_JSON,
            0,
            0,
            json.dumps(self._hello_meta).encode("utf-8"),
        )
        op, _, flags, _, hub_syncs, payload = recv_frame(sock)
        if op == OP_ERR_RESP:
            raise RuntimeError(f"StreamSync hub rejected HELLO: {payload.decode('utf-8', 'replace')}")
        if flags == PAYLOAD_NONE:
            return None, [0] * self.n_frags, int(hub_syncs)
        if flags == PAYLOAD_FP32:
            master_arrs = unpack_fp32_fragment(payload, self.all_names, self.shapes)
            _, _, _, _, hub_syncs2, ver_payload = recv_frame(sock)
            vers = json.loads(ver_payload.decode("utf-8"))
            return master_arrs, [int(v) for v in vers["frag_ver"]], int(vers.get("total_syncs", hub_syncs2))
        raise RuntimeError(f"Unexpected HELLO reply flags={flags}")

    @torch.no_grad()
    def _connect_and_hello(self) -> None:
        self._close_sock()
        self._sock = self._open_socket()
        master_arrs, frag_ver, hub_syncs = self._hello_handshake(self._sock)
        if master_arrs is None:
            # Hub is uninitialized and asks us (first worker) to seed master weights!
            init_arrs = {
                n: self.params[n].detach().float().cpu().numpy().copy() for n in self.all_names
            }
            wire = pack_fp32_fragment(self.all_names, init_arrs)
            send_frame(self._sock, OP_HELLO_INIT, 255, PAYLOAD_FP32, 0, 0, wire)
            op2, _, _, _, _, payload2 = recv_frame(self._sock)
            if op2 != OP_OK_RESP:
                raise RuntimeError(f"StreamSync seed failed: op={op2}")
            vers = json.loads(payload2.decode("utf-8"))
            self.frag_ver = [int(v) for v in vers["frag_ver"]]
            self.hub_total_syncs = int(vers.get("total_syncs", 0))
            self.anchor = init_arrs
        else:
            self.frag_ver = frag_ver
            self.hub_total_syncs = hub_syncs
            self.anchor = master_arrs
            for n, arr in master_arrs.items():
                p = self.params[n]
                p.copy_(torch.from_numpy(arr).to(device=p.device, dtype=p.dtype))
        self.compressor.reset()
        self.connected = True

    def _reconnect_in_io(self) -> tuple[dict[str, np.ndarray] | None, list[int], int] | None:
        """Exponential-backoff reconnect + re-HELLO inside `_io_loop`."""
        backoff = 1.0
        while not self._stop_ev.is_set():
            self._close_sock()
            try:
                sock = self._open_socket()
                master_arrs, frag_ver, hub_syncs = self._hello_handshake(sock)
                if master_arrs is None:
                    # Hub restarted blank: seed from our last anchor so training progress is preserved.
                    wire = pack_fp32_fragment(self.all_names, self.anchor)
                    send_frame(sock, OP_HELLO_INIT, 255, PAYLOAD_FP32, 0, 0, wire)
                    op2, _, _, _, _, payload2 = recv_frame(sock)
                    if op2 != OP_OK_RESP:
                        raise RuntimeError(f"StreamSync re-seed failed: op={op2}")
                    vers = json.loads(payload2.decode("utf-8"))
                    frag_ver = [int(v) for v in vers["frag_ver"]]
                    hub_syncs = int(vers.get("total_syncs", 0))
                    master_arrs = {n: self.anchor[n].copy() for n in self.all_names}
                self._sock = sock
                self.connected = True
                self.reconnects += 1
                print(
                    f"[StreamSync] RECONNECTED worker={self.worker_id} "
                    f"(reconnects={self.reconnects}, hub_syncs={hub_syncs})",
                    flush=True,
                )
                return master_arrs, frag_ver, hub_syncs
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
                print(
                    f"[StreamSync] WARN worker={self.worker_id} reconnect failed ({exc}); "
                    f"retrying in {backoff:.0f}s...",
                    flush=True,
                )
                self._stop_ev.wait(backoff)
                backoff = min(15.0, backoff * 2.0)
        return None

    def _io_loop(self) -> None:
        while not self._stop_ev.is_set():
            try:
                item = self._tx_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            frag_id, anchor_ver, n_frames, wire = item
            t0 = time.perf_counter()
            try:
                if self._sock is None:
                    raise ConnectionError("socket closed")
                send_frame(
                    self._sock,
                    OP_SYNC_FRAG,
                    frag_id,
                    PAYLOAD_EF_INT8,
                    anchor_ver,
                    n_frames,
                    wire,
                )
                self.total_tx_bytes += HEADER_SIZE + len(wire)
                op, r_frag, flags, new_ver, hub_syncs, resp = recv_frame(self._sock)
                self.total_rx_bytes += HEADER_SIZE + len(resp)
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                self._rx_q.put((op, r_frag, flags, new_ver, hub_syncs, resp, rtt_ms, None, None))
            except Exception as exc:  # noqa: BLE001
                self.connected = False
                self.last_error = str(exc)
                print(
                    f"[StreamSync] WARN worker={self.worker_id} socket lost ({exc}); reconnecting...",
                    flush=True,
                )
                resync = self._reconnect_in_io()
                self._rx_q.put((OP_ERR_RESP, frag_id, PAYLOAD_NONE, anchor_ver, 0, b"", 0.0, exc, resync))

    @torch.no_grad()
    def _apply_completed(self, block: bool = False) -> bool:
        if self._in_flight is None:
            return False
        try:
            op, r_frag, flags, new_ver, hub_syncs, resp, rtt_ms, exc, resync = (
                self._rx_q.get(timeout=self.timeout_s) if block else self._rx_q.get_nowait()
            )
        except queue.Empty:
            return False

        frag_id = self._in_flight
        snap = self._in_flight_snap
        next_res = self._in_flight_next_res
        self._in_flight = None
        self._in_flight_snap = None
        self._in_flight_next_res = None

        if exc is not None or op == OP_ERR_RESP:
            # Rollback uncommitted EF-INT8 residuals; if reconnect succeeded, resync full anchor!
            self.last_error = str(exc) if exc else resp.decode("utf-8", "replace")
            if resync is not None:
                master_arrs, frag_ver, h_syncs = resync
                if master_arrs is not None:
                    self.anchor = master_arrs
                    self.frag_ver = frag_ver
                    self.hub_total_syncs = h_syncs
                    self.compressor.reset()
                    for n, arr in master_arrs.items():
                        p = self.params[n]
                        p.copy_(torch.from_numpy(arr).to(device=p.device, dtype=p.dtype))
            return False

        assert r_frag == frag_id and snap is not None
        names = self.frags[frag_id]
        if op == OP_FULL_RESET_RESP and flags == PAYLOAD_FP32:
            # Lag exceeded hard guard -> hard reset fragment to fresh master + preserve in-flight delta.
            new_anchor = unpack_fp32_fragment(resp, names, self.shapes)
            self.compressor.reset(names)
            self.resets_received += 1
        elif op == OP_OK_RESP and flags == PAYLOAD_EF_INT8:
            # Hub ACKed our EF-INT8 uplink -> commit staged error-feedback residuals!
            if next_res is not None:
                self.compressor.residuals.update(next_res)
            diff_out = decompress_ef_int8(resp, names, self.shapes)
            new_anchor = {n: self.anchor[n] + diff_out[n] for n in names}
        else:
            raise RuntimeError(f"Unexpected SYNC_FRAG reply op={op} flags={flags}")

        # Zero-shock merge: local <- local + (new_anchor - snap)  [preserves in-flight steps!]
        for n in names:
            p = self.params[n]
            correction = new_anchor[n] - snap[n]
            p.add_(torch.from_numpy(correction).to(device=p.device, dtype=p.dtype))
            self.anchor[n] = new_anchor[n]

        self.frag_ver[frag_id] = int(new_ver)
        if hub_syncs > 0:
            self.hub_total_syncs = int(hub_syncs)
        self.syncs_completed += 1
        self.last_rtt_ms = rtt_ms
        return True

    @torch.no_grad()
    def step_end(self, step: int, n_frames: int) -> bool:
        """Call right after `opt.step()`. Overlaps fragment sync every `h_frag` steps.

        Returns True if a completed fragment was merged on this step.
        """
        for i in range(self.n_frags):
            self._frames_per_frag[i] += max(1, int(n_frames))

        merged = self._apply_completed(block=False)

        if (step + 1) % self.h_frag != 0:
            return merged

        # If previous fragment is still in flight (rare; only if network < compute), wait for it.
        if self._in_flight is not None:
            merged = self._apply_completed(block=True) or merged
            if self._in_flight is not None:
                # Reconnect still in progress; skip queueing duplicate sync until recovered.
                return merged

        frag_id = self._next_frag
        self._next_frag = (self._next_frag + 1) % self.n_frags
        names = self.frags[frag_id]

        # Fast snapshot into CPU FP32 + staged EF-INT8 compress (residuals committed only on ACK!).
        snap: dict[str, np.ndarray] = {}
        deltas: dict[str, np.ndarray] = {}
        for n in names:
            arr = self.params[n].detach().float().cpu().numpy().copy()
            snap[n] = arr
            deltas[n] = self.anchor[n] - arr
        wire, _, next_res = self.compressor.compress_fragment_staged(names, deltas)
        frames_contributed = self._frames_per_frag[frag_id]
        self._frames_per_frag[frag_id] = 0

        self._in_flight = frag_id
        self._in_flight_snap = snap
        self._in_flight_next_res = next_res
        self._tx_q.put((frag_id, self.frag_ver[frag_id], frames_contributed, wire))
        return merged

    def flush(self) -> None:
        """Wait for any in-flight fragment to complete and merge."""
        if self._in_flight is not None:
            self._apply_completed(block=True)

    def close(self) -> None:
        try:
            self.flush()
        except Exception:  # noqa: BLE001
            pass
        self._stop_ev.set()
        try:
            self._tx_q.put_nowait(None)
        except queue.Full:
            pass
        self._io_thread.join(timeout=2.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def bench_tcp_throughput(host: str, port: int, mb: int = 40, rounds: int = 5) -> float:
    """Measure raw binary TCP round-trip throughput (MB/s) against a running StreamSync hub."""
    payload = np.random.default_rng(0).integers(-127, 127, size=mb * 1024 * 1024, dtype=np.int8).tobytes()
    s = socket.create_connection((host, port), timeout=30.0)
    tune_socket(s)
    try:
        t0 = time.perf_counter()
        for r in range(rounds):
            send_frame(s, OP_BENCH_ECHO, 0, PAYLOAD_EF_INT8, r, 0, payload)
            op, _, _, _, _, resp = recv_frame(s)
            assert op == OP_OK_RESP and len(resp) == 0
        dt = time.perf_counter() - t0
        return (mb * rounds) / max(dt, 1e-9)
    finally:
        s.close()
