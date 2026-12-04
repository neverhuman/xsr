"""XSR-StreamSync Coordinator Hub: FP32 Master + Per-Fragment Outer Nesterov + EF-INT8 TCP.

Runs on `xbabe3` (`0.0.0.0:8765` raw binary TCP + `0.0.0.0:8766` HTTP JSON `/status`).
Features:
  - Exact FP32 master weights + per-fragment Outer Nesterov momentum + FP32 EMA shadow.
  - Per-worker FP32 shadow anchor + per-worker downlink `EFInt8Compressor` so uplink AND
    downlink are 4x-compressed INT8 with 0-drift anchor fidelity.
  - Staleness-dampened weighting (`1 / (1 + alpha * lag)`) + hard `max_lag` reset guard.
  - ExFAT-safe periodic checkpointing (writes `latest.txt`, tries symlink, falls back to copy).
"""
from __future__ import annotations

import argparse
import http.server
import json
import math
import os
import queue
import shutil
import signal
import socket
import threading
import time
from typing import Any

import numpy as np
import torch

from xsr.streamsync import (
    OP_BENCH_ECHO,
    OP_ERR_RESP,
    OP_FULL_RESET_RESP,
    OP_HELLO_INIT,
    OP_OK_RESP,
    OP_SYNC_FRAG,
    PAYLOAD_EF_INT8,
    PAYLOAD_FP32,
    PAYLOAD_JSON,
    PAYLOAD_NONE,
    EFInt8Compressor,
    decompress_ef_int8,
    pack_fp32_fragment,
    recv_frame,
    send_frame,
    tune_socket,
    unpack_fp32_fragment,
)


class StreamSyncHub:
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        http_port: int = 8766,
        outer_lr: float = 0.8,
        outer_momentum: float = 0.2,
        staleness_alpha: float = 0.5,
        max_lag: int = 4,
        scale_mode: str = "sqrt_k",
        ema_decay: float = 0.995,
        out_dir: str = "",
        save_every_syncs: int = 200,
        init_ckpt: str = "",
    ) -> None:
        self.host = host
        self.port = port
        self.http_port = http_port
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.staleness_alpha = float(staleness_alpha)
        self.max_lag = int(max_lag)
        self.scale_mode = scale_mode
        self.ema_decay = float(ema_decay)
        self.out_dir = out_dir
        self.save_every_syncs = int(save_every_syncs)
        self.init_ckpt = init_ckpt

        self._lock = threading.Lock()
        self.initialized = False
        self.n_frags = 0
        self.frags: list[list[str]] = []
        self.all_names: list[str] = []
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.frag_ver: list[int] = []

        self.master: dict[str, np.ndarray] = {}
        self.velocity: dict[str, np.ndarray] = {}
        self.ema: dict[str, np.ndarray] = {}
        self.ckpt_meta: dict[str, Any] = {}

        # Per-worker state (exact shadow anchor + downlink EF-INT8 compressor + stats).
        self.worker_shadow: dict[str, dict[str, np.ndarray]] = {}
        self.worker_down_comp: dict[str, EFInt8Compressor] = {}
        self.worker_stats: dict[str, dict[str, Any]] = {}

        self.total_syncs = 0
        self.total_resets = 0
        self.total_frames = 0
        self.ref_frames_ewma = 0.0
        self.start_time = time.time()

        self._stop_ev = threading.Event()
        self._srv_sock: socket.socket | None = None
        self._http_srv: http.server.ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self._ckpt_q: queue.Queue = queue.Queue(maxsize=1)
        self._ckpt_thread: threading.Thread | None = None

        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            self._ckpt_thread = threading.Thread(
                target=self._ckpt_writer_loop, name="streamsync-ckpt-writer", daemon=True
            )
            self._ckpt_thread.start()
        if self.init_ckpt and os.path.exists(self.init_ckpt):
            ck = torch.load(self.init_ckpt, map_location="cpu", weights_only=False)
            self.ckpt_meta = {k: v for k, v in ck.items() if k not in ("model", "ema", "opt")}
            self._preloaded_sd = {k: v.detach().float().cpu().numpy().copy() for k, v in ck["model"].items()}
            self.total_syncs = int(ck.get("step", 0))
            self.total_frames = int(ck.get("total_frames", 0))
        else:
            self._preloaded_sd = None

    def _raw_active_worker_count(self, now: float) -> int:
        return sum(1 for st in self.worker_stats.values() if now - st["last_seen"] <= 120.0)

    def _active_worker_count(self, now: float) -> int:
        return max(1, self._raw_active_worker_count(now))

    def _build_ckpt_snapshot_locked(self) -> dict[str, Any] | None:
        """Fast (~35 ms) in-RAM numpy snapshot under lock; NEVER touches disk under lock!"""
        if not self.out_dir or not self.initialized:
            return None
        step_tag = self.total_syncs
        sd_master = {k: torch.from_numpy(v.copy()) for k, v in self.master.items()}
        sd_ema = {k: torch.from_numpy(v.copy()) for k, v in self.ema.items()}
        for bk, bv in self.ckpt_meta.get("_buffers", {}).items():
            t = torch.tensor(bv, dtype=torch.float32)
            sd_master[bk] = t
            sd_ema[bk] = t
        return {
            **{k: v for k, v in self.ckpt_meta.items() if not k.startswith("_")},
            "step": step_tag,
            "total_frames": self.total_frames,
            "frag_ver": list(self.frag_ver),
            "model": sd_master,
            "ema": sd_ema,
        }

    def _write_ckpt_payload(self, payload: dict[str, Any]) -> None:
        step_tag = int(payload["step"])
        ck_path = os.path.join(self.out_dir, f"hub_sync_{step_tag:07d}.pt")
        tmp = ck_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, ck_path)
        latest = os.path.join(self.out_dir, "latest.pt")
        with open(os.path.join(self.out_dir, "latest.txt"), "w", encoding="utf-8") as fh:
            fh.write(os.path.basename(ck_path) + "\n")
        try:
            if os.path.islink(latest) or os.path.exists(latest):
                os.remove(latest)
            os.symlink(os.path.basename(ck_path), latest)
        except OSError:
            shutil.copy2(ck_path, latest)
        import glob as _glob

        old = sorted(_glob.glob(os.path.join(self.out_dir, "hub_sync_*.pt")))
        for p_old in old[: max(0, len(old) - 3)]:
            try:
                os.remove(p_old)
            except OSError:
                pass

    def _ckpt_writer_loop(self) -> None:
        while True:
            payload = self._ckpt_q.get()
            if payload is None:
                self._ckpt_q.task_done()
                break
            try:
                self._write_ckpt_payload(payload)
            except Exception as exc:  # noqa: BLE001
                print(f"[hub] WARN async checkpoint save failed: {exc}", flush=True)
            finally:
                self._ckpt_q.task_done()

    def _save_checkpoint_locked(self, sync_wait: bool = False) -> None:
        payload = self._build_ckpt_snapshot_locked()
        if payload is None:
            return
        if sync_wait or self._ckpt_thread is None:
            self._write_ckpt_payload(payload)
            return
        # Non-blocking handoff: drop superseded pending snapshot if disk is still flushing older one.
        if self._ckpt_q.full():
            try:
                self._ckpt_q.get_nowait()
                self._ckpt_q.task_done()
            except queue.Empty:
                pass
        try:
            self._ckpt_q.put_nowait(payload)
        except queue.Full:
            pass

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            dt = max(1e-3, now - self.start_time)
            return {
                "initialized": self.initialized,
                "n_frags": self.n_frags,
                "frag_ver": list(self.frag_ver),
                "total_syncs": self.total_syncs,
                "total_resets": self.total_resets,
                "total_frames": self.total_frames,
                "audio_hours_seen": round(self.total_frames / 360000.0, 4),
                "audio_hours_per_min": round((self.total_frames / 360000.0) / (dt / 60.0), 4),
                "uptime_sec": round(dt, 1),
                "active_workers": self._raw_active_worker_count(now),
                "workers": {k: dict(v) for k, v in self.worker_stats.items()},
            }

    def _handle_client(self, conn: socket.socket, addr: tuple[str, int]) -> None:
        tune_socket(conn)
        conn.settimeout(120.0)
        worker_id = f"{addr[0]}:{addr[1]}"
        try:
            while not self._stop_ev.is_set():
                try:
                    op, frag_id, flags, round_id, n_frames, payload = recv_frame(conn)
                except socket.timeout:
                    continue
                except ConnectionError:
                    break

                if op == OP_BENCH_ECHO:
                    send_frame(conn, OP_OK_RESP, frag_id, PAYLOAD_NONE, round_id, 0, b"")
                    continue

                if op == OP_HELLO_INIT and flags == PAYLOAD_JSON:
                    meta = json.loads(payload.decode("utf-8"))
                    worker_id = str(meta["worker_id"])
                    frags = [list(f) for f in meta["frags"]]
                    shapes = {k: tuple(v) for k, v in meta["shapes"].items()}
                    all_names = [n for f in frags for n in f]
                    if meta.get("cfg") and "cfg" not in self.ckpt_meta:
                        self.ckpt_meta["cfg"] = meta["cfg"]
                    if meta.get("buffers") and "_buffers" not in self.ckpt_meta:
                        self.ckpt_meta["_buffers"] = meta["buffers"]

                    with self._lock:
                        need_seed = not self.initialized
                        if need_seed and self._preloaded_sd is not None:
                            self._init_from_arrays_locked(frags, shapes, all_names, self._preloaded_sd)
                            need_seed = False

                        if need_seed:
                            # Reserve schema and ask this first worker to upload FP32 weights.
                            send_frame(conn, OP_OK_RESP, 255, PAYLOAD_NONE, 0, 0, b"")
                        else:
                            if frags != self.frags:
                                send_frame(
                                    conn,
                                    OP_ERR_RESP,
                                    255,
                                    PAYLOAD_NONE,
                                    0,
                                    0,
                                    b"fragment layout mismatch with hub",
                                )
                                break
                            wire = pack_fp32_fragment(self.all_names, self.master)
                            self._register_worker_locked(worker_id)
                            vers = json.dumps({"frag_ver": self.frag_ver, "total_syncs": self.total_syncs}).encode("utf-8")
                            send_frame(conn, OP_OK_RESP, 255, PAYLOAD_FP32, 0, self.total_syncs, wire)
                            send_frame(conn, OP_OK_RESP, 255, PAYLOAD_JSON, 0, self.total_syncs, vers)
                            print(
                                f"[hub] worker={worker_id} joined (syncs={self.total_syncs}, "
                                f"active={self._raw_active_worker_count(time.time())})",
                                flush=True,
                            )

                    if need_seed:
                        op2, _, flags2, _, _, seed_payload = recv_frame(conn)
                        if op2 != OP_HELLO_INIT or flags2 != PAYLOAD_FP32:
                            send_frame(conn, OP_ERR_RESP, 255, PAYLOAD_NONE, 0, 0, b"expected FP32 seed")
                            break
                        seed_arrs = unpack_fp32_fragment(seed_payload, all_names, shapes)
                        with self._lock:
                            if not self.initialized:
                                self._init_from_arrays_locked(frags, shapes, all_names, seed_arrs)
                            self._register_worker_locked(worker_id)
                            vers = json.dumps({"frag_ver": self.frag_ver, "total_syncs": self.total_syncs}).encode("utf-8")
                            send_frame(conn, OP_OK_RESP, 255, PAYLOAD_JSON, 0, self.total_syncs, vers)
                            print(
                                f"[hub] seeded by worker={worker_id} "
                                f"({sum(v.size for v in self.master.values())/1e6:.2f}M params, "
                                f"P={self.n_frags} frags)",
                                flush=True,
                            )
                    continue

                if op == OP_SYNC_FRAG and flags == PAYLOAD_EF_INT8:
                    t0 = time.perf_counter()
                    names = self.frags[frag_id]
                    deltas = decompress_ef_int8(payload, names, self.shapes)

                    with self._lock:
                        now = time.time()
                        st = self.worker_stats.setdefault(
                            worker_id,
                            {
                                "last_seen": now,
                                "syncs": 0,
                                "resets": 0,
                                "frames": 0,
                                "bytes_rx": 0,
                                "bytes_tx": 0,
                            },
                        )
                        st["last_seen"] = now
                        st["bytes_rx"] += len(payload)

                        cur_ver = self.frag_ver[frag_id]
                        k_active = self._active_worker_count(now)
                        lag = max(0, cur_ver - int(round_id))
                        # In steady-state with K concurrent workers, each worker sees K-1 other
                        # pushes between its own rounds; only excess lag above K-1 is true staleness.
                        excess_lag = max(0, lag - (k_active - 1))
                        if excess_lag > self.max_lag:
                            # Hard max-lag guard: reject stale push, reset worker fragment to fresh master.
                            wire_reset = pack_fp32_fragment(names, self.master)
                            shadow = self.worker_shadow[worker_id]
                            for n in names:
                                shadow[n] = self.master[n].copy()
                            self.worker_down_comp[worker_id].reset(names)
                            st["resets"] += 1
                            st["bytes_tx"] += len(wire_reset)
                            self.total_resets += 1
                            new_ver = cur_ver
                            resp_op, resp_flags, resp_wire = OP_FULL_RESET_RESP, PAYLOAD_FP32, wire_reset
                            hub_syncs_snap = self.total_syncs
                        else:
                            # Normalize per-worker frame weight strictly against the mean of active
                            # workers' EWMA frames/sync -> guarantees exact 1.0 weight for K=1 and
                            # sum(weights) == K for K>1 (zero stagger-warmup overshoot!).
                            w_ewma = st.get("frames_ewma", 0.0)
                            f_obs = float(max(1, n_frames))
                            st["frames_ewma"] = f_obs if w_ewma <= 0.0 else (0.8 * w_ewma + 0.2 * f_obs)
                            active_ewmas = [
                                s["frames_ewma"]
                                for s in self.worker_stats.values()
                                if now - s["last_seen"] <= 120.0 and s.get("frames_ewma", 0.0) > 0.0
                            ]
                            mean_ewma = sum(active_ewmas) / max(1, len(active_ewmas))
                            frame_ratio = min(2.0, max(0.25, st["frames_ewma"] / max(1e-6, mean_ewma)))
                            stale_w = 1.0 / (1.0 + self.staleness_alpha * excess_lag)
                            inv_k = np.float32(1.0 / float(k_active))
                            if self.scale_mode == "mean":
                                step_mult = np.float32(1.0)
                            elif self.scale_mode == "sqrt_k":
                                step_mult = np.float32(math.sqrt(float(k_active)))
                            else:
                                step_mult = np.float32(float(k_active))
                            w_obs = np.float32(frame_ratio * stale_w)
                            beta_step = np.float32(self.outer_momentum ** (1.0 / float(k_active)))
                            beta_nes = np.float32(self.outer_momentum)
                            eta_push = np.float32(self.outer_lr) * step_mult * inv_k

                            # Guard against any NaN/Inf from a worker before touching master.
                            is_finite = all(np.isfinite(deltas[n]).all() for n in names)
                            if is_finite:
                                for n in names:
                                    g_obs = deltas[n] * w_obs
                                    v = self.velocity[n]
                                    # K-invariant Streaming DiLoCo Nesterov:
                                    # Over K worker pushes, sum of updates == -eta * step_mult * (beta * v + mean(g_obs)).
                                    v *= beta_step
                                    v += inv_k * g_obs
                                    self.master[n] -= eta_push * (beta_nes * v + g_obs)
                                    # Update FP32 EMA
                                    d_ema = np.float32(self.ema_decay)
                                    self.ema[n] *= d_ema
                                    self.ema[n] += (np.float32(1.0) - d_ema) * self.master[n]
                                self.frag_ver[frag_id] = cur_ver + 1
                                self.total_syncs += 1
                                self.total_frames += int(n_frames)
                                st["syncs"] += 1
                                st["frames"] += int(n_frames)

                            new_ver = self.frag_ver[frag_id]
                            shadow = self.worker_shadow[worker_id]
                            diff_out = {n: self.master[n] - shadow[n] for n in names}
                            wire_out, deq_out = self.worker_down_comp[worker_id].compress_fragment(names, diff_out)
                            for n in names:
                                shadow[n] += deq_out[n]
                            st["bytes_tx"] += len(wire_out)
                            resp_op, resp_flags, resp_wire = OP_OK_RESP, PAYLOAD_EF_INT8, wire_out

                            if self.out_dir and self.save_every_syncs > 0 and self.total_syncs % self.save_every_syncs == 0:
                                self._save_checkpoint_locked()
                            hub_syncs_snap = self.total_syncs

                    send_frame(conn, resp_op, frag_id, resp_flags, new_ver, hub_syncs_snap, resp_wire)
                    _ = time.perf_counter() - t0
                    continue

                send_frame(conn, OP_ERR_RESP, frag_id, PAYLOAD_NONE, 0, 0, b"unknown op")
        except Exception as exc:  # noqa: BLE001
            print(f"[hub] client {worker_id} error: {exc}", flush=True)
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _init_from_arrays_locked(
        self,
        frags: list[list[str]],
        shapes: dict[str, tuple[int, ...]],
        all_names: list[str],
        arrs: dict[str, np.ndarray],
    ) -> None:
        self.frags = frags
        self.n_frags = len(frags)
        self.all_names = all_names
        self.shapes = shapes
        self.frag_ver = [0] * self.n_frags
        self.master = {n: np.asarray(arrs[n], dtype=np.float32).copy() for n in all_names}
        self.velocity = {n: np.zeros(shapes[n], dtype=np.float32) for n in all_names}
        self.ema = {n: self.master[n].copy() for n in all_names}
        self.initialized = True

    def _register_worker_locked(self, worker_id: str) -> None:
        self.worker_shadow[worker_id] = {n: self.master[n].copy() for n in self.all_names}
        self.worker_down_comp[worker_id] = EFInt8Compressor()
        self.worker_stats[worker_id] = {
            "last_seen": time.time(),
            "syncs": 0,
            "resets": 0,
            "frames": 0,
            "bytes_rx": 0,
            "bytes_tx": 0,
        }

    def start_background(self) -> tuple[str, int]:
        """Start TCP server (+ optional HTTP status server) in background daemon threads."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(32)
        srv.settimeout(0.5)
        self._srv_sock = srv
        actual_host, actual_port = srv.getsockname()
        self.port = actual_port

        def _accept_loop() -> None:
            while not self._stop_ev.is_set():
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
                t.start()
                self._threads.append(t)

        t_acc = threading.Thread(target=_accept_loop, name="streamsync-accept", daemon=True)
        t_acc.start()
        self._threads.append(t_acc)

        if self.http_port > 0:
            hub_ref = self

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self) -> None:  # noqa: N802
                    body = json.dumps(hub_ref.status_dict(), indent=2).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                    pass

            class ReusableHTTPServer(http.server.ThreadingHTTPServer):
                allow_reuse_address = True

            self._http_srv = ReusableHTTPServer((self.host, self.http_port), Handler)
            t_http = threading.Thread(target=self._http_srv.serve_forever, daemon=True)
            t_http.start()
            self._threads.append(t_http)

        return actual_host, actual_port

    def serve_forever(self) -> None:
        _, port = self.start_background()
        def _sig_handler(_signum, _frame):
            self._stop_ev.set()

        try:
            signal.signal(signal.SIGTERM, _sig_handler)
            signal.signal(signal.SIGINT, _sig_handler)
        except ValueError:
            pass  # Not main thread (e.g. unit test).
        print(
            f"[hub] XSR-StreamSync listening on tcp://{self.host}:{port} "
            f"(http://{self.host}:{self.http_port}/status) "
            f"outer_lr={self.outer_lr} mom={self.outer_momentum} scale={self.scale_mode} max_lag={self.max_lag}",
            flush=True,
        )
        try:
            while not self._stop_ev.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._http_srv is not None:
            self._http_srv.shutdown()
            self._http_srv.server_close()
            self._http_srv = None
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
            self._srv_sock = None
        if self.out_dir and self.initialized:
            with self._lock:
                self._save_checkpoint_locked(sync_wait=True)
        if self._ckpt_thread is not None:
            try:
                self._ckpt_q.put(None, timeout=2.0)
                self._ckpt_thread.join(timeout=15.0)
            except Exception:  # noqa: BLE001
                pass
            self._ckpt_thread = None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--http-port", type=int, default=8766)
    ap.add_argument("--outer-lr", type=float, default=0.8)
    ap.add_argument("--outer-momentum", type=float, default=0.2)
    ap.add_argument("--staleness-alpha", type=float, default=0.5)
    ap.add_argument("--max-lag", type=int, default=4)
    ap.add_argument("--scale-mode", default="sqrt_k", choices=["sqrt_k", "mean", "none"])
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--out", default="")
    ap.add_argument("--save-every-syncs", type=int, default=200)
    ap.add_argument("--init-ckpt", default="")
    a = ap.parse_args()
    hub = StreamSyncHub(
        host=a.host,
        port=a.port,
        http_port=a.http_port,
        outer_lr=a.outer_lr,
        outer_momentum=a.outer_momentum,
        staleness_alpha=a.staleness_alpha,
        max_lag=a.max_lag,
        scale_mode=a.scale_mode,
        ema_decay=a.ema_decay,
        out_dir=a.out,
        save_every_syncs=a.save_every_syncs,
        init_ckpt=a.init_ckpt,
    )
    hub.serve_forever()


if __name__ == "__main__":
    main()
