#!/usr/bin/env python3
"""XSR v5.0.0 Fleet MCP Server (`xsr-fleet`).

Manages status, log tailing, repo synchronization, and disk checks across:
  - xbabe3 (local, NVIDIA RTX 3090, /home/ubuntu/xsr, /mnt/xbabe3-external/xsr)
  - xbabe1 (SSH, NVIDIA RTX 4090, /dev/shm/xsr/repo)
  - xbabe4 (SSH, Apple M3 Ultra, /Users/agent/xsr-work/repo)
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_stdio import McpStdioServer

REPO_ROOT = "/home/ubuntu/xsr"

FLEET_NODES: dict[str, dict[str, Any]] = {
    "xbabe3": {
        "local": True,
        "accelerator": "NVIDIA GeForce RTX 3090",
        "os": "linux",
        "repo": "/home/ubuntu/xsr",
        "work": "/mnt/xbabe3-external/xsr",
        "log_dirs": ["/mnt/xbabe3-external/xsr/v5_studio", "/mnt/xbabe3-external/xsr/logs"],
        "mounts": ["/", "/mnt/xbabe3-external", "/dev/shm"],
    },
    "xbabe1": {
        "local": False,
        "ssh_target": "xbabe1",
        "accelerator": "NVIDIA GeForce RTX 4090",
        "os": "linux",
        "repo": "/dev/shm/xsr/repo",
        "work": "/dev/shm/xsr",
        "log_dirs": ["/dev/shm/xsr/runs", "/dev/shm/xsr"],
        "mounts": ["/", "/dev/shm"],
    },
    "xbabe4": {
        "local": False,
        "ssh_target": "xbabe4",
        "accelerator": "Apple M3 Ultra",
        "os": "macos",
        "repo": "/Users/agent/xsr-work/repo",
        "work": "/Users/agent/xsr-work",
        "log_dirs": ["/Users/agent/xsr-work/runs", "/Users/agent/xsr-work"],
        "mounts": ["/"],
    },
}


def _run_host_cmd(host: str, shell_cmd: str, timeout_s: int = 10) -> dict[str, Any]:
    node = FLEET_NODES[host]
    if node["local"]:
        cmd = ["bash", "-c", shell_cmd]
    else:
        cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={min(timeout_s, 6)}",
            node["ssh_target"],
            shell_cmd,
        ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": f"Timeout after {timeout_s}s"}
    except Exception as exc:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(exc)}


def _resolve_hosts(raw: Any) -> list[str]:
    if not raw:
        return ["xbabe3", "xbabe1", "xbabe4"]
    if isinstance(raw, str):
        raw = [raw]
    hosts = [str(h) for h in raw]
    unknown = [h for h in hosts if h not in FLEET_NODES]
    if unknown:
        raise ValueError(f"Unknown host(s): {unknown}. Valid hosts: {list(FLEET_NODES.keys())}")
    return hosts


server = McpStdioServer(
    name="xsr-fleet",
    version="5.0.0",
    description="XSR v5.0.0 multi-node fleet orchestration across xbabe3 (RTX 3090), xbabe1 (RTX 4090), and xbabe4 (M3 Ultra).",
)


@server.tool(
    name="fleet_status",
    description="Check live GPU/MPS utilization, memory, active XSR training processes, and git HEAD across xbabe3, xbabe1, and xbabe4.",
    input_schema={
        "type": "object",
        "properties": {
            "hosts": {
                "type": "array",
                "items": {"type": "string", "enum": ["xbabe3", "xbabe1", "xbabe4"]},
                "description": "Subset of fleet hosts to probe (default: all 3).",
            },
            "timeout_s": {"type": "integer", "default": 10, "minimum": 2, "maximum": 60},
        },
        "additionalProperties": False,
    },
)
def fleet_status(args: dict[str, Any]) -> dict[str, Any]:
    hosts = _resolve_hosts(args.get("hosts"))
    timeout_s = int(args.get("timeout_s", 10))
    results: dict[str, Any] = {}

    for host in hosts:
        node = FLEET_NODES[host]
        repo = shlex.quote(node["repo"])
        if node["os"] == "linux":
            probe = (
                "echo '===HOST==='; hostname; uptime; "
                "echo '===GPU==='; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null || echo 'no-gpu'; "
                "echo '===PROCS==='; ps -eo pid,pcpu,pmem,etime,args | grep -E '(train_|vocos|acoustic|prep_v4|eval_semiotic|fleet_eval|xsr (speak|stream|bench|tui|verify))' | grep -v grep | cut -c1-200 | head -n 10 || true; "
                f"echo '===GIT==='; git -C {repo} rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'no-git'; "
                f"git -C {repo} rev-parse --short HEAD 2>/dev/null || true"
            )
        else:
            probe = (
                "echo '===HOST==='; hostname; uptime; "
                "echo '===GPU==='; sysctl -n machdep.cpu.brand_string 2>/dev/null; "
                "sysctl -n hw.memsize 2>/dev/null | awk '{printf \"RAM_GB=%.1f\\n\", $1/1073741824}'; "
                "echo '===PROCS==='; ps -Ao pid,pcpu,pmem,etime,command | grep -E '(train_|vocos|acoustic|prep_v4|eval_semiotic|fleet_eval|xsr (speak|stream|bench|tui|verify))' | grep -v grep | cut -c1-200 | head -n 10 || true; "
                f"echo '===GIT==='; git -C {repo} rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'no-git'; "
                f"git -C {repo} rev-parse --short HEAD 2>/dev/null || true"
            )
        r = _run_host_cmd(host, probe, timeout_s=timeout_s)
        sections: dict[str, list[str]] = {}
        cur = "raw"
        for line in r["stdout"].splitlines():
            if line.startswith("===") and line.endswith("==="):
                cur = line.strip("=").lower()
                sections[cur] = []
            else:
                sections.setdefault(cur, []).append(line)

        gpu_lines = [l.strip() for l in sections.get("gpu", []) if l.strip()]
        git_lines = [l.strip() for l in sections.get("git", []) if l.strip()]
        results[host] = {
            "reachable": r["ok"],
            "accelerator": node["accelerator"],
            "repo": node["repo"],
            "host_uptime": sections.get("host", []),
            "gpu_or_hw": gpu_lines,
            "active_xsr_procs": [l.strip() for l in sections.get("procs", []) if l.strip()],
            "git_branch": git_lines[0] if len(git_lines) >= 1 else None,
            "git_sha": git_lines[1] if len(git_lines) >= 2 else None,
            "error": r["stderr"] if not r["ok"] else None,
        }

    return {"fleet": results, "reachable_count": sum(1 for v in results.values() if v["reachable"])}


@server.tool(
    name="fleet_tail_log",
    description="Tail recent lines of a log file on xbabe3, xbabe1, or xbabe4 (auto-discovers latest *.log if path omitted).",
    input_schema={
        "type": "object",
        "properties": {
            "host": {"type": "string", "enum": ["xbabe3", "xbabe1", "xbabe4"], "default": "xbabe3"},
            "path": {"type": "string", "description": "Absolute or remote path to log file. Omit to tail most recently modified *.log."},
            "lines": {"type": "integer", "default": 40, "minimum": 1, "maximum": 500},
            "timeout_s": {"type": "integer", "default": 10},
        },
        "additionalProperties": False,
    },
)
def fleet_tail_log(args: dict[str, Any]) -> dict[str, Any]:
    host = str(args.get("host", "xbabe3"))
    if host not in FLEET_NODES:
        raise ValueError(f"Unknown host: {host}")
    lines = max(1, min(500, int(args.get("lines", 40))))
    timeout_s = int(args.get("timeout_s", 10))
    path = args.get("path")

    if path:
        qpath = shlex.quote(str(path))
        cmd = f"if [ -f {qpath} ]; then echo '===FILE==='; echo {qpath}; echo '===TAIL==='; tail -n {lines} {qpath}; else echo 'NOT_FOUND' >&2; exit 2; fi"
    else:
        search_dirs = " ".join(shlex.quote(d) for d in FLEET_NODES[host]["log_dirs"])
        cmd = (
            f"sh -c 'DIRS=\"\"; for d in {search_dirs}; do [ -d \"$d\" ] && DIRS=\"$DIRS $d\"; done; "
            "if [ -z \"$DIRS\" ]; then echo NO_LOGS_FOUND; exit 0; fi; "
            "LATEST=$(find $DIRS -maxdepth 2 \\( -name cache -o -name checkpoints -o -name .git \\) -prune "
            "-o -type f -name \"*.log\" -exec ls -t {} + 2>/dev/null | head -n 1); "
            "if [ -n \"$LATEST\" ]; then echo \"===FILE===\"; echo \"$LATEST\"; echo \"===TAIL===\"; "
            f"tail -n {lines} \"$LATEST\"; else echo NO_LOGS_FOUND; fi'"
        )

    r = _run_host_cmd(host, cmd, timeout_s=timeout_s)
    file_path = path
    tail_lines: list[str] = []
    mode = None
    for line in r["stdout"].splitlines():
        if line == "===FILE===":
            mode = "file"
        elif line == "===TAIL===":
            mode = "tail"
        elif mode == "file":
            file_path = line.strip()
        elif mode == "tail":
            tail_lines.append(line)

    return {
        "host": host,
        "ok": r["ok"],
        "file": file_path,
        "lines_requested": lines,
        "lines_returned": len(tail_lines),
        "tail": "\n".join(tail_lines),
        "stderr": r["stderr"] or None,
    }


@server.tool(
    name="fleet_sync_repo",
    description="Synchronize /home/ubuntu/xsr code to remote fleet nodes (xbabe1, xbabe4) via rsync (supports dry_run).",
    input_schema={
        "type": "object",
        "properties": {
            "hosts": {
                "type": "array",
                "items": {"type": "string", "enum": ["xbabe1", "xbabe4"]},
                "description": "Remote targets to sync (default: ['xbabe1', 'xbabe4']).",
            },
            "subpaths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional repo-relative subpaths (e.g. ['python/xsr', 'scripts', 'tools/mcp']). Defaults to full code tree excluding models/target/.git.",
            },
            "dry_run": {"type": "boolean", "default": True, "description": "Preview rsync transfers without modifying remote files."},
            "timeout_s": {"type": "integer", "default": 60},
        },
        "additionalProperties": False,
    },
)
def fleet_sync_repo(args: dict[str, Any]) -> dict[str, Any]:
    raw_hosts = args.get("hosts") or ["xbabe1", "xbabe4"]
    hosts = _resolve_hosts(raw_hosts)
    dry_run = bool(args.get("dry_run", True))
    timeout_s = int(args.get("timeout_s", 60))
    subpaths = args.get("subpaths") or ["python/xsr/", "scripts/", "crates/", "tools/mcp/", "Cargo.toml", "Cargo.lock"]

    results: dict[str, Any] = {}
    for host in hosts:
        if FLEET_NODES[host]["local"]:
            results[host] = {"skipped": True, "reason": "xbabe3 is the local source host"}
            continue
        remote_repo = FLEET_NODES[host]["repo"]
        ssh_target = FLEET_NODES[host]["ssh_target"]

        # Ensure remote directory exists first (unless dry_run fails on missing parent)
        if not dry_run:
            _run_host_cmd(host, f"mkdir -p {shlex.quote(remote_repo)}", timeout_s=10)

        rsync_cmd = [
            "rsync",
            "-az",
            "--relative",
            "--itemize-changes",
            "--exclude", ".git",
            "--exclude", "target",
            "--exclude", "__pycache__",
            "--exclude", "*.pyc",
            "--exclude", ".pytest_cache",
            "-e", "ssh -o BatchMode=yes -o ConnectTimeout=5",
        ]
        if dry_run:
            rsync_cmd.append("--dry-run")

        valid_rel: list[str] = []
        for sp in subpaths:
            clean = str(sp).lstrip("/")
            full = os.path.join(REPO_ROOT, clean)
            if os.path.exists(full):
                valid_rel.append(clean)

        if not valid_rel:
            results[host] = {"ok": False, "error": f"No valid subpaths found under {REPO_ROOT}"}
            continue

        rsync_cmd.extend(valid_rel)
        rsync_cmd.append(f"{ssh_target}:{remote_repo}/")

        try:
            proc = subprocess.run(rsync_cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout_s)
            changes = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            results[host] = {
                "ok": proc.returncode == 0,
                "dry_run": dry_run,
                "remote_repo": remote_repo,
                "subpaths": valid_rel,
                "changed_count": len(changes),
                "changes_preview": changes[:40],
                "stderr": proc.stderr.strip() or None,
            }
        except Exception as exc:
            results[host] = {"ok": False, "error": str(exc)}

    return {"source": REPO_ROOT, "dry_run": dry_run, "results": results}


@server.tool(
    name="fleet_disk_check",
    description="Inspect disk/tmpfs free space and utilization alerts across xbabe3, xbabe1, and xbabe4.",
    input_schema={
        "type": "object",
        "properties": {
            "hosts": {
                "type": "array",
                "items": {"type": "string", "enum": ["xbabe3", "xbabe1", "xbabe4"]},
            },
            "warn_pct": {"type": "integer", "default": 90, "minimum": 50, "maximum": 99},
            "timeout_s": {"type": "integer", "default": 10},
        },
        "additionalProperties": False,
    },
)
def fleet_disk_check(args: dict[str, Any]) -> dict[str, Any]:
    hosts = _resolve_hosts(args.get("hosts"))
    warn_pct = int(args.get("warn_pct", 90))
    timeout_s = int(args.get("timeout_s", 10))
    out: dict[str, Any] = {}
    alerts: list[str] = []

    for host in hosts:
        node = FLEET_NODES[host]
        mounts = " ".join(shlex.quote(m) for m in node["mounts"])
        cmd = f"df -Pk {mounts} 2>/dev/null"
        r = _run_host_cmd(host, cmd, timeout_s=timeout_s)
        entries: list[dict[str, Any]] = []
        seen_mounts: set[str] = set()
        for ln in r["stdout"].splitlines()[1:]:
            parts = ln.split()
            if len(parts) < 6:
                continue
            fs, blocks_k, used_k, avail_k, cap_s, mnt = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            if mnt in seen_mounts:
                continue
            seen_mounts.add(mnt)
            try:
                pct = int(cap_s.rstrip("%"))
                total_gb = round(int(blocks_k) / (1024 * 1024), 2)
                used_gb = round(int(used_k) / (1024 * 1024), 2)
                avail_gb = round(int(avail_k) / (1024 * 1024), 2)
            except ValueError:
                pct, total_gb, used_gb, avail_gb = -1, 0.0, 0.0, 0.0
            entry = {
                "filesystem": fs,
                "mount": mnt,
                "total_gb": total_gb,
                "used_gb": used_gb,
                "avail_gb": avail_gb,
                "use_pct": pct,
                "alert": pct >= warn_pct,
            }
            entries.append(entry)
            if pct >= warn_pct:
                alerts.append(f"{host}:{mnt} at {pct}% ({avail_gb} GB free)")
        out[host] = {"reachable": r["ok"], "mounts": entries, "error": r["stderr"] if not r["ok"] else None}

    return {"warn_pct": warn_pct, "alerts": alerts, "hosts": out}


if __name__ == "__main__":
    raise SystemExit(server.run_cli())
