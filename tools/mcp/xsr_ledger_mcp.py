#!/usr/bin/env python3
"""XSR v5.0.0 SQLite Experiment Ledger MCP Server (`xsr-ledger`).

Persists all ground-truth baselines, v4 reference rows, and v5 training/eval arms
in `/mnt/xbabe3-external/xsr/v5_studio/experiments.db`.

Tools:
  - log_run: upsert an experiment run / baseline measurement into SQLite
  - compare_arms: side-by-side comparison of arms vs baseline (xsr_v4_0_0) and L0 target (jenny_L0)
  - best_checkpoint: rank checkpoints by a target metric with optional hard v5 gates
"""
from __future__ import annotations

import datetime
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_stdio import McpStdioServer

DEFAULT_DB_PATH = os.environ.get("XSR_LEDGER_DB", "/mnt/xbabe3-external/xsr/v5_studio/experiments.db")

METRIC_COLUMNS: dict[str, str] = {
    # col -> direction ("higher" or "lower")
    "utmos_test": "higher",
    "utmos_dev": "higher",
    "wer_test_pct": "lower",
    "wer_tech_pct": "lower",
    "tile_8pc_4_8k": "lower",
    "tile_8pc_8_12k": "lower",
    "tile_8pc_12_16k": "lower",
    "clock_s_4_8k": "lower",
    "clock_s_8_12k": "lower",
    "env_prom_100hz_4_8k": "lower",
    "env_prom_100hz_8_12k": "lower",
    "cross_seed_cos_sq": "lower",
    "w1_ms_4_8k": "lower",
    "w1_ms_8_12k": "lower",
    "rtfx_1core": "higher",
    "first_pcm_ms": "lower",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE NOT NULL,
    arm TEXT NOT NULL,
    stage TEXT DEFAULT '',
    step INTEGER DEFAULT 0,
    checkpoint_path TEXT DEFAULT '',
    git_sha TEXT DEFAULT '',
    utmos_test REAL,
    utmos_dev REAL,
    wer_test_pct REAL,
    wer_tech_pct REAL,
    tile_8pc_4_8k REAL,
    tile_8pc_8_12k REAL,
    tile_8pc_12_16k REAL,
    clock_s_4_8k REAL,
    clock_s_8_12k REAL,
    env_prom_100hz_4_8k REAL,
    env_prom_100hz_8_12k REAL,
    cross_seed_cos_sq REAL,
    w1_ms_4_8k REAL,
    w1_ms_8_12k REAL,
    rtfx_1core REAL,
    first_pcm_ms REAL,
    stdin_eq_text_0ulp INTEGER,
    notes TEXT DEFAULT '',
    extra_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_arm ON runs(arm);
CREATE INDEX IF NOT EXISTS idx_runs_stage ON runs(stage);
"""


def _connect(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA_SQL)
    return conn


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    if d.get("stdin_eq_text_0ulp") is not None:
        d["stdin_eq_text_0ulp"] = bool(d["stdin_eq_text_0ulp"])
    try:
        d["extra"] = json.loads(d.pop("extra_json") or "{}")
    except json.JSONDecodeError:
        d["extra"] = {}
    return d


server = McpStdioServer(
    name="xsr-ledger",
    version="5.0.0",
    description="XSR v5.0.0 SQLite experiment ledger (/mnt/xbabe3-external/xsr/v5_studio/experiments.db) for tracking baselines, arms, and checkpoints.",
)


@server.tool(
    name="log_run",
    description="Insert or update an experiment/baseline run in the XSR v5.0.0 SQLite ledger.",
    input_schema={
        "type": "object",
        "properties": {
            "run_id": {"type": "string", "description": "Unique run identifier (e.g. 'jenny_L0_day1', 'xsr_v4_0_0_release', 'v5_p1_vocos_step10k')."},
            "arm": {"type": "string", "description": "Experiment arm name (e.g. 'jenny_L0', 'xsr_v4_0_0', 'v5_p1_vocos')."},
            "stage": {"type": "string", "default": ""},
            "step": {"type": "integer", "default": 0},
            "checkpoint_path": {"type": "string", "default": ""},
            "git_sha": {"type": "string", "default": ""},
            "utmos_test": {"type": ["number", "null"]},
            "utmos_dev": {"type": ["number", "null"]},
            "wer_test_pct": {"type": ["number", "null"]},
            "wer_tech_pct": {"type": ["number", "null"]},
            "tile_8pc_4_8k": {"type": ["number", "null"]},
            "tile_8pc_8_12k": {"type": ["number", "null"]},
            "tile_8pc_12_16k": {"type": ["number", "null"]},
            "clock_s_4_8k": {"type": ["number", "null"]},
            "clock_s_8_12k": {"type": ["number", "null"]},
            "env_prom_100hz_4_8k": {"type": ["number", "null"]},
            "env_prom_100hz_8_12k": {"type": ["number", "null"]},
            "cross_seed_cos_sq": {"type": ["number", "null"]},
            "w1_ms_4_8k": {"type": ["number", "null"]},
            "w1_ms_8_12k": {"type": ["number", "null"]},
            "rtfx_1core": {"type": ["number", "null"]},
            "first_pcm_ms": {"type": ["number", "null"]},
            "stdin_eq_text_0ulp": {"type": ["boolean", "null"]},
            "notes": {"type": "string", "default": ""},
            "extra": {"type": "object", "description": "Arbitrary extra JSON metrics/metadata."},
            "db_path": {"type": "string", "default": DEFAULT_DB_PATH},
        },
        "required": ["run_id", "arm"],
        "additionalProperties": False,
    },
)
def log_run(args: dict[str, Any]) -> dict[str, Any]:
    db_path = str(args.get("db_path", DEFAULT_DB_PATH))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

    cols = [
        "run_id", "arm", "stage", "step", "checkpoint_path", "git_sha",
        *METRIC_COLUMNS.keys(),
        "stdin_eq_text_0ulp", "notes", "extra_json", "created_at",
    ]
    parity = args.get("stdin_eq_text_0ulp")
    parity_int = None if parity is None else (1 if bool(parity) else 0)
    extra_json = json.dumps(args.get("extra") or {}, ensure_ascii=False)

    values = [
        str(args["run_id"]),
        str(args["arm"]),
        str(args.get("stage", "")),
        int(args.get("step", 0)),
        str(args.get("checkpoint_path", "")),
        str(args.get("git_sha", "")),
        *[args.get(k) for k in METRIC_COLUMNS.keys()],
        parity_int,
        str(args.get("notes", "")),
        extra_json,
        now,
    ]

    placeholders = ", ".join("?" for _ in cols)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "run_id")

    with _connect(db_path) as conn:
        conn.execute(
            f"INSERT INTO runs ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(run_id) DO UPDATE SET {updates}",
            values,
        )
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (str(args["run_id"]),)).fetchone()

    return {"ok": True, "db_path": db_path, "run": _row_to_dict(row)}


@server.tool(
    name="compare_arms",
    description="Compare experiment arms side-by-side (latest step per arm) with deltas vs baseline_arm (default xsr_v4_0_0) and target_arm (default jenny_L0).",
    input_schema={
        "type": "object",
        "properties": {
            "arms": {"type": "array", "items": {"type": "string"}, "description": "Arms to include (omit for all arms)."},
            "baseline_arm": {"type": "string", "default": "xsr_v4_0_0"},
            "target_arm": {"type": "string", "default": "jenny_L0"},
            "db_path": {"type": "string", "default": DEFAULT_DB_PATH},
        },
        "additionalProperties": False,
    },
)
def compare_arms(args: dict[str, Any]) -> dict[str, Any]:
    db_path = str(args.get("db_path", DEFAULT_DB_PATH))
    arms_filter = args.get("arms")
    baseline_arm = str(args.get("baseline_arm", "xsr_v4_0_0"))
    target_arm = str(args.get("target_arm", "jenny_L0"))

    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY step DESC, id DESC").fetchall()

    latest_by_arm: dict[str, dict[str, Any]] = {}
    counts_by_arm: dict[str, int] = {}
    for r in rows:
        d = _row_to_dict(r)
        arm = d["arm"]
        counts_by_arm[arm] = counts_by_arm.get(arm, 0) + 1
        if arm not in latest_by_arm:
            latest_by_arm[arm] = d

    selected_arms = list(arms_filter) if arms_filter else sorted(latest_by_arm.keys())
    base = latest_by_arm.get(baseline_arm)
    targ = latest_by_arm.get(target_arm)

    comparison: list[dict[str, Any]] = []
    for arm in selected_arms:
        if arm not in latest_by_arm:
            continue
        cur = latest_by_arm[arm]
        deltas_vs_base: dict[str, float] = {}
        deltas_vs_target: dict[str, float] = {}
        for m in METRIC_COLUMNS:
            v = cur.get(m)
            if v is None:
                continue
            if base and base.get(m) is not None:
                deltas_vs_base[m] = round(float(v) - float(base[m]), 5)
            if targ and targ.get(m) is not None:
                deltas_vs_target[m] = round(float(v) - float(targ[m]), 5)
        comparison.append(
            {
                "arm": arm,
                "run_id": cur["run_id"],
                "stage": cur["stage"],
                "step": cur["step"],
                "runs_in_arm": counts_by_arm.get(arm, 0),
                "metrics": {m: cur.get(m) for m in METRIC_COLUMNS if cur.get(m) is not None},
                "stdin_eq_text_0ulp": cur.get("stdin_eq_text_0ulp"),
                "delta_vs_baseline": deltas_vs_base,
                "delta_vs_target": deltas_vs_target,
                "notes": cur.get("notes"),
            }
        )

    return {
        "db_path": db_path,
        "total_runs": len(rows),
        "baseline_arm": baseline_arm,
        "target_arm": target_arm,
        "arms": comparison,
    }


@server.tool(
    name="best_checkpoint",
    description="Return top-ranked checkpoints/runs from the SQLite ledger by a chosen metric with optional arm/stage/gate filters.",
    input_schema={
        "type": "object",
        "properties": {
            "metric": {
                "type": "string",
                "enum": list(METRIC_COLUMNS.keys()),
                "default": "tile_8pc_4_8k",
            },
            "arm": {"type": "string", "description": "Optional arm filter."},
            "stage": {"type": "string", "description": "Optional stage filter."},
            "exclude_arms": {"type": "array", "items": {"type": "string"}, "description": "Arms to exclude (e.g. ['jenny_L0'])."},
            "max_wer_test_pct": {"type": "number"},
            "max_tile_8pc_4_8k": {"type": "number"},
            "max_clock_s_4_8k": {"type": "number"},
            "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
            "db_path": {"type": "string", "default": DEFAULT_DB_PATH},
        },
        "additionalProperties": False,
    },
)
def best_checkpoint(args: dict[str, Any]) -> dict[str, Any]:
    db_path = str(args.get("db_path", DEFAULT_DB_PATH))
    metric = str(args.get("metric", "tile_8pc_4_8k"))
    if metric not in METRIC_COLUMNS:
        raise ValueError(f"Unsupported metric '{metric}'. Valid: {list(METRIC_COLUMNS.keys())}")
    direction = "DESC" if METRIC_COLUMNS[metric] == "higher" else "ASC"
    limit = int(args.get("limit", 5))

    where = [f"{metric} IS NOT NULL"]
    params: list[Any] = []
    if args.get("arm"):
        where.append("arm = ?")
        params.append(str(args["arm"]))
    if args.get("stage"):
        where.append("stage = ?")
        params.append(str(args["stage"]))
    excl = args.get("exclude_arms") or []
    if excl:
        where.append(f"arm NOT IN ({', '.join('?' for _ in excl)})")
        params.extend(str(a) for a in excl)
    if args.get("max_wer_test_pct") is not None:
        where.append("(wer_test_pct IS NOT NULL AND wer_test_pct <= ?)")
        params.append(float(args["max_wer_test_pct"]))
    if args.get("max_tile_8pc_4_8k") is not None:
        where.append("(tile_8pc_4_8k IS NOT NULL AND tile_8pc_4_8k <= ?)")
        params.append(float(args["max_tile_8pc_4_8k"]))
    if args.get("max_clock_s_4_8k") is not None:
        where.append("(clock_s_4_8k IS NOT NULL AND clock_s_4_8k <= ?)")
        params.append(float(args["max_clock_s_4_8k"]))

    sql = f"SELECT * FROM runs WHERE {' AND '.join(where)} ORDER BY {metric} {direction}, step DESC LIMIT ?"
    params.append(limit)

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    ranked = [_row_to_dict(r) for r in rows]
    return {
        "db_path": db_path,
        "metric": metric,
        "order": direction,
        "count": len(ranked),
        "best": ranked[0] if ranked else None,
        "candidates": ranked,
    }


if __name__ == "__main__":
    raise SystemExit(server.run_cli())
