// Speed-machine bookkeeping for the hero (RT-51): "x real time on one core" is only comparable
// between rows measured on the same CPU model, so rows are grouped by a normalised model string.

import { FailClosedError, isXsrV6 } from "./loader.ts";
import type { Row } from "./types.ts";

const VENDORS = /^(amd|apple|intel|nvidia|qualcomm|ampere|arm|aws|google|ibm|samsung)$/i;

/**
 * "xbabe1 (AMD Ryzen Threadripper PRO 3995WX (Zen 2))" and
 * "xbabe0 (AMD Ryzen Threadripper PRO 3995WX 64-Cores)" -> "AMD Ryzen Threadripper PRO 3995WX".
 * "Apple M3 Ultra (1c Pure-Rust INT8)" -> "Apple M3 Ultra". Host-name prefixes, core counts and
 * parenthetical notes are not part of the CPU model.
 */
export function normalizeCpuModel(raw: string): string {
  let s = raw.trim();
  const m = /^([A-Za-z0-9_.-]+)\s*\((.*)\)\s*$/.exec(s);
  if (m && !VENDORS.test(m[1] as string)) s = (m[2] as string).trim();
  for (let i = 0; i < 4; i++) s = s.replace(/\s*\([^()]*\)\s*/g, " ");
  s = s
    .replace(/\s*\(.*$/, "") // unbalanced trailing parenthesis
    .replace(/\b\d+[- ]?Cores?\b/gi, "")
    .replace(/\b\d+[- ]?(threads?|cpus?)\b/gi, "")
    .replace(/\s+/g, " ")
    .replace(/[\s()]+$/, "")
    .trim();
  return s === "" ? raw.trim() : s;
}

/** Short machine name for labels: "Apple M4 Max" -> "M4 Max", "AMD Ryzen Threadripper PRO 3995WX" -> "Threadripper PRO 3995WX". */
export function shortMachine(model: string): string {
  return model
    .replace(/^(AMD\s+Ryzen\s+|AMD\s+|Apple\s+|Intel\(R\)\s+|Intel\s+|NVIDIA\s+(GeForce\s+)?)/i, "")
    .replace(/\s+/g, " ")
    .trim();
}

export const isCpuRow = (r: Row): boolean => r.category !== "real_human" && r.hardware === "cpu_1core" && r.rtfx !== null;

export interface SpeedAxis {
  /** Normalised CPU model on the shared axis. */
  model: string;
  rows: Row[];
  /** One-core CPU rows measured on another machine: shown by score only. */
  other: Row[];
  /** Why this model was chosen. */
  reason: "xsr_v6" | "speed-host" | "majority";
}

/** Model of a ranked CPU row; fails closed when none is recorded (RT-51). */
export function hostOf(r: Row): string {
  if (r.speedHostCpuModel === null || r.speedHostCpuModel.trim() === "") {
    throw new FailClosedError(
      "speed-host",
      `RT-51: ranked CPU row ${r.engineId} records no speed_host_cpu_model, so its speed cannot be placed on any machine's axis. Re-measure it or record the host.`,
    );
  }
  return normalizeCpuModel(r.speedHostCpuModel);
}

export function pickSpeedAxis(rows: readonly Row[], speedHost?: string): SpeedAxis {
  const cpu = rows.filter(isCpuRow);
  const model = new Map(cpu.map((r) => [r.engineId, hostOf(r)] as const));
  let chosen: string | undefined;
  let reason: SpeedAxis["reason"] = "majority";
  const xsr = cpu.filter(isXsrV6);
  const requested = speedHost === undefined ? undefined : normalizeCpuModel(speedHost);
  if (xsr.length > 0) {
    chosen = model.get(([...xsr].sort((a, b) => a.engineId.localeCompare(b.engineId))[0] as Row).engineId);
    reason = "xsr_v6";
    if (requested !== undefined && requested !== chosen) {
      throw new FailClosedError("speed-host", `--speed-host "${requested}" conflicts with the xsr_v6 row's machine "${chosen}": the CPU axis uses the machine XSR was measured on.`);
    }
  } else if (requested !== undefined) {
    chosen = requested;
    reason = "speed-host";
    if (![...model.values()].includes(requested)) {
      throw new FailClosedError("speed-host", `--speed-host "${requested}" matches no ranked CPU row; known models: ${[...new Set(model.values())].join("; ") || "none"}`);
    }
  } else {
    const counts = new Map<string, number>();
    for (const m of model.values()) counts.set(m, (counts.get(m) ?? 0) + 1);
    chosen = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0]?.[0];
  }
  if (chosen === undefined) return { model: "", rows: [], other: [], reason };
  return {
    model: chosen,
    rows: cpu.filter((r) => model.get(r.engineId) === chosen),
    other: cpu.filter((r) => model.get(r.engineId) !== chosen),
    reason,
  };
}
