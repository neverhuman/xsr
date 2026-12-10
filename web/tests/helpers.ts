import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parseLeaderboard } from "../src/loader.ts";
import type { Leaderboard } from "../src/types.ts";

export const dir = fileURLToPath(new URL(".", import.meta.url));
export const webRoot = fileURLToPath(new URL("..", import.meta.url));
export const FIXTURES = ["leaderboard_ranked13", "leaderboard_large40"] as const;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type J = any;

export function raw(name: (typeof FIXTURES)[number]): J {
  return JSON.parse(readFileSync(`${dir}fixtures/${name}.json`, "utf8"));
}

export function load(name: (typeof FIXTURES)[number]): Leaderboard {
  return parseLeaderboard(raw(name));
}
