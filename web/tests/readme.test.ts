import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { BEGIN_MARK, END_MARK, renderReadmeTable, speedCell, spliceReadme } from "../src/readme.ts";
import { FailClosedError } from "../src/loader.ts";
import { load, webRoot } from "./helpers.ts";

const cli = `${webRoot}src/cli.ts`;
mkdirSync(`${webRoot}.tmp-test`, { recursive: true });
const scratch = (): string => mkdtempSync(join(`${webRoot}.tmp-test`, "r-"));

test("README table: every ranked row once, sorted by composite, humans unnumbered, pending named", () => {
  const lb = load("leaderboard_ranked13");
  const t = renderReadmeTable(lb);
  const body = t.markdown.split("\n").filter((l) => l.startsWith("| ") && !l.startsWith("| #") && !l.startsWith("| ---"));
  const ranked = lb.rows.filter((r) => r.ranked);
  assert.equal(body.length, ranked.length);
  assert.equal(t.ranked + t.humans, ranked.length);
  const scores = body.map((l) => Number((l.split(" | ")[2] as string).replace(/\*/g, "").split(" ")[0]));
  assert.deepEqual(scores, [...scores].sort((a, b) => a - b), "ascending composite");
  const nums = body.map((l) => (l.split(" | ")[0] as string).replace("| ", "").trim()).filter((s) => s !== "");
  assert.deepEqual(nums, nums.map((_s, i) => String(i + 1)), "systems numbered 1..n, humans skipped");
  for (const l of body.filter((l) => l.includes("Human recording"))) assert.match(l, /^\|\s+\|/);
  for (const r of lb.rows.filter((r) => !r.ranked)) assert.ok(t.pending.includes(r.displayName));
  if (t.pending.length > 0) assert.match(t.markdown, /Being scored now/);
});

test("README table: speeds always name their machine (RT-51)", () => {
  const lb = load("leaderboard_ranked13");
  for (const r of lb.rows.filter((r) => r.ranked && r.category !== "real_human")) {
    const c = speedCell(r);
    if (r.rtfx === null) assert.equal(c, "not measured");
    else assert.match(c, /^[0-9.]+× \(.+, (1 core|GPU)\)$/);
  }
});

test("splice replaces only the marked block and is idempotent", () => {
  const readme = `# T\n\nbefore\n${BEGIN_MARK} old -->\nstale\n${END_MARK}\nafter\n`;
  const once = spliceReadme(readme, "| a |");
  assert.match(once, /^# T\n\nbefore\n<!-- V6_LEADERBOARD:BEGIN [^\n]*-->\n\| a \|\n<!-- V6_LEADERBOARD:END -->\nafter\n$/);
  assert.equal(spliceReadme(once, "| a |"), once);
});

test("splice fails closed on missing, duplicated or reversed markers", () => {
  assert.throws(() => spliceReadme("no markers", "x"), FailClosedError);
  assert.throws(() => spliceReadme(`${BEGIN_MARK} -->\n${END_MARK}\n${END_MARK}`, "x"), FailClosedError);
  assert.throws(() => spliceReadme(`${END_MARK}\n${BEGIN_MARK} -->`, "x"), FailClosedError);
});

test("CLI readme-table writes, then --check passes; a stale table fails --check with exit 2", () => {
  const d = scratch();
  const readme = `${d}/README.md`;
  writeFileSync(readme, `x\n${BEGIN_MARK} -->\n${END_MARK}\ny\n`);
  const input = `${webRoot}tests/fixtures/leaderboard_ranked13.json`;
  const run = (extra: string[]) => spawnSync(process.execPath, [cli, "readme-table", "--input", input, "--readme", readme, ...extra], { encoding: "utf8" });
  assert.equal(run(["--check"]).status, 2);
  assert.equal(run([]).status, 0);
  assert.equal(run(["--check"]).status, 0);
  assert.match(readFileSync(readme, "utf8"), /\| # \| System \|/);
  rmSync(d, { recursive: true });
});
