import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { dir, webRoot } from "./helpers.ts";

const cli = `${webRoot}src/cli.ts`;
const run = (args: string[]): { status: number | null; out: string; err: string } => {
  const r = spawnSync(process.execPath, [cli, "build", ...args], { encoding: "utf8" });
  return { status: r.status, out: r.stdout, err: r.stderr };
};
// Scratch lives inside the lane (gitignored), never in /tmp.
mkdirSync(`${webRoot}.tmp-test`, { recursive: true });
const scratch = (): string => mkdtempSync(join(`${webRoot}.tmp-test`, "t-"));

test("CLI exits 2 with a clear message on a wrong formula version", () => {
  const d = scratch();
  const j = JSON.parse(readFileSync(`${dir}fixtures/leaderboard_ranked13.json`, "utf8"));
  j.formula_version = "xsr.hpl_v6_superloss/v2";
  writeFileSync(`${d}/bad.json`, JSON.stringify(j));
  const r = run(["--input", `${d}/bad.json`, "--out", `${d}/o`, "--page", `${d}/p.html`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /FAIL-CLOSED \[formula\]/);
  assert.deepEqual(readdirSync(d), ["bad.json"], "nothing written on failure");
  rmSync(d, { recursive: true });
});

test("CLI exits 2 when there is no ranked xsr_v6 row, and writes nothing", () => {
  const d = scratch();
  const j = JSON.parse(readFileSync(`${dir}fixtures/leaderboard_ranked13.json`, "utf8"));
  j.entries = j.entries.filter((e: { category: string }) => e.category !== "xsr");
  j.n_entries = j.entries.length;
  j.n_ranked = j.entries.filter((e: { rank_status: string }) => e.rank_status === "ranked").length;
  writeFileSync(`${d}/noxsr.json`, JSON.stringify(j));
  const r = run(["--input", `${d}/noxsr.json`, "--out", `${d}/o`, "--page", `${d}/p.html`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /no-xsr-v6/);
  assert.deepEqual(readdirSync(d), ["noxsr.json"]);
  rmSync(d, { recursive: true });
});

test("CLI refuses to write a synthetic fixture into docs/", () => {
  const r = run(["--input", `${dir}fixtures/leaderboard_ranked13.json`]);
  assert.equal(r.status, 2);
  assert.match(r.err, /synthetic/);
});

test("CLI writes 10 SVGs and a page, byte-identical on a second run", () => {
  const d = scratch();
  const args = ["--input", `${dir}fixtures/leaderboard_large40.json`, "--out", `${d}/a`, "--page", `${d}/a/index.html`];
  assert.equal(run(args).status, 0);
  const a = readdirSync(`${d}/a`).sort();
  assert.equal(a.filter((f) => f.endsWith(".svg")).length, 10);
  assert.ok(a.includes("index.html"));
  assert.equal(run(["--input", `${dir}fixtures/leaderboard_large40.json`, "--out", `${d}/b`, "--page", `${d}/b/index.html`]).status, 0);
  for (const f of a) assert.equal(readFileSync(`${d}/a/${f}`, "utf8"), readFileSync(`${d}/b/${f}`, "utf8"), f);
  rmSync(d, { recursive: true });
});

test("PDF conversion is reproducible (skipped when rsvg-convert is absent)", (t) => {
  if (spawnSync("rsvg-convert", ["--version"]).status !== 0) return t.skip("rsvg-convert not installed");
  const d = scratch();
  const args = (o: string): string[] => ["--input", `${dir}fixtures/leaderboard_ranked13.json`, "--out", `${d}/${o}`, "--page", `${d}/${o}/i.html`, "--pdf", "--only", "hero,breakdown", "--themes", "light"];
  assert.equal(run(args("a")).status, 0);
  assert.equal(run(args("b")).status, 0);
  const pdfs = readdirSync(`${d}/a`).filter((f) => f.endsWith(".pdf"));
  assert.equal(pdfs.length, 2);
  for (const f of pdfs) {
    const x = readFileSync(`${d}/a/${f}`);
    assert.equal(x.subarray(0, 5).toString(), "%PDF-");
    assert.ok(x.equals(readFileSync(`${d}/b/${f}`)), `${f} differs between runs`);
  }
  rmSync(d, { recursive: true });
});
