// node src/listening.ts kit  --a DIR --b DIR [--label-a NAME] [--label-b NAME] [--out FILE]
// node src/listening.ts score answers1.json answers2.json ...
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, relative, resolve, dirname } from "node:path";
import { renderListeningPage } from "./listening/kit.ts";
import { formatReport, score } from "./listening/score.ts";
import type { AnswerFile } from "./listening/score.ts";

const argv = process.argv.slice(2);
const opt = (n: string): string | undefined => {
  const i = argv.indexOf(`--${n}`);
  return i >= 0 ? argv[i + 1] : undefined;
};
const wavs = (d: string): string[] => readdirSync(d).filter((f) => f.toLowerCase().endsWith(".wav")).sort();

try {
  if (argv[0] === "kit") {
    const a = opt("a");
    const b = opt("b");
    if (!a || !b) throw new Error("--a and --b (directories of WAVs) are required");
    const wa = wavs(a);
    const wb = wavs(b);
    const missing = [...wa.filter((f) => !wb.includes(f)).map((f) => `only in A: ${f}`), ...wb.filter((f) => !wa.includes(f)).map((f) => `only in B: ${f}`)];
    if (missing.length > 0 || wa.length === 0) throw new Error(`directories must hold the same non-empty set of WAV names; ${missing.join(", ")}`);
    const out = resolve(opt("out") ?? "listening.html");
    const rel = (d: string): string => relative(dirname(out), resolve(d)) || ".";
    writeFileSync(out, renderListeningPage({ title: "Blind listening test", dirA: rel(a), dirB: rel(b), labelA: opt("label-a") ?? basename(resolve(a)), labelB: opt("label-b") ?? basename(resolve(b)), pairs: wa }));
    console.log(`wrote ${out} (${wa.length} pairs)`);
  } else if (argv[0] === "score") {
    const files = argv.slice(1).map((p) => JSON.parse(readFileSync(p, "utf8")) as AnswerFile);
    console.log(formatReport(score(files)));
  } else throw new Error("usage: listening.ts kit --a DIR --b DIR [--out FILE] | listening.ts score FILE...");
} catch (e) {
  console.error(`error: ${(e as Error).message}`);
  process.exit(2);
}
