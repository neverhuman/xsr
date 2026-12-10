import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { DEFAULT_STYLE, frameSvg, karaokeFrames, layout, parseTimings, posterSvg, schedule } from "../src/sample/karaoke.ts";
import { wavInfo } from "../src/sample/wav.ts";
import { webRoot } from "./helpers.ts";

// The shape `xsr speak --timestamps-json` writes.
const T = (words: [string, number, number][], ms = 2000, sr = 48000): object => ({
  text: words.map((w) => w[0]).join(" "),
  sample_rate: sr,
  duration_ms: ms,
  lead_silence_ms: 0,
  words: words.map(([word, s, e]) => ({ word, start_ms: s, end_ms: e })),
});
const good = T([["Hello", 100, 500], ["there,", 520, 900], ["friend?", 1100, 1700]]);

test("parseTimings accepts ordered words inside the audio", () => {
  const t = parseTimings(JSON.stringify(good));
  assert.equal(t.words.length, 3);
  assert.equal(t.audioMs, 2000);
});

test("parseTimings fails closed on bad input", () => {
  const bad: [object, RegExp][] = [
    [{ ...good, duration_ms: undefined }, /duration_ms/],
    [T([]), /non-empty/],
    [T([["a", 100, 90]]), /before it starts/],
    [T([["a", 500, 600], ["b", 400, 800]]), /before the previous word/],
    [T([["a", 100, 2100]]), /after the audio/],
    [T([["  ", 100, 200]]), /no text/],
  ];
  for (const [j, re] of bad) assert.throws(() => parseTimings(j), re);
});

test("parseTimings clips an overlap and keeps a zero-length word unlit", () => {
  const t = parseTimings(T([["a", 100, 600], ["b", 500, 800], ["c", 800, 800], ["d", 800, 1000]]));
  assert.equal(t.words[1]?.startMs, 600, "b clipped to start where a ends");
  const lit = schedule(t).filter((s) => s.active >= 0 && s.active < 4).map((s) => s.active);
  assert.deepEqual(lit, [0, 1, 3], "zero-length c is never lit");
});

test("schedule covers the audio exactly, lights every word once, and keeps a word lit through its pause", () => {
  const t = parseTimings(good);
  const s = schedule(t);
  assert.equal(s[0]?.startMs, 0);
  assert.equal(s[0]?.active, -1, "nothing lit before the first word");
  for (let i = 1; i < s.length; i++) assert.equal(s[i]?.startMs, s[i - 1]?.endMs, "contiguous");
  assert.equal(s.at(-1)?.endMs, t.audioMs);
  assert.equal(s.at(-1)?.active, 3, "nothing lit after the last word");
  assert.deepEqual(s.filter((x) => x.active >= 0 && x.active < 3).map((x) => x.active), [0, 1, 2]);
  assert.equal(s.find((x) => x.active === 1)?.endMs, 1100, "'there,' stays lit until 'friend?' starts");
  const total = karaokeFrames(t).reduce((a, f) => a + f.durationS, 0);
  assert.ok(Math.abs(total - 2) < 1e-9, `frame durations sum to the audio length (${total})`);
});

test("frames are deterministic, light exactly one word, and escape text", () => {
  const t = parseTimings(T([["Fish", 0, 300], ["&", 300, 500], ["<chips>", 500, 900]], 1000));
  const a = frameSvg(t, 1, 0.3);
  assert.equal(a, frameSvg(t, 1, 0.3));
  assert.equal((a.match(/fill="#ff3d00"/g) ?? []).length, 2, "one highlight box and the progress bar");
  assert.ok(a.includes("&amp;") && a.includes("&lt;chips&gt;"));
  assert.ok(!a.includes("<chips>"));
  assert.ok(posterSvg(t).includes("Play the 1 s sample"));
});

test("layout wraps inside the margins and refuses a transcript that cannot fit", () => {
  const words = "Meet Kestrel, a speech engine written in Rust. It read this sentence twenty-seven times faster than real time, on one CPU core. Can you hear the difference?"
    .split(" ")
    .map((text, i) => ({ text, startMs: i * 100, endMs: i * 100 + 90 }));
  const pos = layout(words, DEFAULT_STYLE);
  const margin = DEFAULT_STYLE.width * 0.08;
  for (const p of pos) assert.ok(p.x >= margin - 1 && p.x + p.w <= DEFAULT_STYLE.width - margin + 1, `word inside margins at x=${p.x}`);
  const lines = new Set(pos.map((p) => p.y)).size;
  assert.ok(lines >= 3 && lines <= 5, `${lines} lines`);
  const long = Array.from({ length: 120 }, (_, i) => ({ text: "word", startMs: i, endMs: i + 1 }));
  assert.throws(() => layout(long, DEFAULT_STYLE), /shorten it/);
});

function wav(seconds: number, sr = 48000, dataSize?: number): Buffer {
  const n = Math.round(seconds * sr);
  const b = Buffer.alloc(44 + n * 2);
  b.write("RIFF", 0);
  b.writeUInt32LE(36 + n * 2, 4);
  b.write("WAVEfmt ", 8);
  b.writeUInt32LE(16, 16);
  b.writeUInt16LE(1, 20);
  b.writeUInt16LE(1, 22);
  b.writeUInt32LE(sr, 24);
  b.writeUInt32LE(sr * 2, 28);
  b.writeUInt16LE(2, 32);
  b.writeUInt16LE(16, 34);
  b.write("data", 36);
  b.writeUInt32LE(dataSize ?? n * 2, 40);
  for (let i = 0; i < n; i++) b.writeInt16LE(Math.round(8000 * Math.sin((2 * Math.PI * 220 * i) / sr)), 44 + 2 * i);
  return b;
}

test("wavInfo reads rate and length, including a streaming header with an unset data size", () => {
  assert.deepEqual(wavInfo(wav(0.5)), { sampleRate: 48000, channels: 1, bitsPerSample: 16, frames: 24000 });
  assert.equal(wavInfo(wav(0.5, 48000, 0xffffffff)).frames, 24000);
  assert.throws(() => wavInfo(Buffer.from("not a wav file at all")), /RIFF/);
});

const haveTools = ["ffmpeg", "ffprobe", "rsvg-convert"].every((c) => spawnSync(c, ["-version"]).status === 0 || spawnSync(c, ["--version"]).status === 0);

test("CLI renders an H.264 + AAC MP4 as long as the audio, a poster and the timings copy", { skip: !haveTools && "ffmpeg/rsvg-convert not installed" }, () => {
  mkdirSync(`${webRoot}.tmp-test`, { recursive: true });
  const d = mkdtempSync(join(`${webRoot}.tmp-test`, "s-"));
  try {
    writeFileSync(`${d}/a.wav`, wav(2));
    writeFileSync(`${d}/a.json`, JSON.stringify(good));
    const r = spawnSync(process.execPath, [`${webRoot}src/sample.ts`, "render", "--wav", `${d}/a.wav`, "--timings", `${d}/a.json`, "--out-dir", d, "--name", "s"], { encoding: "utf8" });
    assert.equal(r.status, 0, r.stderr);
    for (const f of ["s.mp4", "s.png", "s.timings.json"]) assert.ok(existsSync(`${d}/${f}`), f);
    assert.ok(!existsSync(`${d}/.s-frames`), "frame scratch removed");
    const p = spawnSync("ffprobe", ["-v", "error", "-show_entries", "stream=codec_name:format=duration", "-of", "json", `${d}/s.mp4`], { encoding: "utf8" });
    const j = JSON.parse(p.stdout);
    assert.deepEqual(j.streams.map((s: { codec_name: string }) => s.codec_name).sort(), ["aac", "h264"]);
    assert.ok(Math.abs(Number(j.format.duration) - 2) < 0.06, `duration ${j.format.duration}`);

    writeFileSync(`${d}/short.json`, JSON.stringify(T([["Hello", 100, 500]], 1000)));
    const bad = spawnSync(process.execPath, [`${webRoot}src/sample.ts`, "render", "--wav", `${d}/a.wav`, "--timings", `${d}/short.json`, "--out-dir", `${d}/o`], { encoding: "utf8" });
    assert.equal(bad.status, 2);
    assert.match(bad.stderr, /WAV lasts 2000.0 ms, timings say 1000.0 ms/);
  } finally {
    rmSync(d, { recursive: true, force: true });
  }
});
