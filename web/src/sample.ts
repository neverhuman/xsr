// node src/sample.ts render --wav F --timings F --out-dir D [--name kestrel] [--header TEXT] [--width 1280 --height 720]
//   Writes <out-dir>/<name>.mp4 (H.264 + AAC, the WAV's audio with each word lit while it is spoken)
//   and <out-dir>/<name>.png (poster), and copies the timings to <out-dir>/<name>.timings.json.
//   The timings are the JSON written by `xsr speak --timestamps-json` (sample_rate, duration_ms, words[{word,start_ms,end_ms}]).
// Needs rsvg-convert and ffmpeg (libx264, aac) on PATH. Fails closed (exit 2) on any mismatch.
import { spawnSync } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { FailClosedError } from "./loader.ts";
import { DEFAULT_STYLE, karaokeFrames, parseTimings, posterSvg } from "./sample/karaoke.ts";
import type { KaraokeStyle } from "./sample/karaoke.ts";
import { wavInfo } from "./sample/wav.ts";

const argv = process.argv.slice(2);
const opt = (n: string): string | undefined => {
  const i = argv.indexOf(`--${n}`);
  return i >= 0 ? argv[i + 1] : undefined;
};

function run(cmd: string, args: readonly string[]): string {
  const r = spawnSync(cmd, args, { env: { ...process.env, SOURCE_DATE_EPOCH: "0" }, encoding: "utf8" });
  if (r.error || r.status !== 0) throw new FailClosedError(cmd, `${cmd} ${args.join(" ")} failed: ${r.error?.message ?? r.stderr.slice(-800)}`);
  return r.stdout;
}

function render(): void {
  const wav = opt("wav");
  const timingsPath = opt("timings");
  const outDir = opt("out-dir");
  if (!wav || !timingsPath || !outDir) throw new FailClosedError("usage", "render needs --wav, --timings and --out-dir");
  const name = opt("name") ?? "sample";
  const t = parseTimings(readFileSync(resolve(timingsPath), "utf8"));
  const info = wavInfo(readFileSync(resolve(wav)));
  if (info.sampleRate !== t.sampleRate) throw new FailClosedError("wav", `WAV is ${info.sampleRate} Hz, timings say ${t.sampleRate} Hz`);
  const wavMs = (info.frames / info.sampleRate) * 1000;
  if (Math.abs(wavMs - t.audioMs) > 25) throw new FailClosedError("wav", `WAV lasts ${wavMs.toFixed(1)} ms, timings say ${t.audioMs.toFixed(1)} ms`);

  const st: KaraokeStyle = {
    ...DEFAULT_STYLE,
    width: Number(opt("width") ?? DEFAULT_STYLE.width),
    height: Number(opt("height") ?? DEFAULT_STYLE.height),
    header: opt("header") ?? "",
  };
  const frames = karaokeFrames(t, st);
  const out = resolve(outDir);
  const work = `${out}/.${name}-frames`;
  rmSync(work, { recursive: true, force: true });
  mkdirSync(work, { recursive: true });
  try {
    const list: string[] = ["ffconcat version 1.0"];
    frames.forEach((f, i) => {
      const stem = `${work}/f${String(i).padStart(4, "0")}`;
      writeFileSync(`${stem}.svg`, f.svg);
      run("rsvg-convert", ["-f", "png", "-w", String(st.width), "-h", String(st.height), "-o", `${stem}.png`, `${stem}.svg`]);
      list.push(`file '${stem}.png'`, `duration ${f.durationS.toFixed(6)}`);
    });
    // The concat demuxer ignores the last entry's duration unless the file is listed once more.
    list.push(`file '${work}/f${String(frames.length - 1).padStart(4, "0")}.png'`);
    writeFileSync(`${work}/list.ffconcat`, `${list.join("\n")}\n`);
    const mp4 = `${out}/${name}.mp4`;
    run("ffmpeg", [
      "-hide_banner", "-loglevel", "error", "-y",
      "-f", "concat", "-safe", "0", "-i", `${work}/list.ffconcat`,
      "-i", resolve(wav),
      "-map", "0:v", "-map", "1:a",
      "-c:v", "libx264", "-preset", "slow", "-tune", "stillimage", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30", "-threads", "1",
      "-c:a", "aac", "-b:a", "192k",
      "-shortest", "-movflags", "+faststart", "-map_metadata", "-1",
      "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
      mp4,
    ]);
    const probe = JSON.parse(run("ffprobe", ["-v", "error", "-show_entries", "stream=codec_name,codec_type:format=duration", "-of", "json", mp4]));
    const codecs = (probe.streams as { codec_name: string }[]).map((s) => s.codec_name).sort().join(",");
    if (codecs !== "aac,h264") throw new FailClosedError("mp4", `expected one H.264 and one AAC stream, got ${codecs}`);
    const durMs = Number(probe.format?.duration) * 1000;
    if (!(Math.abs(durMs - t.audioMs) <= 60)) throw new FailClosedError("mp4", `MP4 lasts ${durMs.toFixed(0)} ms, audio ${t.audioMs.toFixed(0)} ms`);
    writeFileSync(`${work}/poster.svg`, posterSvg(t, st));
    run("rsvg-convert", ["-f", "png", "-w", String(st.width), "-h", String(st.height), "-o", `${out}/${name}.png`, `${work}/poster.svg`]);
    copyFileSync(resolve(timingsPath), `${out}/${name}.timings.json`);
    console.log(`wrote ${mp4} (${frames.length} frames, ${(durMs / 1000).toFixed(2)} s), ${out}/${name}.png and ${name}.timings.json`);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

try {
  if (argv[0] === "render") render();
  else throw new FailClosedError("usage", "usage: node src/sample.ts render --wav F --timings F --out-dir D [--name N] [--header TEXT]");
} catch (err) {
  if (err instanceof FailClosedError || err instanceof SyntaxError) {
    console.error(`error: ${err.message}`);
    process.exit(2);
  }
  throw err;
}
