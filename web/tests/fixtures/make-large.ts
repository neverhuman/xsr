// Generates tests/fixtures/leaderboard_large40.json: a hand-specified synthetic roster (40 entries)
// that spans 0.05x - 410x real time, CPU and GPU classes, 16-48 kHz, rows with missing speed,
// missing TTFA, pending rows without a CI, a legacy v5 XSR row (must never be drawn) and a row with
// measured energy. System names echo the real roster for label-length realism; EVERY NUMBER IS
// INVENTED. The file carries `synthetic_fixture: true` and the figures watermark it.
//   node tests/fixtures/make-large.ts
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

type J = Record<string, any>;
const dir = fileURLToPath(new URL(".", import.meta.url));
const base: J = JSON.parse(readFileSync(`${dir}leaderboard_ranked13.json`, "utf8"));
const tmpl: J = base.entries.find((e: J) => e.engine_id === "xsr_v6_0_0_int8");
const W: Record<string, number> = base.formula_weights;
const TERMS = Object.keys(W);

// seeded LCG: the fixture is a pure function of this file
let seed = 20260601;
const rnd = (): number => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);

interface Spec {
  id: string; name: string; cat: string; hw: string; host: string; sr: number;
  rtfx: number | null; score: number | null; compute?: number; lead?: number;
  status?: "ranked" | "pending"; noCi?: boolean; measuredJ?: number; params?: number;
}
const CPU = "AMD EPYC 7B12 (1 pinned core)";
const S = (id: string, name: string, sr: number, rtfx: number | null, score: number | null, extra: Partial<Spec> = {}): Spec =>
  ({ id, name, cat: "oss_cpu", hw: "cpu_1core", host: CPU, sr, rtfx, score, ...extra });
const G = (id: string, name: string, sr: number, rtfx: number, score: number, hw = "gpu_cuda", host = "NVIDIA A10G"): Spec =>
  ({ id, name, cat: "oss_gpu", hw, host, sr, rtfx, score, compute: 180 + Math.round(rnd() * 400), lead: 40 });

const specs: Spec[] = [
  { id: "real_human_jenny_l0_48k", name: "Real Human Jenny Studio L0 (48 kHz)", cat: "real_human", hw: "ground_truth", host: "Human Studio", sr: 48000, rtfx: null, score: 0.0069 },
  { id: "real_human_librittsr_24k", name: "Real Human LibriTTS-R dev-clean (24 kHz)", cat: "real_human", hw: "ground_truth", host: "Human", sr: 24000, rtfx: null, score: 0.0483 },
  { id: "real_human_hifitts_44k", name: "Real Human HiFi-TTS test-clean (44.1 kHz)", cat: "real_human", hw: "ground_truth", host: "Human", sr: 44100, rtfx: null, score: 0.0747 },
  { id: "xsr_v6_0_0_int8", name: "XSR v6.0.0 (INT8, 1 core)", cat: "xsr", hw: "cpu_1core", host: CPU, sr: 48000, rtfx: 74.8, score: 0.1015, compute: 9.8, lead: 51, params: 45.6, measuredJ: 0.0412 },
  { id: "xsr_v6_0_0_tracka_int8", name: "XSR v6.0.0 Track A (INT8, 1 core)", cat: "xsr", hw: "cpu_1core", host: CPU, sr: 48000, rtfx: 18.8, score: 0.0884, lead: 51, params: 45.6 },
  S("piper_vits", "Piper VITS lessac-medium (ONNX)", 22050, 58, 0.312, { compute: 292, lead: 63 }),
  S("piper_amy_medium", "Piper VITS amy-medium (ONNX)", 22050, 49, 0.291, { compute: 301, lead: 58 }),
  S("piper_ryan_high", "Piper VITS ryan-high (ONNX)", 22050, 11.2, 0.268, { compute: 480, lead: 61 }),
  S("kokoro_82m", "Kokoro-82M (INT8 ONNX CPU)", 24000, 4.67, 0.164, { compute: 1255, lead: 41 }),
  S("kokoro_v1_sherpa", "Kokoro v1 (Sherpa-ONNX, 24 kHz)", 24000, 3.4, 0.171, { compute: 1390, lead: 40 }),
  S("vits_ljs_sherpa", "VITS LJSpeech (Sherpa-ONNX)", 22050, 61, 0.351),
  S("vits_vctk_sherpa", "VITS VCTK (Sherpa-ONNX)", 22050, 55, 0.383),
  S("matcha_vocos", "Matcha-TTS + Vocos", 22050, 38, 0.218, { compute: 210, lead: 55 }),
  S("silero_v3", "Silero v3 en", 24000, 120, 0.62, { compute: 95, lead: 70 }),
  S("kitten_nano", "KittenTTS nano 15M", 24000, 150, 0.548, { compute: 66, lead: 48 }),
  S("supertonic_3", "Supertonic 3", 44100, 95, 0.192, { compute: 140, lead: 44 }),
  S("pocket_tts", "Pocket-TTS 100M", 24000, 7.9, 0.241, { compute: 410, lead: 52 }),
  S("mms_tts", "MMS-TTS eng (VITS)", 16000, 33, 0.462, { compute: 230, lead: 80 }),
  S("speecht5", "SpeechT5 + HiFi-GAN", 16000, 1.4, 0.521, { compute: 2100, lead: 90 }),
  S("parler_mini_v1", "Parler-TTS mini v1", 44100, 0.21, 0.274, { compute: 9800, lead: 120 }),
  S("bark_small", "Bark small", 24000, 0.05, 0.94, { compute: 21000, lead: 150 }),
  S("f5_tts", "F5-TTS base", 24000, 0.12, 0.213, { compute: 7400, lead: 60 }),
  S("melotts", "MeloTTS English", 44100, 6.2, 0.331, { compute: 520, lead: 45 }),
  S("coqui_vits_ljs", "Coqui VITS LJSpeech", 22050, 29, 0.41),
  S("nano_edge_v23", "NanoEdge v2.3", 16000, 300, 0.78, { compute: 18, lead: 35 }),
  S("phonon_31m", "Phonon 31M", 32000, 44, 0.262, { compute: 150, lead: 47 }),
  S("pivo_1_4m", "Pivo 1.4M", 16000, 250, 1.05, { compute: 12, lead: 30 }),
  S("formant_dsp", "Formant DSP (rule-based)", 16000, 410, 1.31, { compute: 4, lead: 20 }),
  S("orpheus_nospeed", "Orpheus 3B (no speed run)", 24000, null, 0.231),
  G("kokoro_82m_gpu", "Kokoro-82M (GPU)", 24000, 62, 0.158),
  G("soprano_1_1_gpu", "Soprano 1.1 (GPU)", 32000, 410, 0.149),
  G("qwen3_tts_06b_mlx", "Qwen3-TTS 0.6B (MLX)", 24000, 2.1, 0.121, "gpu_metal", "Apple M4 Max GPU"),
  G("f5_tts_gpu", "F5-TTS base (GPU)", 24000, 9, 0.205),
  G("parler_gpu", "Parler-TTS mini (GPU)", 44100, 0.9, 0.262),
  G("bark_gpu", "Bark large (GPU)", 24000, 0.08, 0.91, "gpu_cuda", "NVIDIA RTX 4090"),
  // legacy XSR: scored under /v3 but must never be drawn
  { id: "xsr_v5_0_0_int8", name: "XSR v5.0.0 (INT8, 1 core)", cat: "xsr", hw: "cpu_1core", host: CPU, sr: 48000, rtfx: 72, score: 0.13, compute: 9.8, lead: 51 },
  { id: "xsr_v4_0_0", name: "XSR v4.0.0 (FP32)", cat: "xsr", hw: "cpu_1core", host: CPU, sr: 48000, rtfx: 31, score: 0.34, compute: 30, lead: 51 },
  // pending
  S("chatterbox_pending", "Chatterbox (pending rescore)", 24000, 0.4, null, { status: "pending" }),
  S("openvoice_pending", "OpenVoice v2 (pending, no CI)", 22050, 12, null, { status: "pending", noCi: true }),
  { id: "xsr_v3_0_0", name: "XSR v3.0.0 (pending)", cat: "xsr", hw: "cpu_1core", host: CPU, sr: 48000, rtfx: 45.1, score: null, status: "pending" },
];

function econ(hw: string, host: string, rtfx: number | null): J | null {
  if (hw === "ground_truth" || rtfx === null) return null;
  const h = host.toLowerCase();
  let w = 10, inst = "AWS c7i.large (1 x86 vCPU)", usd = 0.0445;
  if (hw === "gpu_cuda") { w = h.includes("4090") ? 190 : 210; inst = "AWS g5.xlarge (1 GPU)"; usd = 1.006; }
  else if (hw === "gpu_metal") { w = 28; inst = "Apple Silicon Metal GPU"; usd = 0.65; }
  const base = { economics_method: "modelled_assumed_platform_tdp_w", active_power_profile_w: w, cloud_instance_type: inst, cloud_hourly_usd: usd };
  if (rtfx < 0.1) {
    return { ...base, active_duty_pct: null, continuous_1x_rt_power_mw: null, energy_mj_per_audio_sec: null, est_70wh_battery_hours: null,
      cost_usd_per_1m_chars: null, cost_usd_per_1000_audio_hrs: null,
      economics_note: `Excluded (RT-6): rtfx_med=${rtfx.toFixed(3)} < 0.1 (non-real-time; 1x RT duty extrapolation invalid)` };
  }
  const mw = (w * 1000) / rtfx;
  return { ...base, active_duty_pct: +(100 / rtfx).toFixed(3), continuous_1x_rt_power_mw: +mw.toFixed(2), energy_mj_per_audio_sec: +mw.toFixed(2),
    est_70wh_battery_hours: hw === "gpu_cuda" ? null : +(70000 / mw).toFixed(1),
    cost_usd_per_1m_chars: +((17.5439 / rtfx) * usd).toFixed(4), cost_usd_per_1000_audio_hrs: +((1000 / rtfx) * usd).toFixed(2), economics_note: null };
}

const r4 = (x: number): number => Math.round(x * 1e4) / 1e4;
const entries: J[] = specs.map((s) => {
  const e: J = JSON.parse(JSON.stringify(tmpl));
  e.engine_id = s.id;
  e.display_name = s.name;
  e.category = s.cat;
  e.architecture.params_m = s.params ?? null;
  e.audio_format.native_sr_hz = s.sr;
  e.audio_format.archive_sr_hz = s.sr;
  const p = e.performance;
  p.hardware_class = s.hw; p.host_device = s.host;
  p.rtfx_med = s.rtfx; p.threads = s.hw === "cpu_1core" ? 1 : null;
  p.compute_ttfa_ms = s.compute ?? null;
  p.lead_silence_ms_med = s.lead ?? null;
  p.audible_ttfa_ms = s.compute !== undefined && s.lead !== undefined ? +(s.compute + s.lead).toFixed(2) : s.lead !== undefined && s.id.startsWith("xsr_v6_0_0_tracka") ? 71.5 : null;
  p.ttfb_ms_med = null; p.true_ttfa_ms_med = null;
  if (s.measuredJ !== undefined) { p.energy_j_per_audio_s = s.measuredJ; p.energy_method = "measured_rapl_package_delta"; }
  const sl = e.v6_super_loss;
  const ranked = (s.status ?? "ranked") === "ranked";
  e.provenance.scoring_mode = ranked ? "waveform_measured" : "v5_migrated_pending_wav_rescore";
  e.provenance.notes = ranked ? "Synthetic fixture row." : "Pending 5-node fleet rescore (synthetic fixture).";
  if (ranked && s.score !== null) {
    const u = TERMS.map((t) => (s.cat === "real_human" ? rnd() * rnd() : 0.15 + rnd()) * W[t]!);
    const k = s.score / u.reduce((a, b) => a + b, 0);
    const tb: J = {};
    TERMS.forEach((t, i) => (tb[t] = r4(u[i]! * k)));
    sl.composite_score = s.score;
    const rel = 0.05 + rnd() * 0.05;
    sl.composite_ci95 = [r4(s.score * (1 - rel)), r4(s.score * (1 + rel))];
    const ho = (tb.term_tile + tb.term_utmos + tb.term_wer) / 0.38;
    sl.heldout_composite_score = r4(ho);
    sl.heldout_ci95 = [r4(ho * 0.9), r4(ho * 1.1)];
    sl.term_breakdown = tb;
  } else {
    sl.formula_version = "xsr.hpl_v6_superloss/v2";
    sl.formula_version_sha256 = "a6197d19ef238a59cd0e8ad5881e53b83268f0513442f8c730aa33c027408b2e";
    sl.composite_score = null; sl.composite_ci95 = null; sl.heldout_composite_score = null; sl.heldout_ci95 = null; sl.term_breakdown = null;
  }
  e.rank_status = ranked ? "ranked" : "pending_rescore";
  e.economics = econ(s.hw, s.host, s.rtfx);
  e.perceptual.utmos22_mean = ranked ? +(4.6 - (s.score ?? 0) * 1.5).toFixed(2) : null;
  e.perceptual.wer_pct = ranked ? +(1.2 + (s.score ?? 0) * 6).toFixed(2) : null;
  return e;
});

const order = (e: J): number => (e.rank_status === "ranked" ? (e.category === "real_human" ? 0 : 1) : 2);
entries.sort((a, b) => order(a) - order(b) || (a.v6_super_loss.composite_score ?? 0) - (b.v6_super_loss.composite_score ?? 0) || a.engine_id.localeCompare(b.engine_id));
const out = {
  synthetic_fixture: true,
  schema_version: base.schema_version,
  compiled_utc: "2026-12-09T00:00:00Z",
  n_entries: entries.length,
  n_ranked: entries.filter((e) => e.rank_status === "ranked").length,
  n_pending_rescore: entries.filter((e) => e.rank_status !== "ranked").length,
  n_real_human: 3,
  n_waveform_measured: entries.filter((e) => e.rank_status === "ranked").length,
  formula_version: base.formula_version,
  formula_version_sha256: base.formula_version_sha256,
  pinned_wer_judge: base.pinned_wer_judge,
  pinned_utmos_judge: base.pinned_utmos_judge,
  formula_weights: base.formula_weights,
  economics_model: base.economics_model,
  entries,
};
writeFileSync(`${dir}leaderboard_large40.json`, JSON.stringify(out, null, 1) + "\n");
console.log(`wrote ${entries.length} entries (${out.n_ranked} ranked)`);
