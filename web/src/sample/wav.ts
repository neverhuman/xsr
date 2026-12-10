// Minimal RIFF/WAVE header reader: sample rate, channels and frame count. No audio decoding.
import { FailClosedError } from "../loader.ts";

export interface WavInfo {
  readonly sampleRate: number;
  readonly channels: number;
  readonly bitsPerSample: number;
  readonly frames: number;
}

export function wavInfo(buf: Uint8Array): WavInfo {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const tag = (o: number): string => String.fromCharCode(buf[o] ?? 0, buf[o + 1] ?? 0, buf[o + 2] ?? 0, buf[o + 3] ?? 0);
  if (buf.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new FailClosedError("wav", "not a RIFF/WAVE file");
  let off = 12;
  let fmt: { sampleRate: number; channels: number; bits: number } | null = null;
  while (off + 8 <= buf.byteLength) {
    const id = tag(off);
    const size = dv.getUint32(off + 4, true);
    if (id === "fmt ") {
      fmt = { channels: dv.getUint16(off + 10, true), sampleRate: dv.getUint32(off + 12, true), bits: dv.getUint16(off + 22, true) };
    } else if (id === "data") {
      if (!fmt) throw new FailClosedError("wav", "data chunk before fmt chunk");
      const bytesPerFrame = fmt.channels * (fmt.bits / 8);
      if (!(bytesPerFrame > 0)) throw new FailClosedError("wav", "bad fmt chunk");
      // Streaming writers may leave the size at 0 or 0xFFFFFFFF: fall back to the bytes actually present.
      const avail = buf.byteLength - (off + 8);
      const bytes = size === 0 || size === 0xffffffff || size > avail ? avail : size;
      return { sampleRate: fmt.sampleRate, channels: fmt.channels, bitsPerSample: fmt.bits, frames: Math.floor(bytes / bytesPerFrame) };
    }
    off += 8 + size + (size & 1);
  }
  throw new FailClosedError("wav", "no data chunk");
}
