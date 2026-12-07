"""Feature and synthesis geometry shared by training, preparation and export."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AudioProfile:
    sample_rate: int
    hop_samples: int
    analysis_window: int
    synthesis_window: int
    fft_size: int
    n_mels: int
    periodic_hann: bool

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_samples

    @property
    def pack_rate(self) -> float:
        return self.frame_rate / 4

    def num_frames(self, samples: int) -> int:
        return max(0, 1 + (samples - self.analysis_window) // self.hop_samples)

    def samples_for_frames(self, frames: int) -> int:
        return self.analysis_window + (frames - 1) * self.hop_samples if frames > 0 else 0

    def frame_at_ms(self, ms: int) -> int:
        step = self.hop_samples * 1000
        return (ms * self.sample_rate + step // 2) // step


LEGACY = AudioProfile(16_000, 160, 400, 400, 512, 80, False)
NATIVE_V2 = AudioProfile(24_000, 256, 1024, 1024, 1024, 100, True)
V2_24K = AudioProfile(24_000, 240, 960, 960, 1024, 100, True)
V2_48K = AudioProfile(48_000, 480, 1920, 1920, 2048, 128, True)
AUDIO_PROFILES = {
    "v1": LEGACY,
    "v2": NATIVE_V2,
    "v2_24k": V2_24K,
    "v2_48k": V2_48K,
}
