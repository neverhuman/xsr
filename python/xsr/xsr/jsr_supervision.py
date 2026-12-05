"""Frozen 25 Hz JSR encoder targets used by the training process."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class JsrEncoderTargets:
    def __init__(self, index: str, values: str, width: int, first_frame_s: float):
        self.width = width
        self.first_frame_s = first_frame_s
        self.storage = np.memmap(values, dtype="<i2", mode="r")
        self.index = {}
        for line in Path(index).read_text().splitlines():
            uid, offset, frames = line.split("\t")
            offset, frames = int(offset), int(frames)
            if (uid in self.index or offset < 0 or frames <= 0
                    or (offset + frames) * width > len(self.storage)):
                raise ValueError(f"Invalid JSR target extent: {uid}")
            self.index[uid] = offset, frames

    def loss(self, projected, uids, mel_lengths, profile):
        """Interpolate JSR targets at XSR pack centers, masking unsupported edges."""
        target = np.zeros(projected.shape, dtype=np.float32)
        valid = np.zeros(projected.shape[:2], dtype=bool)
        for i, (uid, mel_frames) in enumerate(zip(uids, mel_lengths.tolist(), strict=True)):
            extent = self.index.get(uid)
            if extent is None:
                continue
            offset, num_frames = extent
            packed = min((mel_frames + 3) // 4, projected.shape[1])
            last_frame = np.minimum(4 * np.arange(packed) + 3, mel_frames - 1)
            mel_center = (4 * np.arange(packed) + last_frame) / 2
            centers_s = (profile.analysis_window / 2 + mel_center * profile.hop_samples) / profile.sample_rate
            pos = (centers_s - self.first_frame_s) * 25
            in_range = (pos >= 0) & (pos <= num_frames - 1)
            base = np.floor(pos[in_range]).astype(np.int64)
            after = np.minimum(base + 1, num_frames - 1)
            blend = (pos[in_range] - base)[:, None]
            data = self.storage[offset * self.width:(offset + num_frames) * self.width].reshape(-1, self.width)
            target[i, :packed][in_range] = ((1 - blend) * data[base] + blend * data[after]) / 1024
            valid[i, :packed] = in_range
        target = torch.from_numpy(target).to(projected.device)
        valid = torch.from_numpy(valid).to(projected.device)
        distance = 1 - F.cosine_similarity(projected.float(), target, dim=-1)
        return (distance * valid).sum() / valid.sum().clamp_min(1)
