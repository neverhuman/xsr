import glob, os, sys
import numpy as np, soundfile as sf
sys.path.insert(0, sys.argv[1])
from voc_harmonicity_diag import frames
for ref_dir, test_dir in [(sys.argv[2], sys.argv[3]), (sys.argv[4], sys.argv[5])]:
    out = {"ref": [], "test": []}
    for ref in sorted(glob.glob(os.path.join(ref_dir, "*.wav"))):
        for tag, path in (("ref", ref), ("test", os.path.join(test_dir, os.path.basename(ref)))):
            x, sr = sf.read(path, dtype="float64")
            e = 10 * np.log10(frames(x).sum(axis=1) + 1e-20)
            rel = e - e.max()
            q = rel < -50
            out[tag].append((q.mean(), np.median(rel[q]) if q.any() else np.nan, (rel < -80).mean(), np.percentile(rel, 5),
                             (np.abs(x) < 1/32768).mean()))
    print(os.path.basename(os.path.dirname(ref_dir)), "clips", len(out["ref"]))
    for tag in ("ref", "test"):
        a = np.array(out[tag], dtype=float)
        print(f"  {tag:5s} frac_quiet(<-50dB) {np.nanmean(a[:,0]):.4f}  median_quiet_rel {np.nanmedian(a[:,1]):7.2f} dB  frac<-80dB {np.nanmean(a[:,2]):.4f}  p5_rel {np.nanmean(a[:,3]):7.2f} dB  frac_samples<1LSB {np.nanmean(a[:,4]):.4f}")
