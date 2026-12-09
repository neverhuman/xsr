# `python/xsr` — Deep Learning Training & SafeTensors Export Only

This package is **strictly for PyTorch deep learning training, differentiable losses, QAT, offline evaluation, and exporting `.safetensors` weights** (`python3 -m xsr.export`).

**All TTS inference runs in 100% Pure Rust (`crates/`) loading `.safetensors` bundles directly** via our zero-unsafe Rust SafeTensors reader (`crates/xsr-core/src/safetensors.rs`) — with **zero Python, PyTorch, ONNX Runtime, or C/C++ FFI dependencies**:

```bash
cargo build --release -p xsr-cli
./target/release/xsr --version
./target/release/xsr verify --model models/xsr-v5.0.0-jenny-48k
./target/release/xsr stream --model models/xsr-v5.0.0-jenny-48k --voice jenny --seed 42 \
  --text "All inference runs in Pure Rust using SafeTensors." -o out.wav
```
