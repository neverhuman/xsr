"""XSR training-only PyTorch stack & SafeTensors exporter.

All runtime TTS inference runs in 100% Pure Rust (`crates/`) using `.safetensors` bundles
with zero Python, PyTorch, or ONNX dependencies.
"""
from __future__ import annotations

__version__ = "5.0.0"
