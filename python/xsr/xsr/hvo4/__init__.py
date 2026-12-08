"""HVO-4: the parts of the v4 objective that judge free-running and long-form output.

See `tips/quality/v4/` (H §5, H1 §5). Modules:
  * `dhnd`  - human-norm distance (differentiable and exact share one definition)
  * `bank`  - human reference bank (per-descriptor, per-context samples and noise floors)
"""
