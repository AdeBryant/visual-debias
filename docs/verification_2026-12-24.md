# Initial verification (2026-12-24)

- Environment: CPython 3.12, NumPy; CPU only. PyTorch and CUDA unavailable.
- `python -m unittest discover -s tests -v`: 9 passed.
- `python -m compileall -q visual_debias scripts tests`: passed.
- `PYTHONPATH=. python scripts/pilot_spair.py --help`: passed.
- `python -m visual_debias.demo`: completed. Eight deliberately constructed queries; top-1 0/8 -> 8/8 and position traps 8/8 -> 0/8, top-five remained 8/8. This is a deterministic engineered example, not evidence about DINOv3.
- Tested validation-only manifest and coordinate conversion on an artificial data fixture. No actual SPair files, model weight, GPU inference, novelty test or independent geometry comparison have been run.
