# Public installation verification — 2026-12-25

GitHub visibility was verified as public. The repository was freshly cloned over HTTPS with Git's global/system configuration disabled, credential helper disabled and terminal prompts disabled. No user credentials, model weights, annotation data or GPU were used.

- Verified code commit: `326fdce5b6bb4d7db5e7a97ad200b572f4318975`.
- Linux/Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, setuptools 84.2.1. PyTorch is not installed.
- `python -m unittest discover -s tests -q`: 41 discovered, 40 passed, one optional PyTorch case skipped. The initial clean CPU clone exposed two unnecessary optional imports; the adapter now imports PIL/PyTorch only when actually extracting tiles and the pure NumPy ranking probe no longer imports an unused function from a GPU script. This is an engineering portability fix, not a benchmark method change.
- `python -m visual_debias.tile_demo`: synthetic exact retrieval 0.56316→1.0; 380 queries. Synthetic sanity check only.
- `python -m pip wheel --no-deps --no-build-isolation --no-cache-dir ... .`: successful; 31,250 bytes; wheel from final fresh clone SHA256 `fd58a3fb3859eb1773053aba70f6bad084b42334506caa98a89577f7444e1c0d`. The wheel contains the complete LICENSE and metadata `License-Expression: Apache-2.0`. The project now requires setuptools>=77 to use modern SPDX metadata.
- The same code/package configuration was installed into a separate target and both the installed synthetic demo and CLI help ran outside the repository. This is installation verification, not an external adopter or package-index release.

Earlier Windows/CUDA and real-data verification remain in the prior engineering report. No claim of new real-image performance is made by this update.
