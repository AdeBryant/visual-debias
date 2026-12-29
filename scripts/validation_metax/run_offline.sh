#!/usr/bin/env bash
set -u
set -o pipefail
cd "$(dirname "$0")"
mkdir -p results localdeps
{
  date -u
  uname -srmo
  command -v python
  mx-smi
  python - <<'PY'
import sys,torch,numpy
print("Python",sys.version)
print("Torch",torch.__version__)
print("NumPy",numpy.__version__)
print("CUDA API available",torch.cuda.is_available())
print("CUDA API attribute",torch.version.cuda)
if torch.cuda.is_available():
    print("Device",torch.cuda.get_device_name(0))
    print("Memory",torch.cuda.get_device_properties(0).total_memory)
PY
} 2>&1 | tee results/environment.txt
set -e
python -m pip install --no-deps --target "$PWD/localdeps" ./visual_debias-0.6.0rc1-py3-none-any.whl
export PYTHONPATH="$PWD/localdeps${PYTHONPATH:+:$PYTHONPATH}"
python hardware_smoke.py --device cuda --output results/hardware-check.json | tee results/smoke.log
python benchmark_metax.py --output results/benchmark.json | tee results/benchmark.log
python - <<'PY'
import zipfile,pathlib
with zipfile.ZipFile("metax-results.zip","w",zipfile.ZIP_DEFLATED) as z:
    for f in pathlib.Path("results").glob("*"):
        if f.is_file(): z.write(f,f.name)
PY
echo "Done: $PWD/metax-results.zip"
