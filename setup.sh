#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$#" -gt 0 ]; then
  "${PYTHON:-python3}" library_config.py "$@"
else
  "${PYTHON:-python3}" library_config.py --initial
fi
"${PYTHON:-python3}" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p model
base=https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main
curl --retry 3 -fL "$base/tokenizer.json" -o model/tokenizer.json.part
curl --retry 3 -fL "$base/onnx/model_quantized.onnx" -o model/model.onnx.part
mv model/tokenizer.json.part model/tokenizer.json
mv model/model.onnx.part model/model.onnx
.venv/bin/python -c 'from pathlib import Path; from encoder import MiniLM; print(MiniLM(Path("model")).encode("local search").shape)'
