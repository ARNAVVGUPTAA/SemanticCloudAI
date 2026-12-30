#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sc_model_dir=${SC_MODEL_DIR:-model}
sc_destination=dist/semantic-cloud
[ ! -e "$sc_destination" ] || { echo 'Move the existing dist/semantic-cloud package aside first.' >&2; exit 1; }
[ -f target/release/semantic-cloud ] && [ -f "$sc_model_dir/model.onnx" ] && [ -f "$sc_model_dir/tokenizer.json" ]
mkdir -p "$sc_destination/model"
cp target/release/semantic-cloud "$sc_destination/"
for sc_library in target/release/*onnxruntime*.so* target/release/*onnxruntime*.dylib; do
    [ ! -e "$sc_library" ] || cp -L "$sc_library" "$sc_destination/"
done
cp "$sc_model_dir/model.onnx" "$sc_model_dir/tokenizer.json" "$sc_destination/model/"
cp RUST.md "$sc_destination/README.md"
printf 'Package prepared in %s\n' "$sc_destination"
tar -czf dist/semantic-cloud.tar.gz -C dist semantic-cloud
