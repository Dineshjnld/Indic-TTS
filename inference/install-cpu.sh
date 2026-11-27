#!/usr/bin/env bash
# Install the raw checkpoint inference example into an isolated Linux CPU environment.
set -euo pipefail
env_dir=${1:-.venv-indic-tts}
if [ -e "$env_dir" ]; then
    echo "Choose a new environment directory: $env_dir already exists." >&2
    exit 1
fi
uv venv --python 3.9 "$env_dir"
python_bin="$env_dir/bin/python"
uv pip install --python "$python_bin" 'numpy==1.21.6' 'cython==0.29.28' 'setuptools==65.5.0' wheel pip
uv pip install --python "$python_bin" --index-url https://download.pytorch.org/whl/cpu 'torch==1.13.1+cpu' 'torchaudio==0.13.1+cpu'
# The original pyworld 0.2.10 build fails on this Linux toolchain.
uv pip install --python "$python_bin" --no-build-isolation --override <(echo 'pyworld==0.3.2') \
    'TTS @ git+https://github.com/gokulkarthik/TTS@42155940b5d0c4c78a554af04472925ddd326887'
