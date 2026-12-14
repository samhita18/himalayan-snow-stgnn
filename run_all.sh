#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python src/download_s2.py
python src/download_static.py
python src/build_dataset.py
python src/models.py
python src/analysis.py
python -m pytest -q tests
