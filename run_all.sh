#!/usr/bin/env bash
# Run the whole pipeline: SQL features -> CV benchmark + tuning -> SHAP -> dashboard.
set -euo pipefail
cd "$(dirname "$0")/src"
python3 train.py
python3 explain.py
python3 dashboard.py
