#!/bin/zsh
set -e
cd "$(dirname "$0")"
echo "Starting a local preview of the GitHub Pages edition on port 8123."
echo "It will use the Bayesian engine in your browser (internet connection required)."
open http://127.0.0.1:8123/
python3 -m http.server 8123
