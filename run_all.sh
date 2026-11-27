#!/usr/bin/env bash
# Runs the whole assignment in order. Each step saves its models, so if anything
# stops you can rerun this file and finished steps are loaded, not retrained.
set -e
python models.py
python q1.py --part a
python q1.py --part b
python q2.py
python q3.py
python q4.py
python plots.py
