#!/bin/zsh
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/python -m mujoco.viewer --mjcf="$PWD/robot/wall_e.xml"
