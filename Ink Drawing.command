#!/bin/zsh
# Double-click to open the ink drawing tool in your browser. Close this window to stop it.
cd "$(dirname "$0")"
PY=.venv/bin/python
[[ -x $PY ]] || PY=../.venv/bin/python  # dev setup on Andrew's Mac
if [[ ! -x $PY ]]; then
  echo "Not installed yet: double-click \"Install.command\" first."
  read -k1 "?Press any key to close."; exit 1
fi
echo "Starting... your browser will open in a few seconds. Keep this window open while you use it."
$PY app.py --open
