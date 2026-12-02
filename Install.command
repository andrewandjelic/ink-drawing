#!/bin/zsh
# One-time setup. Double-click this file, wait until it says "All done", then close the window.
# Installs everything into a ".venv" folder right here; nothing else on the Mac is changed
# except uv (a small Python installer) in ~/.local/bin if it isn't there yet.
set -e
cd "$(dirname "$0")"
echo "Setting up Ink Drawing. This needs internet and takes 5-15 minutes the first time."
echo

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Sorry: this tool needs a Mac with Apple Silicon (M1 or newer)."
  read -k1 "?Press any key to close."; exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Step 1/3: installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
else
  echo "Step 1/3: uv already installed."
fi

echo "Step 2/3: installing Python and libraries (about 1 GB)..."
uv venv --python 3.12 --allow-existing .venv
uv pip install --python .venv/bin/python -r requirements.txt

echo "Step 3/3: downloading the AI models (about 1.3 GB)..."
.venv/bin/python -c "import ink; ink.warmup()"

echo
echo "All done. Close this window, then double-click \"Ink Drawing.command\" to start."
read -k1 "?Press any key to close."
