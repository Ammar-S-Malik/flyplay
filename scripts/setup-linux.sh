#!/usr/bin/env bash
# Set up FlyPlay's SuperTuxKart runs on a fresh Linux machine (Ubuntu or Debian, x86_64), then check
# that the game renders without a GPU and time it. Run as a normal user with sudo:
#
#   curl -fsSL https://raw.githubusercontent.com/Ammar-S-Malik/flyplay/main/scripts/setup-linux.sh | bash
#
# The graphs are not in git. Copy them up first, from the PC, into ~/flyplay/data/:
#   scp -P <port> data/*.bin <user>@<host>:~/flyplay-data/
# Nothing here needs a password, key or token.
set -euo pipefail
REPO=https://github.com/Ammar-S-Malik/flyplay
DIR=$HOME/flyplay

echo "== system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl build-essential pkg-config \
  xvfb libgl1-mesa-dri libglx-mesa0 libegl1 mesa-utils >/dev/null

echo "== Rust (version pinned by the repo) and uv"
command -v rustup >/dev/null || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
. "$HOME/.cargo/env"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "== code"
[ -d "$DIR/.git" ] || git clone -q "$REPO" "$DIR"
git -C "$DIR" pull -q --ff-only
mkdir -p "$DIR/data"
[ -d "$HOME/flyplay-data" ] && cp -n "$HOME"/flyplay-data/*.bin "$DIR/data/" 2>/dev/null || true
ls "$DIR"/data/*.bin >/dev/null 2>&1 || echo "!! no graphs in $DIR/data yet: copy data/*.bin up (see the top of this script)"

echo "== build"
cd "$DIR"
cargo build -q --release -p flyplay-cli
(cd python && uv sync -q)

echo "== does SuperTuxKart render without a GPU?"
cd python
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe
uv run python - <<'PY'
import time, numpy as np, pystk2
cfg = pystk2.GraphicsConfig.ld(); cfg.screen_width, cfg.screen_height = 128, 96
t = time.time(); pystk2.init(cfg); print(f"init {time.time()-t:.1f} s (first run downloads the game data)")
rc = pystk2.RaceConfig(track="lighthouse", num_kart=1, laps=1); rc.players[0].controller = pystk2.PlayerConfig.Controller.PLAYER_CONTROL
r = pystk2.Race(rc); r.start(); r.step()
img = np.array(r.render_data[0].image); print("image", img.shape, "mean", round(float(img.mean()), 1), "(0 = black: rendering failed)")
t = time.time()
for _ in range(300): r.step(pystk2.Action(steer=0.0, acceleration=1.0))
print(f"one race: {300/(time.time()-t):.0f} steps/s")
r.stop(); pystk2.clean()
PY
cd ..
echo "== speed with many races at once"
(cd python && LIBGL_ALWAYS_SOFTWARE=1 uv run python stk/speed_check.py --workers 1,16,64,128 --decisions 300) || echo "speed check failed"
echo "== done. Next: ./target/release/flyplay play --config configs/stk.toml --games 64"
