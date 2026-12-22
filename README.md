# Melee RL Bot

A CPU-friendly Reinforcement Learning pipeline for training a competitive *Super Smash Bros. Melee* AI using **Slippi Dolphin**, **Recurrent PPO** (`Action Embeddings + Residual MLP + GRU + Factored Controller`), **MLflow**, and an **Anchored Bradley-Terry / Elo** evaluation arena.

## Setup

Requires Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Slippi Dolphin, and an NTSC v1.02 Melee ISO.

```bash
uv sync
```

By default, [src/melee_rl/config.py](src/melee_rl/config.py) looks for:
- **Melee ISO**: `~/Downloads/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso`
- **Dolphin**: `third_party/mainline_dolphin/Slippi_Dolphin.app` (unbounded FPS + `Null` video) if present, otherwise your Slippi Launcher installation at `~/Library/Application Support/Slippi Launcher/netplay/Slippi Dolphin.app`.

---

## Mainline Slippi Dolphin Setup (Unbounded FPS)

Standard Slippi Launcher installs **Slippi Ishiiruka (3.7.0)**, which caps each instance at ~60 FPS and does not support `gfx_backend="Null"`. Switching to **Mainline Slippi Dolphin** unlocks `emulation_speed=0.0` (unbounded CPU speed) and `gfx_backend="Null"` (zero GPU rendering), boosting 4-worker throughput from ~205 FPS to **~530+ FPS** on an Apple M3 Pro.

Once placed in `third_party/mainline_dolphin/Slippi_Dolphin.app`, [src/melee_rl/config.py](src/melee_rl/config.py) automatically uses it for training and evaluation, while `scripts/watch.py` (and `eval_elo.py --render`) continue using Slippi 3.7.0 for live 60 FPS viewing.

### Option A: Prebuilt macOS Release (Fastest)

Download and extract the prebuilt macOS DMG from [`project-slippi/dolphin`](https://github.com/project-slippi/dolphin/releases):

```bash
mkdir -p third_party/mainline_dolphin
DMG="third_party/Mainline-Slippi-4.0.0-mainline-beta.21-Mac.dmg"
curl -fL "https://github.com/project-slippi/dolphin/releases/download/v4.0.0-mainline-beta.21/Mainline-Slippi-4.0.0-mainline-beta.21-Mac.dmg" -o "$DMG"
MOUNT_DIR=$(hdiutil attach -nobrowse "$DMG" | awk -F'\t' '/\/Volumes\// {print $NF; exit}')
cp -R "$MOUNT_DIR"/Slippi_Dolphin.app third_party/mainline_dolphin/
hdiutil detach "$MOUNT_DIR" -quiet
rm -f "$DMG"
```

### Option B: Build from Source (Native Apple Silicon ARM64 / Linux)

If you want a native ARM64 build (avoiding Rosetta 2) or a custom Linux headless build:

```bash
# 1. Install build dependencies (macOS)
brew install cmake ninja qt@6 pkg-config

# 2. Clone project-slippi/dolphin with submodules
git clone --recursive https://github.com/project-slippi/dolphin.git third_party/dolphin-src
cd third_party/dolphin-src

# 3. Configure and build (add -DENABLE_QT=OFF on Linux for pure headless dolphin-emu-nogui)
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix qt@6)" \
  -DLINUX_LOCAL_DEV=OFF
cmake --build build -j"$(sysctl -n hw.ncpu)"

# 4. Copy the built app bundle into the expected path
mkdir -p ../mainline_dolphin
cp -R build/Binaries/Dolphin.app ../mainline_dolphin/Slippi_Dolphin.app
```

Verify Mainline detection and throughput with:

```bash
uv run python scripts/benchmark_env.py --workers 1,4 --steps 300
```

---

## Launch Training

Start a 4-worker Recurrent PPO training run (Fox on Final Destination, automatic CPU curriculum `Lv1 -> Lv3 -> Lv5 -> Lv7 -> Lv9` followed by PFSP self-play):

```bash
MLFLOW_DISABLE_AGENT_HINT=1 uv run python scripts/train.py \
  --workers 4 \
  --total-steps 2000000 \
  --save-dir runs/fox_fd \
  --mlflow-run-name fox_fd_v1
```

Resume training from the latest checkpoint:

```bash
MLFLOW_DISABLE_AGENT_HINT=1 uv run python scripts/train.py \
  --resume runs/fox_fd/latest.pt \
  --workers 4 \
  --total-steps 2000000 \
  --save-dir runs/fox_fd \
  --mlflow-run-name fox_fd_v2
```

### Launch MLflow UI

Track loss curves, FPS, win rates, stock differential, and Elo metrics live:

```bash
uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --host 127.0.0.1 --port 5001
```

Open [http://127.0.0.1:5001](http://127.0.0.1:5001) in your browser. *(Port `5001` avoids macOS AirPlay Receiver on `5000`.)*

---

## Watch Live Validation Matches

Watch your latest checkpoint play live at 60 FPS with full visuals & audio in Slippi Dolphin 3.7.0. Uses port `52500` by default, so it is safe to run **even while headless training is running in the background**:

```bash
# Watch runs/fox_fd/latest.pt vs CPU Lv1
uv run python scripts/watch.py

# Watch 3 games vs CPU Lv5 with greedy actions and save .slp replays
uv run python scripts/watch.py --cpu-level 5 --games 3 --deterministic --save-replays

# Watch a specific historical checkpoint
uv run python scripts/watch.py --checkpoint runs/fox_fd/checkpoints/ckpt_step_102400.pt --cpu-level 3
```

---

## Elo Calibration & Evaluation

1. **Calibrate built-in CPU anchor ratings (one-time)**:
   ```bash
   uv run python scripts/calibrate_bots.py --levels 1,3,5,7,9 --games-per-pair 20 --workers 4
   ```
2. **Evaluate a checkpoint and compute Anchored Bradley-Terry Elo + 95% CIs** (also logs to MLflow):
   ```bash
   uv run python scripts/eval_elo.py \
     --checkpoint runs/fox_fd/latest.pt \
     --levels 1,3,5,7,9 \
     --games 10 \
     --workers 4
   ```
   Pass `--render` to watch the evaluation matches live in Slippi Dolphin 3.7.0.

---

## Benchmarks & Tests

Benchmark CPU-only simulation throughput across worker counts:

```bash
uv run python scripts/benchmark_env.py --workers 1,2,4,6 --steps 300
```

Run the unit test suite (no Dolphin required):

```bash
uv run pytest -v
```

---

## Project Layout

- `src/melee_rl/env/` — Isolated Slippi Dolphin launcher, factored `MultiDiscrete([17, 5, 6])` action space, egocentric observation encoder, `MeleeEnv`, and fault-tolerant `MeleeVecEnv`.
- `src/melee_rl/model/policy.py` — `RecurrentActorCritic` (~450K params: Action embeddings + 2-block Residual MLP + 256-dim GRU + factored heads + `bc_loss()` hook).
- `src/melee_rl/train/ppo.py` — Recurrent PPO with GAE ($\gamma=0.995, \lambda=0.95$), truncated BPTT (`seq_len=64`), CPU curriculum, PFSP self-play, MLflow, and TensorBoard.
- `src/melee_rl/eval/` — JSONL match ledger, online Elo, anchored Bradley-Terry MLE + bootstrap 95% CIs, and parallel evaluation arena.
- `scripts/` — CLI entrypoints (`train.py`, `watch.py`, `eval_elo.py`, `calibrate_bots.py`, `benchmark_env.py`).
