"""Configuration dataclasses for Dolphin, Gymnasium env, model, PPO, and Elo evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
MAINLINE_DOLPHIN_PATH = (
    _REPO_ROOT
    / "third_party/mainline_dolphin/Slippi_Dolphin.app/Contents/MacOS/Slippi_Dolphin"
)
LEGACY_DOLPHIN_PATH = (
    Path.home()
    / "Library/Application Support/Slippi Launcher/netplay/Slippi Dolphin.app/Contents/MacOS/Slippi Dolphin"
)
DEFAULT_DOLPHIN_PATH = (
    MAINLINE_DOLPHIN_PATH if MAINLINE_DOLPHIN_PATH.exists() else LEGACY_DOLPHIN_PATH
)
DEFAULT_ISO_PATH = (
    Path.home() / "Downloads/Super Smash Bros. Melee (USA) (En,Ja) (v1.02).iso"
)


@dataclass
class DolphinConfig:
    """Configuration for launching Slippi Dolphin workers."""

    dolphin_path: str = str(DEFAULT_DOLPHIN_PATH)
    iso_path: str = str(DEFAULT_ISO_PATH)
    base_slippi_port: int = 52000
    render: bool = False
    save_replays: bool = False
    emulation_speed: float = 0.0  # 0.0 = uncapped
    blocking_input: bool = True
    step_timeout_sec: float = 45.0
    startup_timeout_sec: float = 45.0


@dataclass
class EnvConfig:
    """Configuration for MeleeEnv."""

    character: str = "FOX"
    opponent_character: str = "FOX"
    stage: str = "FINAL_DESTINATION"
    cpu_level: int = 1
    frame_skip: int = 1
    max_episode_steps: int = 28800  # 8 minutes at 60 Hz (frame_skip=1)
    # Reward weights
    stock_reward: float = 1.0
    damage_reward_scale: float = 0.004
    win_bonus: float = 0.5
    recovery_bonus: float = 0.20  # persistent one-time bonus for recovering after being hit offstage
    shaping_scale: float = 1.0  # annealed to 0.0 over training
    recovery_shaping: float = 0.002
    engagement_penalty: float = 0.0002
    engagement_distance: float = 80.0
    # Projectile observation slots
    max_projectiles: int = 4
    include_opp_ledge: bool = False


@dataclass
class ModelConfig:
    """Configuration for RecurrentActorCritic."""

    action_vocab_size: int = 400
    action_embed_dim: int = 16
    hidden_dim: int = 256
    gru_layers: int = 1
    num_res_blocks: int = 2
    autoregressive_heads: bool = False
    ar_embed_dim: int = 16
    ar_hidden_dim: int = 64
    neutral_action_bias: float = 0.0


@dataclass
class PPOConfig:
    """Configuration for Recurrent PPO training."""

    num_workers: int = 4
    total_steps: int = 2_000_000
    rollout_steps: int = 1024  # steps per worker per update (~17s/worker at 60 Hz)
    seq_len: int = 128  # truncated BPTT chunk length (~2.1s at 60 Hz)
    num_epochs: int = 4
    num_minibatches: int = 4
    learning_rate: float = 3e-4
    lr_end: float = 5e-5
    gamma: float = 0.9975  # ~6.7s horizon at 60 Hz
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.004
    ent_coef_end: float = 0.0005
    offstage_ent_mult: float = 1.0
    target_kl: float | None = None
    schedule_start_step: int = 0
    reset_schedule: bool = False
    critic_warmup_updates: int = 0
    max_grad_norm: float = 0.5
    shaping_anneal_steps: int = 1_000_000
    device: str = "cpu"
    seed: int = 42
    # Curriculum & self-play
    curriculum_levels: list[int] = field(default_factory=lambda: [1, 3, 5, 7, 9])
    start_cpu_level: int | None = None
    curriculum_win_threshold: float = 0.70
    curriculum_window: int = 20
    enable_self_play_after_level: int = 7
    self_play_ratio: float = 0.80
    checkpoint_interval_updates: int = 10
    save_dir: str = "runs/fox_fd"
    # MLflow tracking
    enable_mlflow: bool = True
    mlflow_tracking_uri: str = "sqlite:///runs/mlflow.db"
    mlflow_experiment: str = "melee-rl"
    mlflow_run_name: str | None = None


@dataclass
class EvalConfig:
    """Configuration for Elo evaluation and bot calibration."""

    anchor_cpu_level: int = 1
    anchor_elo: float = 800.0
    calibration_levels: list[int] = field(default_factory=lambda: [1, 3, 5, 7, 9])
    games_per_pair: int = 20
    bootstrap_samples: int = 1000
    ledger_path: str = "data/eval_ledger.jsonl"
    anchors_path: str = "data/bot_anchors.json"
