from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RLTTokenConfig:
    d_model: int = 2048
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    num_heads: int = 8
    dim_feedforward: int = 4096
    dropout: float = 0.1
    token_batch_size: int = 8
    token_train_steps: int = 10000
    token_lr: float = 1e-4
    token_weight_decay: float = 1e-4
    token_grad_clip_norm: float = 1.0
    token_warmup_steps: int = 500
    drop_language_embeddings: bool = True


@dataclass
class RLTPolicyConfig:
    chunk_length: int = 10
    stride: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    update_to_data_ratio: int = 5
    critic_updates_per_actor_update: int = 2
    hidden_dim: int = 512
    actor_hidden_layers: int = 3
    critic_hidden_layers: int = 3
    actor_fixed_std: float = 0.05
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    grad_clip_norm: float = 10.0
    beta: float = 1.0
    ref_dropout_min: float = 0.1
    ref_dropout_max: float = 0.5
    ref_dropout_warmup_ratio: float = 0.3
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    action_norm_clip: float = 5.0
    reward_success_terminal: float = 1.0
    reward_failure_terminal: float = 0.0
    reward_nonterminal: float = 0.0


@dataclass
class RLTPathsConfig:
    dataset_root: Path
    dataset_repo_id: str
    base_policy_path: str
    token_checkpoint: Path | None = None
    policy_checkpoint: Path | None = None
    token_output_dir: Path | None = None
    policy_output_dir: Path | None = None
    stats_path: Path | None = None


@dataclass
class RLTWandbConfig:
    enable: bool = False
    project: str = "lerobot-rlt"
    entity: str | None = None
    notes: str | None = None
    run_name: str | None = None
    mode: str | None = None  # Allowed values: 'online', 'offline', 'disabled'. Defaults to 'online'


@dataclass
class RLTTrainingConfig:
    paths: RLTPathsConfig
    token: RLTTokenConfig
    policy: RLTPolicyConfig
    device: str | None = None
    num_workers: int = 4
    save_every_steps: int = 1000
    log_every_steps: int = 50
    task_filter: str | None = None
    replay_materialize_batch_size: int = 4
    seed: int = 0
    wandb: RLTWandbConfig = field(default_factory=RLTWandbConfig)


def dataclass_to_dict(value) -> dict:
    return asdict(value)

