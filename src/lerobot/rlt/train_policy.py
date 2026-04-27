from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.rlt.actor_critic import RLTActor, TwinQCritic, make_target, polyak_update
from lerobot.rlt.checkpointing import load_policy_checkpoint, load_token_checkpoint, save_policy_checkpoint
from lerobot.rlt.configuration_rlt import RLTTrainingConfig
from lerobot.rlt.normalization import RLTActionStateNormalizer
from lerobot.rlt.pi05_features import load_pi05_bundle
from lerobot.rlt.replay import RLTReplayBuilder
from lerobot.utils.constants import ACTION, OBS_STR

logger = logging.getLogger(__name__)


def _feature_dim(dataset, key: str) -> int:
    shape = dataset.meta.features[key]["shape"]
    return int(shape[0])


def _dropout_prob(step: int, total_actor_updates: int, cfg) -> float:
    warmup = max(1, int(total_actor_updates * cfg.ref_dropout_warmup_ratio))
    ratio = min(1.0, float(step) / float(warmup))
    return float(cfg.ref_dropout_min + (cfg.ref_dropout_max - cfg.ref_dropout_min) * ratio)


def _init_or_load(
    *,
    checkpoint_path: Path,
    device: torch.device,
    state_dim: int,
    action_dim: int,
    cfg,
    normalizer: RLTActionStateNormalizer,
):
    actor = RLTActor(state_dim, action_dim, cfg).to(device)
    critic = TwinQCritic(state_dim, action_dim, cfg).to(device)
    target_actor = make_target(actor).to(device)
    target_critic = make_target(critic).to(device)
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=cfg.weight_decay)
    state = {"seen_replay_chunks": 0, "global_actor_step": 0, "global_critic_step": 0}

    if checkpoint_path.exists():
        payload = load_policy_checkpoint(checkpoint_path, device)
        actor.load_state_dict(payload["actor"])
        critic.load_state_dict(payload["critic"])
        target_actor.load_state_dict(payload["target_actor"])
        target_critic.load_state_dict(payload["target_critic"])
        actor_optimizer.load_state_dict(payload["actor_optimizer"])
        critic_optimizer.load_state_dict(payload["critic_optimizer"])
        normalizer = RLTActionStateNormalizer.load_state_dict(payload["normalizer"])
        state = {
            "seen_replay_chunks": int(payload.get("seen_replay_chunks", 0)),
            "global_actor_step": int(payload.get("global_actor_step", 0)),
            "global_critic_step": int(payload.get("global_critic_step", 0)),
        }
        logger.info("Loaded RLT policy checkpoint from %s", checkpoint_path)

    return actor, critic, target_actor, target_critic, actor_optimizer, critic_optimizer, normalizer, state


def train_rlt_policy(cfg: RLTTrainingConfig) -> Path:
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if cfg.paths.token_checkpoint is None:
        raise ValueError("--token-checkpoint is required for rlt-policy-train.")

    dataset = LeRobotDataset(cfg.paths.dataset_repo_id, root=cfg.paths.dataset_root)
    tasks_table = getattr(dataset.meta, "tasks", None)
    tasks = [] if tasks_table is None else list(tasks_table.index)
    if cfg.task_filter is None and len(tasks) > 1:
        raise ValueError("Dataset has multiple tasks; please pass --task-filter for one fixed RLT task.")
    action_dim_per_step = _feature_dim(dataset, ACTION)
    state_dim_per_step = _feature_dim(dataset, f"{OBS_STR}.state")
    normalizer = RLTActionStateNormalizer.from_dataset_stats(
        dataset.meta.stats,
        action_dim=action_dim_per_step,
        state_dim=state_dim_per_step,
    )

    base_policy, preprocessor, postprocessor, _policy_device = load_pi05_bundle(
        cfg.paths.base_policy_path,
        device=cfg.device,
        stats_path=cfg.paths.stats_path,
    )
    token_module, _token_cfg, _payload = load_token_checkpoint(cfg.paths.token_checkpoint, device)
    for param in token_module.parameters():
        param.requires_grad = False

    replay = RLTReplayBuilder(
        dataset=dataset,
        base_policy=base_policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        token_module=token_module,
        normalizer=normalizer,
        cfg=cfg.policy,
        task_filter=cfg.task_filter,
        materialize_batch_size=cfg.replay_materialize_batch_size,
    ).materialize_to_cpu_tensors()

    state_dim = int(replay.x.shape[-1])
    action_dim = int(replay.action.shape[-1])
    output_dir = cfg.paths.policy_output_dir or Path("outputs/rlt/policy")
    last_path = output_dir / "checkpoints" / "last" / "rlt_policy.pt"
    (
        actor,
        critic,
        target_actor,
        target_critic,
        actor_optimizer,
        critic_optimizer,
        normalizer,
        train_state,
    ) = _init_or_load(
        checkpoint_path=last_path,
        device=device,
        state_dim=state_dim,
        action_dim=action_dim,
        cfg=cfg.policy,
        normalizer=normalizer,
    )

    new_chunks = max(0, replay.num_chunks - int(train_state["seen_replay_chunks"]))
    critic_updates = int(cfg.policy.update_to_data_ratio * new_chunks)
    actor_updates = critic_updates // max(1, cfg.policy.critic_updates_per_actor_update)
    logger.info(
        "RLT replay chunks current=%d seen=%d new=%d; critic_updates=%d actor_updates~=%d",
        replay.num_chunks,
        int(train_state["seen_replay_chunks"]),
        new_chunks,
        critic_updates,
        actor_updates,
    )
    if critic_updates == 0:
        logger.info("No new replay chunks. Saving checkpoint metadata and exiting.")
        save_policy_checkpoint(
            last_path,
            actor=actor,
            critic=critic,
            target_actor=target_actor,
            target_critic=target_critic,
            actor_optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            cfg=cfg.policy,
            normalizer=normalizer,
            seen_replay_chunks=replay.num_chunks,
            state_dim=state_dim,
            action_dim=action_dim,
            global_actor_step=int(train_state["global_actor_step"]),
            global_critic_step=int(train_state["global_critic_step"]),
        )
        return last_path

    actor.train()
    critic.train()
    target_actor.eval()
    target_critic.eval()
    global_actor_step = int(train_state["global_actor_step"])
    global_critic_step = int(train_state["global_critic_step"])

    for update_idx in range(1, critic_updates + 1):
        batch = replay.sample(cfg.policy.batch_size, device)
        with torch.no_grad():
            next_action = target_actor.sample(
                batch.x_next,
                batch.ref_next,
                deterministic=True,
                clip=cfg.policy.action_norm_clip,
            )
            noise = (torch.randn_like(next_action) * cfg.policy.target_policy_noise).clamp(
                -cfg.policy.target_noise_clip,
                cfg.policy.target_noise_clip,
            )
            next_action = (next_action + noise).clamp(-cfg.policy.action_norm_clip, cfg.policy.action_norm_clip)
            q1_t, q2_t = target_critic(batch.x_next, next_action)
            target_q = batch.reward_c + (1.0 - batch.done) * (cfg.policy.gamma ** cfg.policy.chunk_length) * torch.minimum(
                q1_t,
                q2_t,
            )

        q1, q2 = critic(batch.x, batch.action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.policy.grad_clip_norm)
        critic_optimizer.step()
        global_critic_step += 1

        actor_loss_value = None
        if update_idx % cfg.policy.critic_updates_per_actor_update == 0:
            dropout = _dropout_prob(global_actor_step, max(1, actor_updates), cfg.policy)
            drop_mask = (torch.rand(batch.ref.shape[0], 1, device=device) < dropout).float()
            ref_input = batch.ref * (1.0 - drop_mask)
            beta_eff = cfg.policy.beta * (1.0 - drop_mask.squeeze(-1))
            action_pi = actor.sample(
                batch.x,
                ref_input,
                deterministic=False,
                clip=cfg.policy.action_norm_clip,
            )
            q_pi, _ = critic(batch.x, action_pi)
            bc = (action_pi - batch.ref).pow(2).sum(dim=-1)
            actor_loss = (-q_pi + beta_eff * bc).mean()
            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.policy.grad_clip_norm)
            actor_optimizer.step()
            polyak_update(actor, target_actor, cfg.policy.tau)
            polyak_update(critic, target_critic, cfg.policy.tau)
            global_actor_step += 1
            actor_loss_value = float(actor_loss.item())

        if update_idx % cfg.log_every_steps == 0 or update_idx == 1:
            logger.info(
                "rlt-policy-train critic_update=%d/%d critic_loss=%.6f actor_loss=%s",
                update_idx,
                critic_updates,
                float(critic_loss.item()),
                "n/a" if actor_loss_value is None else f"{actor_loss_value:.6f}",
            )

    save_policy_checkpoint(
        last_path,
        actor=actor,
        critic=critic,
        target_actor=target_actor,
        target_critic=target_critic,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        cfg=cfg.policy,
        normalizer=normalizer,
        seen_replay_chunks=replay.num_chunks,
        state_dim=state_dim,
        action_dim=action_dim,
        global_actor_step=global_actor_step,
        global_critic_step=global_critic_step,
    )
    logger.info("Saved RLT policy checkpoint to %s", last_path)
    return last_path

