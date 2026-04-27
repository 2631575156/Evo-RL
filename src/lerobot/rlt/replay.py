from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data._utils.collate import default_collate

from lerobot.rlt.configuration_rlt import RLTPolicyConfig
from lerobot.rlt.normalization import RLTActionStateNormalizer
from lerobot.rlt.pi05_features import extract_pi05_vlm_final_embeddings
from lerobot.rlt.token_module import RLTokenModule
from lerobot.utils.constants import ACTION, OBS_STR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RLTReplayIndexItem:
    episode_index: int
    dataset_start: int
    episode_start_offset: int
    episode_length: int
    success: bool


@dataclass
class RLTTransitionBatch:
    x: torch.Tensor
    action: torch.Tensor
    ref: torch.Tensor
    reward_c: torch.Tensor
    x_next: torch.Tensor
    ref_next: torch.Tensor
    done: torch.Tensor


@dataclass
class RLTReplayTensors:
    x: torch.Tensor
    action: torch.Tensor
    ref: torch.Tensor
    reward_c: torch.Tensor
    x_next: torch.Tensor
    ref_next: torch.Tensor
    done: torch.Tensor

    @property
    def num_chunks(self) -> int:
        return int(self.x.shape[0])

    def sample(self, batch_size: int, device: torch.device | str) -> RLTTransitionBatch:
        indices = torch.randint(0, self.num_chunks, (batch_size,))
        return RLTTransitionBatch(
            x=self.x[indices].to(device),
            action=self.action[indices].to(device),
            ref=self.ref[indices].to(device),
            reward_c=self.reward_c[indices].to(device),
            x_next=self.x_next[indices].to(device),
            ref_next=self.ref_next[indices].to(device),
            done=self.done[indices].to(device),
        )


def _as_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def _as_float_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().float()
    return torch.tensor(value, dtype=torch.float32)


def _episode_success_map(dataset) -> dict[int, bool]:
    result: dict[int, bool] = {}
    episodes = getattr(dataset.meta, "episodes", None)
    if episodes is None:
        logger.warning("Dataset metadata has no episodes table; terminal rewards default to failure.")
        return result
    for row in episodes:
        episode_index = _as_int(row.get("episode_index", len(result)))
        label = row.get("episode_success", "failure")
        if isinstance(label, bytes):
            label = label.decode("utf-8")
        result[episode_index] = str(label).lower() == "success"
    return result


def _move_tensor_batch_to_device(batch: dict[str, Any], device: torch.device | str) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


class RLTReplayBuilder:
    def __init__(
        self,
        *,
        dataset,
        base_policy,
        preprocessor,
        postprocessor,
        token_module: RLTokenModule,
        normalizer: RLTActionStateNormalizer,
        cfg: RLTPolicyConfig,
        task_filter: str | None = None,
        materialize_batch_size: int = 4,
    ):
        self.dataset = dataset
        self.base_policy = base_policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.token_module = token_module
        self.normalizer = normalizer
        self.cfg = cfg
        self.task_filter = task_filter
        self.materialize_batch_size = materialize_batch_size
        self.device = next(base_policy.parameters()).device

    def build_index(self) -> list[RLTReplayIndexItem]:
        by_episode: dict[int, list[int]] = {}
        for dataset_idx in range(len(self.dataset)):
            item = self.dataset.hf_dataset[dataset_idx]
            episode_index = _as_int(item["episode_index"])
            by_episode.setdefault(episode_index, []).append(dataset_idx)

        success_by_episode = _episode_success_map(self.dataset)
        index_items: list[RLTReplayIndexItem] = []
        for episode_index, indices in sorted(by_episode.items()):
            if self.task_filter is not None:
                first_item = self.dataset[indices[0]]
                if str(first_item.get("task", "")) != self.task_filter:
                    continue

            length = len(indices)
            if length < self.cfg.chunk_length:
                logger.warning(
                    "[WARN] skip episode_index=%s because length=%s < chunk_length=%s",
                    episode_index,
                    length,
                    self.cfg.chunk_length,
                )
                continue
            max_start = length - self.cfg.chunk_length
            starts = list(range(0, max_start + 1, self.cfg.stride))
            if max_start not in starts:
                starts.append(max_start)
            for offset in starts:
                index_items.append(
                    RLTReplayIndexItem(
                        episode_index=episode_index,
                        dataset_start=indices[offset],
                        episode_start_offset=offset,
                        episode_length=length,
                        success=success_by_episode.get(episode_index, False),
                    )
                )
        return index_items

    def _collate_dataset_indices(self, indices: list[int]) -> dict[str, Any]:
        return default_collate([self.dataset[index] for index in indices])

    @torch.no_grad()
    def _encode_x_and_ref(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        raw_batch = self._collate_dataset_indices(indices)
        raw_batch = _move_tensor_batch_to_device(raw_batch, self.device)
        raw_states = raw_batch[f"{OBS_STR}.state"].detach().clone().to(torch.float32)
        processed = self.preprocessor(raw_batch)
        z, pad_mask = extract_pi05_vlm_final_embeddings(
            self.base_policy,
            processed,
            drop_language_embeddings=True,
        )
        z_rl = self.token_module.encode(z, pad_mask=pad_mask).detach().to(torch.float32)
        # processed state 可能已经被 policy preprocessor 归一化；这里重新读取 raw batch 更贴近 RLT 约定。
        state_norm = self.normalizer.to(self.device).normalize_state(raw_states)
        x = torch.cat([z_rl, state_norm], dim=-1)

        action_chunk = self.base_policy.predict_action_chunk(processed)
        ref = self.postprocessor(action_chunk)[:, : self.cfg.chunk_length].detach().to(torch.float32)
        if ref.shape[1] < self.cfg.chunk_length:
            raise ValueError(f"Base policy returned horizon={ref.shape[1]} < chunk_length={self.cfg.chunk_length}")
        return x.cpu(), ref.cpu()

    def _action_and_intervention_chunk(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        actions = []
        interventions = []
        for offset in range(self.cfg.chunk_length):
            item = self.dataset[start + offset]
            actions.append(_as_float_tensor(item[ACTION]))
            if "complementary_info.is_intervention" in item:
                interventions.append(bool(_as_float_tensor(item["complementary_info.is_intervention"]).flatten()[0] > 0.5))
            else:
                interventions.append(False)
        return torch.stack(actions, dim=0), torch.tensor(interventions, dtype=torch.bool)

    def materialize_to_cpu_tensors(self) -> RLTReplayTensors:
        index_items = self.build_index()
        if not index_items:
            raise RuntimeError("No RLT replay chunks can be built from dataset.")
        logger.info("Materializing %d RLT replay chunks in memory.", len(index_items))

        x_rows: list[torch.Tensor] = []
        ref_rows: list[torch.Tensor] = []
        x_next_rows: list[torch.Tensor] = []
        ref_next_rows: list[torch.Tensor] = []

        for offset in range(0, len(index_items), self.materialize_batch_size):
            group = index_items[offset : offset + self.materialize_batch_size]
            starts = [item.dataset_start for item in group]
            x, ref = self._encode_x_and_ref(starts)
            x_rows.extend(list(x))
            ref_rows.extend(list(ref))

            next_indices = []
            next_valid = []
            for item in group:
                done = item.episode_start_offset + self.cfg.chunk_length >= item.episode_length
                next_valid.append(not done)
                next_indices.append(item.dataset_start if done else item.dataset_start + self.cfg.chunk_length)
            x_next, ref_next = self._encode_x_and_ref(next_indices)
            for row_idx, valid in enumerate(next_valid):
                if valid:
                    x_next_rows.append(x_next[row_idx])
                    ref_next_rows.append(ref_next[row_idx])
                else:
                    x_next_rows.append(torch.zeros_like(x_next[row_idx]))
                    ref_next_rows.append(torch.zeros_like(ref_next[row_idx]))

        actions_norm: list[torch.Tensor] = []
        refs_norm: list[torch.Tensor] = []
        ref_next_norm: list[torch.Tensor] = []
        rewards: list[float] = []
        dones: list[float] = []
        cpu_normalizer = self.normalizer

        for item, ref, ref_next in zip(index_items, ref_rows, ref_next_rows, strict=True):
            action_chunk, intervention_mask = self._action_and_intervention_chunk(item.dataset_start)
            if intervention_mask.any():
                # 人类接管 step 用真实执行动作覆盖 VLA reference。
                ref = ref.clone()
                ref[intervention_mask] = action_chunk[intervention_mask]

            action_norm = cpu_normalizer.normalize_action(action_chunk).flatten()
            ref_norm = cpu_normalizer.normalize_action(ref).flatten()
            ref_next_norm.append(cpu_normalizer.normalize_action(ref_next).flatten())
            actions_norm.append(action_norm)
            refs_norm.append(ref_norm)

            reward_c = 0.0
            for j in range(self.cfg.chunk_length):
                is_last_frame = item.episode_start_offset + j == item.episode_length - 1
                if is_last_frame and item.success:
                    reward_c += (self.cfg.gamma**j) * self.cfg.reward_success_terminal
                elif is_last_frame:
                    reward_c += (self.cfg.gamma**j) * self.cfg.reward_failure_terminal
                else:
                    reward_c += (self.cfg.gamma**j) * self.cfg.reward_nonterminal
            done = item.episode_start_offset + self.cfg.chunk_length >= item.episode_length
            rewards.append(float(reward_c))
            dones.append(float(done))

        return RLTReplayTensors(
            x=torch.stack(x_rows, dim=0),
            action=torch.stack(actions_norm, dim=0),
            ref=torch.stack(refs_norm, dim=0),
            reward_c=torch.tensor(rewards, dtype=torch.float32),
            x_next=torch.stack(x_next_rows, dim=0),
            ref_next=torch.stack(ref_next_norm, dim=0),
            done=torch.tensor(dones, dtype=torch.float32),
        )

