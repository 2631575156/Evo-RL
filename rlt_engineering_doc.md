# rlt_engineering_doc.md：在 Evo-RL `pipeline` 分支上复现 RL Token（RLT）的完整工程实现文档

> 目标：在现有 Evo-RL `pipeline` 分支的基础上，新增一套不破坏原有 SFT、Value Train、ACP / pipeline 功能的 RL Token（RLT）复现实现。本文档面向后续开发人员，要求开发者无需再次阅读 RL Token 论文即可按本文档完成实现、调试、真机采集、训练与评估。

---

## 0. 固定实现结论

本复现严格采用以下不可变设计：

1. **基础 VLA 使用 `pi05` / `π0.5` 权重**。论文使用 `π0.6`，但该权重未开源，因此本工程统一使用仓库已有 `pi05` 策略与 `lerobot/pi05_base` 或用户已有真机 SFT checkpoint。
2. **训练 RLT 时冻结 VLA**。不实现 RL 阶段微调 VLA，不实现论文中的 optional VLA fine-tuning 分支；所有 RLT actor/critic 更新均不反传到 `PI05Policy`。
3. **RL Token 模块单独训练后冻结**。先用专家数据训练 `RLTTokenModule`，随后在线 RL 只读出 `z_rl`，不再更新 token 模块。
4. **全流程视为 critical phase**。不实现 base VLA 与 RL policy 的 phase switching，不实现由人标注切换点，也不实现测试时自动切换预测器；整个 episode 的所有 chunk 都参与 RL。
5. **真机工作流，不使用 LIBERO**。所有采集、warmup、online training、evaluation 都围绕 ARX5 真机与现有 LeRobot 数据结构。
6. **动作 chunk 级别 RL**。VLA 预测 horizon `H=50`，RLT 执行 chunk 长度固定为 `C=10`，控制频率固定为 `50 Hz`，每次 RL 决策控制 `0.2 s`。
7. **Subsampling Action Chunks 固定 stride=2**。从每个 episode 产生 `<x_0,a_{0:9}>`、`<x_2,a_{2:11}>`、`<x_4,a_{4:13}>` 等重叠训练样本。
8. **RL Token Encoder 与 Decoder 的实现约束**：
   - Encoder 是唯一的 3 层 MLP 聚合器：对 VLA final-layer prefix token embeddings 做 masked mean pooling 与 masked max pooling，再与 learnable `e_rl` 拼接后输入 3 层 MLP，输出 `z_rl`；
   - Decoder 是 causal attention + teacher forcing 的 autoregressive decoder；decoder 由 3 个 causal decoder blocks 组成，每个 block 内的 FFN 明确使用 3 层 MLP。
   - 因此，“Encoder 使用 3 层 MLP”指 `RLTTokenEncoder.mlp`；“Decoder 使用 3 层 MLP”指每个 `RLTDecoderBlock.ffn` 均为 3 层 MLP，而不是取消 causal attention。
9. **Actor-Critic 使用 TD3 风格**：
   - twin critic；
   - target actor / target critics；
   - target policy smoothing；
   - delayed actor update；
   - **每 1 次 actor update 对应 2 次 critic update**；
   - **update-to-data ratio 固定为 5**，且计数对象固定为“新增 replay transition 数”，不是物理控制步数。
10. **Reference action dropout**：
    - dropout 概率从 `p_min` 线性增长到 `p_max`；
    - dropout 生效时，传入 actor 的 reference action 置零；
    - dropout 样本的 actor BC regularizer 系数 `beta` 置零，避免因为 reference 被置零导致 loss 错误增大。
11. **所有新增命令行入口以 `rlt-` 为前缀**，包括 `rlt-token-train`、`rlt-warmup-collect`、`rlt-online-train`、`rlt-eval`、`rlt-record`、`rlt-process-dataset`、`rlt-export`。
12. **不改写原有命令行为**。现有 `lerobot-train`、`lerobot-value-train`、`lerobot-arx5-dual-infer`、`scripts/run_acp_pipeline.sh` 等必须保持兼容。
13. **RLT 使用现有 ARX5 raw / LeRobot 标注方式**。raw 数据继续使用 `source=policy|vr`、`actions.json`、`states.json`、`meta.json: episode_success`；LeRobot conversion 继续使用 `complementary_info.policy_action`、`complementary_info.is_intervention`、`complementary_info.collector_policy_id` 与 episode metadata 中的 `episode_success`。RLT replay buffer 是独立训练缓存，可以保存 `reference_chunk`、`next_reference_chunk` 等 RL 必需字段，但不要求改变既有 LeRobot schema。

---

## 1. 背景与方法概览

RL Token（RLT）的核心思想是：大规模 VLA 已经拥有较强的视觉、语言、机器人动作先验，但直接对整个 VLA 做 online RL 代价过高、样本效率低、工程风险大。因此，RLT 将 VLA 作为冻结的感知与行为先验，额外训练一个压缩的 `RL token` 表征，并在此表征上训练轻量级 actor-critic 来局部修正 VLA 给出的动作 chunk。

RLT 的完整流程拆成两个阶段：

### 1.1 阶段 A：RL Token 表征学习

给定状态观测 `s`、语言指令 `ell`，冻结 VLA 提取最后一层 token embeddings：

```text
z = f(s, ell; theta_vla),    z = {z_1, ..., z_M},    z_i in R^D
```

新增一个 learnable token embedding `e_rl`，经过 encoder 得到 bottleneck 表征：

```text
z_rl = g_phi([z_1:M, e_rl])_{M+1}
```

论文中 `g_phi` 是 lightweight encoder transformer；本复现按要求改成 3 层 MLP encoder。为了保留“RL token 是压缩瓶颈”的思想，本工程不把所有 token flatten 成超大向量，而是先对 `z_1:M` 做 masked mean pooling、masked max pooling，再与 learnable `e_rl` 拼接后输入 3 层 MLP：

```text
z_mean = masked_mean(z_1:M)
z_max  = masked_max(z_1:M)
z_rl   = MLP_enc([z_mean, z_max, e_rl])
```

其中 `D = 2048`，`z_rl in R^2048`。RL token 输入固定为 `PI05Pytorch.embed_prefix(...)` 产生的 prefix final hidden states，即图像 token 与语言 token；proprioception 不进入 token module，而是在 actor/critic 输入端与 `z_rl` 拼接。若有效 prefix token 数 `M > 256`，统一使用 deterministic uniform subsampling：`idx = round(linspace(0, M-1, 256))`，对 `z` 与 `mask` 使用相同索引；若 `M <= 256`，保留全部有效 token。

随后 decoder 使用 teacher forcing autoregressively reconstruct 原始 token embeddings：

```text
zbar_i = sg(z_i)

L_ro(phi) = E_D [ sum_{i=1}^M || h_phi(d_phi([z_rl, zbar_1:i-1]))_i - zbar_i ||_2^2 ]
```

`sg(.)` 表示 stop-gradient，即 VLA 输出的 `z_i` 不参与反传。重构目标要求 `z_rl` 保留 VLA token 序列中任务相关信息，从而成为 actor/critic 的 compact state representation。

本复现中：
- `theta_vla` 永远冻结；
- `alpha = 0`；
- 不实现 `L_vla(theta_vla)`；
- `L_token = L_ro`；
- 训练完成后保存 `rlt_token.pt` 与配置文件 `rlt_config.json`。

### 1.2 阶段 B：Online RL from RL Token

在线 RL 阶段，每个 chunk boundary 执行：

1. 从真机读取图像与 proprioception；
2. 冻结 `PI05Policy` 采样 VLA reference chunk `tilde{a}_{t:t+H-1}`；
3. 冻结 `RLTTokenModule` 读出 `z_rl(s_t)`；
4. 形成 RL state：
   ```text
   x_t = concat(z_rl(s_t), s^p_t)
   ```
5. 截取 reference 前 `C=10` 步：
   ```text
   tilde{a}_{t:t+C-1}
   ```
6. actor 采样 RL action chunk：
   ```text
   a_{t:t+C-1} ~ pi_theta(. | x_t, tilde{a}_{t:t+C-1})
   ```
7. 真机执行 `C=10` 步；
8. 以现有 ARX5 raw schema 记录 episode 轨迹，同时向 RLT replay buffer 写入包含 `reference_chunk` 与 `next_reference_chunk` 的 chunk transition，并进行 replay buffer update。

Actor 是条件高斯策略：

```text
pi_theta(a_1:C | x, tilde{a}_1:C) = N(mu_theta(x, tilde{a}_1:C), sigma^2 I)
```

Critic 估计 chunk action 的值：

```text
Q_psi(x, a_1:C) in R
```

Critic TD 目标为：

```text
y = sum_{k=0}^{C-1} gamma^k r_{t+k}
    + (1 - done_{t+C}) gamma^C min_j Q_{psi'_j}(x_{t+C}, a' + epsilon)
```

其中：

```text
a' = mu_{theta'}(x_{t+C}, tilde{a}'_{t+C:t+C+C-1})
epsilon ~ clip(N(0, sigma_target^2), -c_target, c_target)
```

Critic loss：

```text
L_Q = E_B [ (Q_psi1(x,a)-y)^2 + (Q_psi2(x,a)-y)^2 ]
```

Actor loss：

```text
L_pi = E_B [ - Q_psi1(x, a_theta)
             + beta_eff || a_theta - tilde{a} ||_2^2 ]
```

其中：

```text
a_theta = mu_theta(x, drop(tilde{a}))
beta_eff = 0          if reference dropout is active
beta_eff = beta       otherwise
```

---

## 2. 与现有 Evo-RL 仓库的关系

本工程只新增 RLT 相关模块，不重构原有 Evo-RL pipeline。

### 2.1 现有关键模块

已检查仓库结构后，本复现需要与以下模块兼容：

```text
src/lerobot/policies/pi05/configuration_pi05.py
src/lerobot/policies/pi05/modeling_pi05.py
src/lerobot/policies/sac/configuration_sac.py
src/lerobot/policies/sac/modeling_sac.py
src/lerobot/rl/actor.py
src/lerobot/rl/learner.py
src/lerobot/rl/buffer.py
src/lerobot/scripts/lerobot_arx5_infer.py
src/lerobot/scripts/lerobot_arx5_dual_infer.py
src/lerobot/scripts/convert_arx5_raw_train_to_lerobot_dataset.py
src/lerobot/scripts/process_arx5_raw_train_dataset.py
scripts/run_acp_pipeline.sh
pyproject.toml
```

### 2.2 `PI05Policy` 相关结论

`PI05Config` 已有：

```python
chunk_size = 50
n_action_steps = 50
max_state_dim = 32
max_action_dim = 32
normalization_mapping = {
    "VISUAL": IDENTITY,
    "STATE": QUANTILES,
    "ACTION": QUANTILES,
}
```

`PI05Policy.predict_action_chunk(batch)` 已能返回 `[B, 50, action_dim]` 的 action chunk。RLT 不应改变该函数行为。

`PI05Pytorch` 内部有 `embed_prefix(...)` 与 `sample_actions(...)`，可作为 RL token 提取 hook 的基础。RLT 只新增只读方法：

```python
@torch.no_grad()
def extract_vla_tokens(policy: PI05Policy, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    ...
```

返回：

```text
tokens: [B, M, D]
mask:   [B, M]
```

该方法必须满足：
- 不改变 `PI05Policy.forward`；
- 不改变 `PI05Policy.predict_action_chunk`；
- 不改变 `PI05Pytorch.sample_actions`；
- `policy.eval()`；
- `requires_grad_(False)`；
- 输出 token 使用 `float32`，即使 VLA 用 `bfloat16` 推理。

### 2.3 现有 ARX5 数据处理相关结论

本工程 **不改变** Evo-RL 现有 ARX5 raw recording 与 raw-to-LeRobot conversion 的默认数据格式。RLT 在数据层遵循仓库已有处理方式，并在 RLT 自己的 replay buffer 中保存 RL 训练所需的额外 chunk 字段。

现有 raw episode 布局固定为：

```text
episode_0000/
  meta.json
  segments/
    segment_0000_policy/
      meta.json                 # {"source": "policy", "dt_s": ...}
      actions.json              # 真机实际执行动作，shape=[T,14]
      states.json               # 关节状态，shape=[T,14]
      images/<camera>/frame_*.png
    segment_0001_vr/
      meta.json                 # {"source": "vr", "dt_s": ...}
      actions.json              # VR / human 实际执行动作
      states.json
      images/<camera>/frame_*.png
```

现有 episode-level `meta.json` 固定包含：

```json
{
  "task": "...",
  "dt_s": 0.02,
  "fps": 50,
  "action_keys": ["left_arm_joint_0", "...", "right_arm_joint_6"],
  "camera_names": ["base", "left_wrist", "right_wrist"],
  "collector_policy_id_policy": "policy",
  "collector_policy_id_human": "human",
  "episode_success": 0,
  "has_vr_takeover": false
}
```

`episode_success` 在 raw 中必须是 `0` 或 `1`：
- `1` 表示 success；
- `0` 表示 failure；
- `None` 表示未标注，RLT 训练中直接报错，不允许静默跳过。

现有 raw-to-LeRobot conversion 已包含：
- 左右臂 14 维 `observation.state` / `action`；
- `complementary_info.policy_action`；
- `complementary_info.is_intervention`；
- `complementary_info.collector_policy_id`；
- `dataset.save_episode(extra_episode_metadata={"episode_success": "success" | "failure"})`。

其中 `source == "vr"` 时：

```text
complementary_info.is_intervention = 1.0
complementary_info.collector_policy_id = collector_policy_id_human
```

`source != "vr"` 时：

```text
complementary_info.is_intervention = 0.0
complementary_info.collector_policy_id = collector_policy_id_policy
```

RLT 训练所需的 `reference_chunk` 不作为新的 LeRobot complementary field 强行写入。它由以下确定规则得到：

1. **expert / human / VR step**：`reference_step = action_step`。这是论文中 intervention replaces reference 的语义在现有数据格式下的实现。
2. **warmup VLA step**：`action_step` 本身就是 VLA 执行动作，因此 `reference_step = action_step`。
3. **online actor step**：标准流程中 `rlt-online-train` 在采集时直接向 RLT replay buffer 写入当时的 VLA reference；raw / LeRobot 数据只作为审计和可视化记录。若必须从已有 raw / LeRobot 离线重建 online actor replay，则必须设置 `--recompute-reference-with-vla true`，重新加载冻结 PI05 并对每个 chunk boundary 重新采样 VLA reference。

因此，本工程遵守仓库现有数据处理方式，同时保证 RLT replay 中始终有明确的 `reference_chunk` 与 `next_reference_chunk`。

---

## 3. 固定超参数

### 3.1 全局参数

| 名称 | 固定值 | 说明 |
|---|---:|---|
| base policy | `pi05` | 使用 `π0.5` |
| pretrained path | `lerobot/pi05_base` | 或已有真机 SFT checkpoint |
| control frequency | `50 Hz` | 真机控制频率 |
| VLA horizon `H` | `50` | `pi05.chunk_size=50` |
| RLT chunk length `C` | `10` | 每次 RL 决策执行 0.2s |
| action dim `d_a` | `14` | ARX5 双臂 |
| state dim `d_p` | `14` | 左右臂 joint position |
| RL token dim `d_rl` | `2048` | 与 VLA embedding dim 对齐 |
| subsampling stride | `2` | 固定 |
| gamma | `0.999` | per-control-step discount |
| warmup steps | `1000` | 真机控制步，不是 episode 数 |
| replay capacity | `200000` transitions | chunk transition |
| batch size | `256` | TD3 batch |
| update-to-data ratio `G` | `5` | 每收集 1 个 chunk 做 5 轮 update |
| critic per actor | `2` | 两次 critic update 一次 actor update |
| max online episodes | `1000` | 与论文 400-1000 episode 区间对齐 |
| eval episodes | `50` | 论文评估设置 |

### 3.2 RL Token 训练参数

| 名称 | 固定值 |
|---|---:|
| encoder layers | `3-layer MLP` |
| encoder hidden dim | `4096` |
| encoder output dim | `2048` |
| decoder causal blocks | `3` |
| decoder attention heads | `8` |
| decoder FFN | `3-layer MLP` |
| token train batch | `16` |
| token train steps | `20000` |
| optimizer | `AdamW` |
| lr | `1e-4` |
| weight decay | `1e-4` |
| grad clip | `1.0` |
| dtype | `bfloat16` forward + `float32` loss |
| save freq | `2000` |
| max tokens reconstructed | `256` |
| VLA fine-tuning alpha | `0.0` |

如果某个 VLA observation 的 prefix tokens 超过 `256`，训练 token module 时使用 deterministic uniform subsampling 保留 256 个 token。评估与在线 RL 时也使用相同规则，保证 train/test 一致。

### 3.3 Actor-Critic 参数

| 名称 | 固定值 |
|---|---:|
| actor hidden layers | `[1024, 1024, 1024]` |
| critic hidden layers | `[1024, 1024, 1024]` |
| activation | `SiLU` |
| actor output | `C*d_a = 140` |
| critic input | `d_rl + d_p + C*d_a = 2048 + 14 + 140` |
| actor log std | 固定，不学习 |
| actor std | `0.05` in normalized action space |
| actor lr | `3e-4` |
| critic lr | `3e-4` |
| target tau | `0.005` |
| target noise std | `0.02` |
| target noise clip | `0.05` |
| beta | `0.05` |
| reference dropout min | `0.05` |
| reference dropout max | `0.50` |
| reference dropout schedule | `20000` actor updates |
| action clip | `[-1, 1]` normalized |
| reward terminal success | `1.0` |
| reward non-terminal | `0.0` |
| reward terminal failure | `0.0` |

---

## 4. 数学细节

### 4.1 MDP 与 sparse reward

真机 episode 记为：

```text
tau = (s_0, a_0, s_1, a_1, ..., s_T)
```

人类监督员在 episode 结束后给出成功/失败标签：

```text
R_episode = 1  if success
R_episode = 0  if failure
```

step-level reward 定义：

```text
r_t = 0,                       t < T
r_T = R_episode,               t = T
```

由于整个 episode 均视为 critical phase，所有 step 都参与 replay buffer 构造，不进行阶段过滤。

### 4.2 Chunk transition

对起点 `t`，构造长度为 `C` 的 chunk：

```text
a_{t:t+C-1} = (a_t, ..., a_{t+C-1})
tilde{a}_{t:t+C-1} = (tilde{a}_t, ..., tilde{a}_{t+C-1})
x_t = concat(z_rl(s_t), s^p_t)
x_{t+C} = concat(z_rl(s_{t+C}), s^p_{t+C})
```

本工程固定只产生 `start + C <= num_steps` 的 chunk start。令 `num_steps` 表示 episode 中 action step 的数量，最后一个合法 start 是 `num_steps - C`。当 `start + C == num_steps` 时，该 transition 是 terminal transition，此时 **不读取** `obs[num_steps]`，避免越界；实现上固定为：

```python
end = start + chunk_length
is_terminal = end >= num_steps

if is_terminal:
    done = True
    next_x = torch.zeros_like(x)
    next_reference_chunk = torch.zeros_like(reference_chunk)
else:
    done = False
    next_x = encode_observation(end)
    next_reference_chunk = reference[end:end + chunk_length]
```

`done=True` 时，TD target 中的 bootstrap 项被 `(1-done)` 完全 mask 掉，因此 `next_x` 与 `next_reference_chunk` 的零值不会影响 target。

为了避免实现分歧，本文档禁止使用“最后一帧 observation 复制为 terminal next_x”这种写法。

### 4.3 TD target

每个样本保存 `reward_chunk`：

```text
R_t^C = sum_{k=0}^{C-1} gamma^k r_{t+k}
```

若 `done_{t+C}=1`：

```text
y = R_t^C
```

否则：

```text
y = R_t^C + gamma^C min(Q'_1(x_{t+C}, a'), Q'_2(x_{t+C}, a'))
```

其中：

```text
a' = clip(mu_{theta'}(x_{t+C}, tilde{a}'_{t+C:t+C+C-1}) + epsilon, -1, 1)
epsilon ~ clip(N(0, 0.02^2), -0.05, 0.05)
```

### 4.4 Actor objective

Actor 的 deterministic mean 用于 policy update：

```text
a_theta = mu_theta(x, ref_in)
```

其中：

```text
ref_in = 0          with probability p_drop
ref_in = tilde{a}   otherwise
```

BC regularizer 的有效系数：

```text
beta_eff = 0        if p_drop sample is active
beta_eff = beta     otherwise
```

actor loss：

```text
L_pi = mean(-Q_1(x, a_theta) + beta_eff * ||a_theta - tilde{a}||_2^2)
```

注意：即使 dropout 时 actor input reference 为零，regularizer target 仍然是原始 `tilde{a}`；但 `beta_eff=0`，所以该项不参与 loss。这避免了“把 reference 置零导致 actor 被强制贴近零动作”的错误。

---

## 5. 代码架构设计

新增目录：

```text
src/lerobot/policies/rlt/
  __init__.py
  configuration_rlt.py
  pi05_token_hook.py
  token_module.py
  actor_critic.py
  replay_buffer.py
  chunk_dataset.py
  td3_trainer.py
  modeling_rlt.py
  normalization.py
  rlt_types.py
  utils.py

src/lerobot/scripts/
  rlt_record.py
  rlt_process_dataset.py
  rlt_token_train.py
  rlt_warmup_collect.py
  rlt_online_train.py
  rlt_eval.py
  rlt_export.py

scripts/run_rlt_pipeline.sh

tests/rlt/
  test_chunk_dataset.py
  test_reference_dropout.py
  test_td_target.py
  test_token_module_shapes.py
  test_replay_buffer.py
```

### 5.1 `configuration_rlt.py`

```python
from dataclasses import dataclass, field


@dataclass
class RLTTokenConfig:
    vla_embedding_dim: int = 2048
    rl_token_dim: int = 2048
    encoder_hidden_dim: int = 4096
    encoder_layers: int = 3
    decoder_layers: int = 3
    decoder_heads: int = 8
    decoder_ffn_hidden_dim: int = 4096
    max_reconstruct_tokens: int = 256
    dropout: float = 0.0
    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    steps: int = 20000
    save_freq: int = 2000
    grad_clip_norm: float = 1.0
    dtype: str = "bfloat16"


@dataclass
class RLTActorCriticConfig:
    chunk_length: int = 10
    action_dim: int = 14
    proprio_dim: int = 14
    rl_token_dim: int = 2048
    actor_hidden_dims: tuple[int, int, int] = (1024, 1024, 1024)
    critic_hidden_dims: tuple[int, int, int] = (1024, 1024, 1024)
    actor_std: float = 0.05
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.999
    tau: float = 0.005
    target_noise_std: float = 0.02
    target_noise_clip: float = 0.05
    beta: float = 0.05
    reference_dropout_min: float = 0.05
    reference_dropout_max: float = 0.50
    reference_dropout_schedule_steps: int = 20000
    update_to_data_ratio: int = 5
    critic_updates_per_actor_update: int = 2
    batch_size: int = 256
    replay_capacity: int = 200000


@dataclass
class RLTDataConfig:
    control_hz: int = 50
    vla_horizon: int = 50
    chunk_length: int = 10
    stride: int = 2
    warmup_steps: int = 1000
    action_dim: int = 14
    proprio_dim: int = 14
    whole_episode_is_critical: bool = True


@dataclass
class RLTConfig:
    token: RLTTokenConfig = field(default_factory=RLTTokenConfig)
    rl: RLTActorCriticConfig = field(default_factory=RLTActorCriticConfig)
    data: RLTDataConfig = field(default_factory=RLTDataConfig)
    base_policy_type: str = "pi05"
    alpha_vla_finetune: float = 0.0
```

### 5.2 `pi05_token_hook.py`

```python
import torch
from torch import Tensor

from lerobot.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks


@torch.no_grad()
def extract_pi05_prefix_tokens(policy: PI05Policy, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Return frozen final-layer prefix token embeddings for RLT.

    The implementation must mirror the prefix path in PI05Pytorch.sample_actions:
    _preprocess_images -> embed_prefix -> make_att_2d_masks ->
    _prepare_attention_masks_4d -> paligemma_with_expert.forward.

    Returns:
        tokens: float32 tensor, shape [B, M, D].
        mask: bool tensor, shape [B, M], True for valid prefix tokens.
    """
    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)

    images, img_masks = policy._preprocess_images(batch)
    token_ids = batch[f"{OBS_LANGUAGE_TOKENS}"]
    token_mask = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images, img_masks, token_ids, token_mask
    )

    if (
        policy.model.paligemma_with_expert.paligemma.language_model.layers[0]
        .self_attn.q_proj.weight.dtype
        == torch.bfloat16
    ):
        prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_att_4d = policy.model._prepare_attention_masks_4d(prefix_att_2d_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    (prefix_out, _), _ = policy.model.paligemma_with_expert.forward(
        attention_mask=prefix_att_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=False,
    )

    return prefix_out.to(torch.float32), prefix_pad_masks.to(torch.bool)
```

实现约束：
- 该 hook 只读取 prefix final hidden states，不生成 action，不修改 KV cache，不改变 `PI05Pytorch.sample_actions`；
- 必须复用 `_preprocess_images`，不能假设存在 `prepare_images`；
- 必须构造与 `sample_actions` 一致的 4D attention mask 与 `prefix_position_ids`；
- `paligemma_with_expert.forward` 的返回值必须按 `([prefix_out, suffix_out], past_key_values)` 解包；
- 输出 token 固定为 `float32`，mask 固定为 `bool`；
- 如果需要把 hook 放进 `PI05Policy` 类，只能新增 `_extract_prefix_tokens_for_rlt` 私有只读方法，禁止修改现有 `predict_action_chunk` 的返回值与签名。

### 5.3 `token_module.py`

```python
import torch
import torch.nn as nn
from torch import Tensor


class ThreeLayerMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, activation: type[nn.Module] = nn.SiLU):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, hidden_dim),
            activation(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class RLTTokenEncoder(nn.Module):
    def __init__(self, token_dim: int = 2048, hidden_dim: int = 4096, out_dim: int = 2048):
        super().__init__()
        self.e_rl = nn.Parameter(torch.zeros(token_dim))
        nn.init.normal_(self.e_rl, std=0.02)
        self.mlp = ThreeLayerMLP(token_dim * 3, hidden_dim, out_dim)

    def forward(self, z: Tensor, mask: Tensor) -> Tensor:
        mask_f = mask.to(z.dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        z_mean = (z * mask_f).sum(dim=1) / denom

        z_masked = z.masked_fill(~mask.unsqueeze(-1), -1e9)
        z_max = z_masked.max(dim=1).values

        e = self.e_rl.unsqueeze(0).expand(z.shape[0], -1)
        return self.mlp(torch.cat([z_mean, z_max, e], dim=-1))


class RLTDecoderBlock(nn.Module):
    def __init__(self, dim: int = 2048, heads: int = 8, ffn_hidden_dim: int = 4096):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = ThreeLayerMLP(dim, ffn_hidden_dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

    def forward(self, y: Tensor, z_rl: Tensor, causal_mask: Tensor, key_padding_mask: Tensor | None) -> Tensor:
        h = self.norm1(y)
        h, _ = self.self_attn(
            h, h, h,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        y = y + h

        h = self.norm2(y)
        memory = z_rl.unsqueeze(1)
        h, _ = self.cross_attn(h, memory, memory, need_weights=False)
        y = y + h

        y = y + self.ffn(self.norm3(y))
        return y


class RLTTokenDecoder(nn.Module):
    def __init__(self, dim: int = 2048, layers: int = 3, heads: int = 8, ffn_hidden_dim: int = 4096):
        super().__init__()
        self.bos = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.bos, std=0.02)
        self.blocks = nn.ModuleList([RLTDecoderBlock(dim, heads, ffn_hidden_dim) for _ in range(layers)])
        self.out = nn.Linear(dim, dim)

    def forward_teacher_forcing(self, z_rl: Tensor, z_target: Tensor, mask: Tensor) -> Tensor:
        bsz, m, dim = z_target.shape
        bos = self.bos.view(1, 1, dim).expand(bsz, 1, dim)
        dec_in = torch.cat([bos, z_target[:, :-1].detach()], dim=1)

        causal_mask = torch.triu(
            torch.ones(m, m, device=z_target.device, dtype=torch.bool),
            diagonal=1,
        )
        key_padding_mask = ~mask

        y = dec_in
        for block in self.blocks:
            y = block(y, z_rl, causal_mask, key_padding_mask)
        return self.out(y)


def deterministic_uniform_subsample(z: Tensor, mask: Tensor, max_tokens: int) -> tuple[Tensor, Tensor]:
    """Subsample prefix tokens deterministically to keep token train/inference consistent."""
    m = z.shape[1]
    if m <= max_tokens:
        return z, mask
    idx = torch.linspace(0, m - 1, steps=max_tokens, device=z.device).round().long()
    return z.index_select(1, idx), mask.index_select(1, idx)


class RLTTokenModule(nn.Module):
    def __init__(self, max_reconstruct_tokens: int = 256):
        super().__init__()
        self.encoder = RLTTokenEncoder()
        self.decoder = RLTTokenDecoder()
        self.max_reconstruct_tokens = max_reconstruct_tokens

    def encode(self, z: Tensor, mask: Tensor) -> Tensor:
        z, mask = deterministic_uniform_subsample(z, mask, self.max_reconstruct_tokens)
        return self.encoder(z, mask)

    def reconstruction_loss(self, z: Tensor, mask: Tensor) -> Tensor:
        z = z.detach().to(torch.float32)
        z, mask = deterministic_uniform_subsample(z, mask, self.max_reconstruct_tokens)
        z_rl = self.encoder(z, mask)
        pred = self.decoder.forward_teacher_forcing(z_rl, z, mask)
        loss_per_token = ((pred - z) ** 2).mean(dim=-1)
        return (loss_per_token * mask.to(loss_per_token.dtype)).sum() / mask.sum().clamp_min(1)
```

### 5.4 `actor_critic.py`

```python
import torch
import torch.nn as nn
from torch import Tensor


def mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(last, h), nn.SiLU()])
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class RLTActor(nn.Module):
    def __init__(self, x_dim: int, chunk_dim: int, hidden_dims: tuple[int, ...], std: float):
        super().__init__()
        self.net = mlp(x_dim + chunk_dim, hidden_dims, chunk_dim)
        self.std = std

    def mean(self, x: Tensor, ref: Tensor) -> Tensor:
        return torch.tanh(self.net(torch.cat([x, ref], dim=-1)))

    def sample(self, x: Tensor, ref: Tensor, deterministic: bool = False) -> Tensor:
        mu = self.mean(x, ref)
        if deterministic:
            return mu
        noise = torch.randn_like(mu) * self.std
        return torch.clamp(mu + noise, -1.0, 1.0)


class RLTCritic(nn.Module):
    def __init__(self, x_dim: int, chunk_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        self.net = mlp(x_dim + chunk_dim, hidden_dims, 1)

    def forward(self, x: Tensor, a: Tensor) -> Tensor:
        return self.net(torch.cat([x, a], dim=-1)).squeeze(-1)


class RLTTwinCritic(nn.Module):
    def __init__(self, x_dim: int, chunk_dim: int, hidden_dims: tuple[int, ...]):
        super().__init__()
        self.q1 = RLTCritic(x_dim, chunk_dim, hidden_dims)
        self.q2 = RLTCritic(x_dim, chunk_dim, hidden_dims)

    def forward(self, x: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
        return self.q1(x, a), self.q2(x, a)
```

### 5.5 `rlt_types.py`

```python
from dataclasses import dataclass
from torch import Tensor


@dataclass
class RLTTransition:
    x: Tensor
    action_chunk: Tensor
    reference_chunk: Tensor
    reward_chunk: Tensor
    done: Tensor
    next_x: Tensor
    next_reference_chunk: Tensor
    is_intervention: Tensor
    episode_index: Tensor
    start_step: Tensor
```

### 5.6 `td3_trainer.py`

```python
import torch
import torch.nn.functional as F


def soft_update(src, tgt, tau: float) -> None:
    with torch.no_grad():
        for p, p_tgt in zip(src.parameters(), tgt.parameters(), strict=True):
            p_tgt.data.mul_(1.0 - tau).add_(tau * p.data)


def reference_dropout_probability(step: int, p_min: float, p_max: float, schedule_steps: int) -> float:
    if schedule_steps <= 0:
        return float(p_max)
    ratio = min(max(step / schedule_steps, 0.0), 1.0)
    return float(p_min + ratio * (p_max - p_min))


def apply_reference_dropout(ref, step: int, cfg):
    p = reference_dropout_probability(
        step,
        cfg.reference_dropout_min,
        cfg.reference_dropout_max,
        cfg.reference_dropout_schedule_steps,
    )
    mask = torch.rand(ref.shape[0], 1, device=ref.device) < p
    dropped_ref = torch.where(mask, torch.zeros_like(ref), ref)
    beta_eff = torch.where(
        mask.squeeze(1),
        torch.zeros(ref.shape[0], device=ref.device),
        torch.full((ref.shape[0],), cfg.beta, device=ref.device),
    )
    return dropped_ref, beta_eff, mask.squeeze(1)


@torch.no_grad()
def compute_td3_target(batch, actor_tgt, critic_tgt, cfg):
    # Target actor always receives the stored next reference. Reference dropout is
    # used only for online actor update, never for TD target computation.
    next_a = actor_tgt.sample(batch.next_x, batch.next_reference_chunk, deterministic=True)
    noise = torch.randn_like(next_a) * cfg.target_noise_std
    noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
    next_a = (next_a + noise).clamp(-1.0, 1.0)

    q1_t, q2_t = critic_tgt(batch.next_x, next_a)
    q_t = torch.minimum(q1_t, q2_t)

    return batch.reward_chunk + (1.0 - batch.done.float()) * (cfg.gamma ** cfg.chunk_length) * q_t


def update_critic(batch, actor_tgt, critic, critic_tgt, critic_optim, cfg):
    target = compute_td3_target(batch, actor_tgt, critic_tgt, cfg)
    q1, q2 = critic(batch.x, batch.action_chunk)
    loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)

    critic_optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
    critic_optim.step()
    return {"critic_loss": float(loss.detach())}


def update_actor(batch, actor, critic, actor_optim, global_actor_step: int, cfg):
    ref_in, beta_eff, dropout_mask = apply_reference_dropout(batch.reference_chunk, global_actor_step, cfg)
    a = actor.sample(batch.x, ref_in, deterministic=True)
    q = critic.q1(batch.x, a)

    # Eq. (5) uses squared L2 over the entire flattened action chunk.
    # Do not use mean over action dimensions unless beta is re-tuned.
    bc = ((a - batch.reference_chunk) ** 2).sum(dim=-1)
    loss = (-q + beta_eff * bc).mean()

    actor_optim.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    actor_optim.step()
    return {
        "actor_loss": float(loss.detach()),
        "actor_q": float(q.mean().detach()),
        "bc_loss": float(bc.mean().detach()),
        "ref_dropout_rate": float(dropout_mask.float().mean().detach()),
    }


def update_group(batch_sampler, actor, actor_tgt, critic, critic_tgt, actor_optim, critic_optim, cfg, global_actor_step: int):
    """One RLT update group: two critic updates, one actor update, then soft updates."""
    metrics = {}
    for critic_idx in range(cfg.critic_updates_per_actor_update):
        batch = batch_sampler()
        metrics[f"critic_{critic_idx}"] = update_critic(batch, actor_tgt, critic, critic_tgt, critic_optim, cfg)

    batch = batch_sampler()
    metrics["actor"] = update_actor(batch, actor, critic, actor_optim, global_actor_step, cfg)
    soft_update(actor, actor_tgt, cfg.tau)
    soft_update(critic, critic_tgt, cfg.tau)
    return metrics
```

固定训练语义：
- `target_noise_std=0.02` 与 `target_noise_clip=0.05` 都定义在 normalized action space；
- reference dropout 只作用于 actor update 的 online actor input；critic target、rollout 与 eval 永远提供 reference，不做 dropout；
- actor rollout 使用 stochastic actor，`std=0.05`；eval/export 使用 deterministic mean；
- replay size 小于 `batch_size=256` 时不执行任何 update；
- UTD=5 按新增 replay transition 数计数：每新增 `K` 条 replay transitions，执行 `5*K` 个 update groups；
- 一个 update group 固定为 2 次 critic update + 1 次 actor update + target soft update。

---

## 6. Dataset 与 replay buffer 设计

### 6.1 raw recording：沿用仓库现有格式

`rlt-record`、`rlt-warmup-collect`、`rlt-online-train` 的 raw 轨迹记录必须基于现有 `TrainRawEpisodeRecorder` 语义，不新增破坏性字段。按键语义固定为仓库现有风格：

| 按键 | 行为 |
|---|---|
| `R` | resume / policy segment |
| `V` | VR / human takeover segment |
| `D` | 结束当前 episode，等待成功/失败标签 |
| `0` | 标记 failure 并保存 episode |
| `1` | 标记 success 并保存 episode |
| `2` | abandon，删除当前 episode |

每个 raw episode 使用现有布局：

```text
episode_0000/
  meta.json
  segments/
    segment_0000_policy/
      meta.json
      actions.json
      states.json
      images/base/frame_000000.png
      images/left_wrist/frame_000000.png
      images/right_wrist/frame_000000.png
    segment_0001_vr/
      meta.json
      actions.json
      states.json
      images/...
```

每个 segment 的 `meta.json` 只要求现有字段：

```json
{
  "source": "policy",
  "dt_s": 0.02
}
```

或：

```json
{
  "source": "vr",
  "dt_s": 0.02
}
```

每个 episode 的 `meta.json` 使用现有字段，并且 `episode_success` 必须最终被标为 `0` 或 `1`：

```json
{
  "task": "Fold the towel and put it on the edge of the table",
  "dt_s": 0.02,
  "fps": 50,
  "action_keys": ["left_arm_joint_0", "...", "right_arm_joint_6"],
  "camera_names": ["base", "left_wrist", "right_wrist"],
  "collector_policy_id_policy": "policy",
  "collector_policy_id_human": "human",
  "episode_success": 1,
  "has_vr_takeover": true
}
```

RLT 不要求在 raw 中增加 `rlt_reference_action`、`rlt_action_source`、`rlt_chunk_boundary` 等字段。RLT 的 reference、next reference、chunk 起点、reward chunk 等只写入独立 replay buffer。这样可以保证现有 ARX5 raw cleanup、merge、prune、conversion、ACP 与 Value Train 流程不被破坏。

### 6.2 LeRobot conversion：沿用现有 complementary fields

`rlt-process-dataset` 读取 raw root，调用或复用现有 ARX5 raw-to-LeRobot conversion 逻辑，输出 LeRobot dataset。它必须兼容专家数据、warmup 数据、online RL 数据与 intervention 数据，但不改变默认 schema。

LeRobot features 中继续使用：

```text
complementary_info.policy_action       shape=(14,), dtype=float32
complementary_info.is_intervention     shape=(1,),  dtype=float32
complementary_info.state               shape=(1,),  dtype=float32
complementary_info.collector_policy_id shape=(1,),  dtype=string
```

转换规则固定为仓库现有方式：

```text
source == "vr":
  action = human / VR action
  complementary_info.is_intervention = 1.0
  complementary_info.policy_action = zeros(14)
  complementary_info.collector_policy_id = collector_policy_id_human

source == "policy":
  action = policy-executed action
  complementary_info.is_intervention = 0.0
  complementary_info.policy_action = action
  complementary_info.collector_policy_id = collector_policy_id_policy
```

`episode_success` 的处理固定为：

```text
raw meta.json: 0 / 1
LeRobot episode metadata: "failure" / "success"
RLT reward construction: "success" -> 1.0, "failure" -> 0.0
```

发现 raw `episode_success=None` 时，RLT 默认直接报错。只有显式传入 `--skip-missing-success` 时才允许跳过，但 RLT 标准训练命令中不使用该选项。失败 episode 必须保留，因为 TD learning 需要失败数据塑造低价值区域。

### 6.3 RLT replay buffer：独立保存 RL 必需字段

RLT replay buffer 不等同于 LeRobot dataset。它是 TD3 learner 的训练缓存，固定保存 flattened normalized chunk transition。标准路径中，`rlt-warmup-collect` 与 `rlt-online-train` 在真机采集时直接写 replay；`rlt-process-dataset` 只负责专家数据与 token 训练，不负责 warmup/online replay 的主路径构建。

Replay root 固定布局：

```text
${RLT_BUFFER_ROOT}/
  meta.json
  transitions.npz
  index.jsonl
  checkpoints/
    replay_state.json
```

`meta.json`：

```json
{
  "format": "rlt_replay_v1",
  "action_dim": 14,
  "proprio_dim": 14,
  "rl_token_dim": 2048,
  "x_dim": 2062,
  "chunk_length": 10,
  "chunk_dim": 140,
  "stride": 2,
  "gamma": 0.999,
  "action_space": "normalized_quantile_minus1_plus1",
  "whole_episode_is_critical": true
}
```

每条 transition 的字段固定为：

```text
x:                    [2062] float32  # concat(z_rl, proprio)
action_chunk:         [140]  float32  # normalized, clipped, actually executed action
reference_chunk:      [140]  float32  # normalized VLA/human reference used by actor regularizer
reward_chunk:         []     float32
done:                 []     bool
next_x:               [2062] float32
next_reference_chunk: [140]  float32
is_intervention:      []     bool     # chunk 内任意 step 为 intervention 即 True
episode_index:        []     int64
start_step:           []     int64
```

必须保存 `x` 和 `next_x`，即已经提取好的 `z_rl + proprio`，而不是在 learner update 时重复从图像提取 token。这样 online learner 不会被 VLA 前向计算拖慢。

### 6.4 reference 构造规则

RLT learner 只从 replay 读取 `reference_chunk`，不直接从 LeRobot complementary fields 读取 reference。不同数据来源的写入规则固定为：

| 数据来源 | raw source | 实际执行 action | replay reference |
|---|---|---|---|
| expert demonstration | `vr` 或人工采集 | human action | human action |
| warmup | `policy` | VLA action | VLA action |
| online actor | `policy` | actor action after safety clipping | VLA sampled reference |
| human intervention during online | `vr` | human action | human action |

如果 online actor chunk 中途发生 human takeover，则按 step 构造混合 chunk：

```text
未介入 step: action_step = actor_executed_step, reference_step = VLA_reference_step
介入 step:   action_step = human_step,          reference_step = human_step
```

chunk-level `is_intervention=True` 当且仅当该 chunk 内至少一个 step 来自 `source="vr"`。

人类介入结束后，必须丢弃当前 actor/VLA chunk queue；下一控制周期从新 observation 重新采样 VLA reference、重新提取 `z_rl`、重新采样 actor chunk。

### 6.5 Chunk subsampling

核心逻辑：

```python
def make_chunk_starts(num_steps: int, chunk_length: int = 10, stride: int = 2) -> list[int]:
    if num_steps < chunk_length:
        return []
    starts = list(range(0, num_steps - chunk_length + 1, stride))
    last_start = num_steps - chunk_length
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts
```

例如 `num_steps=25,C=10,stride=2`：

```text
[0, 2, 4, 6, 8, 10, 12, 14, 15]
```

最后一个 start `15` 对应 action indices `15..24`，是 terminal chunk；构造 transition 时 `done=True`，`next_x=zeros_like(x)`，`next_reference_chunk=zeros_like(reference_chunk)`，不读取 `obs[25]`。

### 6.6 reward chunk 构造

```python
def episode_success_to_float(label_or_int) -> float:
    if label_or_int in (1, "1", "success"):
        return 1.0
    if label_or_int in (0, "0", "failure"):
        return 0.0
    raise ValueError(f"Invalid episode_success: {label_or_int!r}")


def make_reward_chunk(start: int, chunk_length: int, episode_len: int, episode_success, gamma: float) -> float:
    success = episode_success_to_float(episode_success)
    reward = 0.0
    terminal_index = episode_len - 1
    for k in range(chunk_length):
        idx = start + k
        if idx == terminal_index:
            reward += (gamma ** k) * success
    return reward
```

只在 terminal step 给 reward；非 terminal 全 0。这样成功 episode 的终端奖励会通过 TD bootstrapping 逐步影响更早 chunk；失败 episode 的所有 chunk 目标只由 bootstrapped value 决定，最终趋向低值。

### 6.7 action normalization 与 safety clipping

RLT 的 actor/critic 全部在 normalized action space 中训练与预测。使用 LeRobot `stats.json` 中 action 的 quantile 统计：

```text
a_norm = 2 * (a - q01) / (q99 - q01 + eps) - 1
a_norm = clip(a_norm, -1, 1)
```

执行真机前 inverse：

```text
a = (a_norm + 1) / 2 * (q99 - q01 + eps) + q01
```

使用 q01/q99 而不是 min/max，是为了避免极端 teleop 抖动导致 action scale 过大。

真机执行前必须复用现有 ARX5 脚本中的安全限制：
- 关节范围限制；
- 单步动作变化限制；
- safe-mode 下不真正下发电机命令，只写 dry-run record / replay。

Replay 中的 `action_chunk` 必须保存 **实际执行后的 clipped action** 再 normalize 的结果，而不是 actor 原始输出。actor 原始输出可以作为 debug 日志保存，但不参与 TD target。否则 critic 会学习未实际执行过的动作，导致 off-policy target 错位。

---

## 7. Online training 流程

### 7.1 Warmup

warmup 使用 base VLA，不使用 actor。它既写现有 raw record，也同步写 RLT replay buffer，保证 Algorithm 1 中 “pre-fill replay buffer B” 形成闭环。

每个 warmup chunk boundary：

```text
tilde_a = pi_vla(s_t)                         # [H,14], physical action space
z_rl = token_module.encode(vla_tokens)
x_t = concat(z_rl, proprio_t)

executed_action = tilde_a[:C]
reference_action = tilde_a[:C]
action_source = "policy"
```

执行 `C=10` 步后，读取 chunk 末端 observation。若 episode 未终止，则计算：

```text
next_tilde_a = pi_vla(s_{t+C})[:C]
next_z_rl = token_module.encode(vla_tokens_{t+C})
next_x = concat(next_z_rl, proprio_{t+C})
done = False
```

若 episode 已终止，则：

```text
next_reference_chunk = zeros(140)
next_x = zeros(2062)
done = True
```

随后写入 replay transition。`rlt-warmup-collect` 完成后，`${RLT_BUFFER_ROOT}` 中必须已经存在可供 `rlt-online-train` 直接读取的 replay。

### 7.2 Online rollout

warmup 后，online train 使用 stochastic actor 采集数据：

```text
tilde_a = pi_vla(s_t)
z_rl = token_module.encode(vla_tokens)
x_t = concat(z_rl, proprio)

ref_norm = normalize(tilde_a[:C])
a_actor_norm = actor.sample(x_t, ref_norm, deterministic=False)
a_actor = inverse_normalize(a_actor_norm)
a_actor = safety_clip(a_actor)
execute a_actor for C steps
```

如果没有人介入：

```text
executed_action = clipped_actor_action
reference_action = VLA_reference_action
raw source = "policy"
is_intervention = 0
```

如果人介入：

```text
executed_action = human_action
reference_action = human_action
raw source = "vr"
is_intervention = 1
```

如果一个 chunk 中前半段由 actor 执行、后半段由 human 执行，则 replay 中按 step 混合保存 executed action 与 reference；raw 中仍按现有 recorder 逻辑切 segment，`source=policy` 与 `source=vr` 分段保存。

### 7.3 Replay append 与 update scheduling

每次采集完成一个物理 chunk 后，先根据 stride=2 从新数据中生成若干 replay transitions。令新增 transition 数为 `K`，则执行：

```text
for _ in range(5 * K):
    update critic
    update critic
    update actor
    soft update actor target
    soft update critic target
```

这一定义固定了：
- UTD ratio = 5，计数对象是新增 replay transition 数；
- 每个 update group = 2 次 critic update + 1 次 actor update；
- critic:actor update ratio = 2:1；
- target networks 每个 update group soft update 一次。

如果 replay size `< batch_size`，不执行任何 update，只继续采集。

如果开发者采用异步 collector + learner：
- collector 只写 raw 与 replay；
- learner 读取 replay；
- learner 记录已经消费到的 `num_seen_replay_transitions`；
- learner 每看到 replay 增长 `K` 条 transition，就补足 `5*K` 个 update groups；
- checkpoint 中记录 `num_seen_replay_transitions`、`num_update_groups`、`num_actor_updates`、`num_critic_updates`，断点恢复时不重复 update。

### 7.4 Checkpoint

每 `1000` actor updates 保存：

```text
outputs/rlt/<task>/online/checkpoints/
  step_00001000/
    actor.pt
    critic.pt
    actor_target.pt
    critic_target.pt
    optim_actor.pt
    optim_critic.pt
    replay_state.json
    rlt_config.json
    stats.json
```

`last/` 为软链接或复制目录。

---

## 8. 命令行入口与执行命令

所有命令必须写入 `pyproject.toml`：

```toml
[project.scripts]
rlt-record="lerobot.scripts.rlt_record:main"
rlt-process-dataset="lerobot.scripts.rlt_process_dataset:main"
rlt-token-train="lerobot.scripts.rlt_token_train:main"
rlt-warmup-collect="lerobot.scripts.rlt_warmup_collect:main"
rlt-online-train="lerobot.scripts.rlt_online_train:main"
rlt-eval="lerobot.scripts.rlt_eval:main"
rlt-export="lerobot.scripts.rlt_export:main"
```

### 8.1 环境变量

```bash
cd /mnt/data/lhm/Evo-RL
conda activate evo-rl
export PYTHONPATH=$PWD/src:$PYTHONPATH

export RLT_TASK_NAME=arx5_towel_rlt_v1
export RLT_REPO_ID=local/arx5_towel_rlt_v1
export RLT_RAW_ROOT=/mnt/data/dataset/raw/${RLT_TASK_NAME}
export RLT_LEROBOT_ROOT=/mnt/data/dataset/lerobot/${RLT_TASK_NAME}
export RLT_BUFFER_ROOT=/mnt/data/dataset/rlt_buffer/${RLT_TASK_NAME}
export RLT_OUTPUT_ROOT=$PWD/outputs/rlt/${RLT_TASK_NAME}

export RLT_VLA_PATH=lerobot/pi05_base
export CUDA_VISIBLE_DEVICES=0
```

### 8.2 专家数据采集

```bash
rlt-record \
  --mode expert \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --record-dir ${RLT_RAW_ROOT}/expert \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --control-hz 50 \
  --vla-horizon 50 \
  --execution-horizon 10 \
  --safe-mode
```

### 8.3 raw 转 LeRobot

```bash
rlt-process-dataset \
  --raw-record-dir ${RLT_RAW_ROOT}/expert \
  --output-root ${RLT_LEROBOT_ROOT}/expert \
  --repo-id ${RLT_REPO_ID}_expert \
  --action-dim 14 \
  --state-dim 14 \
  --overwrite
```

### 8.4 训练 RL Token

`rlt-token-train` 固定只使用 expert split，不使用 warmup、online actor 或 intervention replay 数据。

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --mixed_precision=bf16 \
  -m lerobot.scripts.rlt_token_train \
  --dataset.repo_id ${RLT_REPO_ID}_expert \
  --dataset.root ${RLT_LEROBOT_ROOT}/expert \
  --policy.type pi05 \
  --policy.pretrained_path ${RLT_VLA_PATH} \
  --token.rl-token-dim 2048 \
  --token.encoder-hidden-dim 4096 \
  --token.encoder-layers 3 \
  --token.decoder-layers 3 \
  --token.decoder-heads 8 \
  --token.decoder-ffn-hidden-dim 4096 \
  --token.max-reconstruct-tokens 256 \
  --batch-size 16 \
  --steps 20000 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --grad-clip-norm 1.0 \
  --save-freq 2000 \
  --output-dir ${RLT_OUTPUT_ROOT}/token \
  --wandb.enable true \
  --wandb.disable_artifact true
```

### 8.5 Warmup collect

`rlt-warmup-collect` 必须同时写 raw record 与 `${RLT_BUFFER_ROOT}` replay；该命令结束后，`rlt-online-train` 可以直接从 `${RLT_BUFFER_ROOT}` 读取 warmup replay。

```bash
rlt-warmup-collect \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --record-dir ${RLT_RAW_ROOT}/warmup \
  --replay-root ${RLT_BUFFER_ROOT} \
  --warmup-steps 1000 \
  --stride 2 \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --control-hz 50 \
  --vla-horizon 50 \
  --chunk-length 10 \
  --safe-mode
```

### 8.6 Online RL train

```bash
CUDA_VISIBLE_DEVICES=0 rlt-online-train \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --replay-root ${RLT_BUFFER_ROOT} \
  --record-dir ${RLT_RAW_ROOT}/online \
  --output-dir ${RLT_OUTPUT_ROOT}/online \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --control-hz 50 \
  --vla-horizon 50 \
  --chunk-length 10 \
  --stride 2 \
  --gamma 0.999 \
  --warmup-steps 1000 \
  --max-episodes 1000 \
  --replay-capacity 200000 \
  --batch-size 256 \
  --min-replay-size 256 \
  --update-to-data-ratio 5 \
  --critic-updates-per-actor-update 2 \
  --actor-hidden-dims 1024 1024 1024 \
  --critic-hidden-dims 1024 1024 1024 \
  --actor-std 0.05 \
  --actor-lr 3e-4 \
  --critic-lr 3e-4 \
  --target-tau 0.005 \
  --target-noise-std 0.02 \
  --target-noise-clip 0.05 \
  --beta 0.05 \
  --reference-dropout-min 0.05 \
  --reference-dropout-max 0.50 \
  --reference-dropout-schedule-steps 20000 \
  --save-freq 1000 \
  --safe-mode
```

### 8.7 Evaluation

```bash
rlt-eval \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --actor-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/actor.pt \
  --stats-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/stats.json \
  --episodes 50 \
  --deterministic true \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --control-hz 50 \
  --vla-horizon 50 \
  --chunk-length 10 \
  --record-dir ${RLT_RAW_ROOT}/eval \
  --safe-mode
```

### 8.8 Export

```bash
rlt-export \
  --policy-path ${RLT_VLA_PATH} \
  --token-path ${RLT_OUTPUT_ROOT}/token/checkpoints/last/rlt_token.pt \
  --actor-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/actor.pt \
  --config-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/rlt_config.json \
  --stats-path ${RLT_OUTPUT_ROOT}/online/checkpoints/last/stats.json \
  --output-dir ${RLT_OUTPUT_ROOT}/exported_rlt_policy
```

---

## 9. 实现细节：避免破坏原功能

### 9.1 不改原 policy registry 行为

不要把 `rlt` 伪装成 `pi05`。新增 RLT policy wrapper：

```python
class RLTPolicy(nn.Module):
    def __init__(self, vla_policy, token_module, actor, normalizer):
        ...
```

但训练 token 和在线 RL 入口使用独立脚本，不需要走 `lerobot-train`。

### 9.2 不改 SAC/HIL-SERL

虽然 RLT 使用 TD3 风格 actor-critic，但不要复用并修改现有 SAC 文件。原因：
- SAC 可能被 HIL-SERL 或其他 pipeline 使用；
- RLT 的 action 是 chunk，SAC 通常是 step action；
- RLT actor conditioned on VLA reference，语义不同；
- RLT critic target 与 reference action buffer 绑定。

因此，RLT 的 `actor_critic.py`、`td3_trainer.py` 独立实现。

### 9.3 `PI05Policy` hook 只读

只允许新增：
- private read-only token extraction 方法；
- 不改变任何已有函数 signature；
- 不改变 forward loss；
- 不改变 inference 输出。

### 9.4 Dataset 向后兼容

RLT 不改变现有 LeRobot schema。老数据与新数据都按以下规则进入 RLT replay：
- expert dataset：若 `is_intervention=1` 或来源为 human/VR，则 `reference = action`；
- warmup dataset：`reference = action`，因为执行动作就是 VLA 动作；
- online actor 数据：标准流程直接从 collector 写入 replay 中的 VLA reference；若从 raw/LeRobot 离线重建，必须显式 `--recompute-reference-with-vla true`；
- intervention 数据：`reference = action`，即 human action。

禁止为了 RLT 修改现有 `complementary_info.policy_action`、`complementary_info.is_intervention`、`complementary_info.collector_policy_id` 的语义。

---

## 10. 开发步骤

### Step 1：添加配置与类型

实现：
```text
configuration_rlt.py
rlt_types.py
normalization.py
```

验收：
- `python -m compileall src/lerobot/policies/rlt`
- dataclass 默认参数与本文档一致。

### Step 2：实现 PI05 token hook

实现：
```text
pi05_token_hook.py
```

验收：
- 输入 batch 可正常返回 `[B,M,2048]` token；
- `policy.predict_action_chunk` 输出不变；
- hook 前后随机种子相同的 VLA action 输出一致。

### Step 3：实现 token module

实现：
```text
token_module.py
```

验收：
- `test_token_module_shapes.py`：
  - input `[2,128,2048]`，mask `[2,128]`；
  - `encode` 输出 `[2,2048]`；
  - loss 是 scalar；
  - backward 后 VLA token 无梯度，token module 有梯度。

### Step 4：实现 token training script

实现：
```text
rlt_token_train.py
```

功能：
- 加载 LeRobot dataset；
- 加载 pi05；
- 冻结 pi05；
- 提取 token；
- teacher forcing reconstruction；
- 保存 checkpoint。

验收：
- 100 step smoke test loss 下降；
- checkpoint 可 reload；
- reload 后 `encode` 输出确定。

### Step 5：实现 chunk dataset

实现：
```text
chunk_dataset.py
```

验收：
- stride=2；
- terminal reward 只在最后 step；
- intervention reference 替换正确；
- `T=25,C=10` starts 等于 `[0,2,4,6,8,10,12,14,15]`；
- start=15 的 terminal chunk 不读取 `obs[25]`，`done=True` 且 bootstrap 被 mask。

### Step 6：实现 actor critic + TD3 trainer

实现：
```text
actor_critic.py
td3_trainer.py
replay_buffer.py
```

验收：
- actor 输出 `[B,140]`；
- twin critic 输出 `[B]`；
- dropout 时 `beta_eff=0`；
- critic:actor update ratio 为 2:1；
- UTD ratio 为 5。

### Step 7：实现真机 warmup 与 online train

实现：
```text
rlt_warmup_collect.py
rlt_online_train.py
```

验收：
- safe-mode 下可不执行电机，只写 dry-run record；
- 真机执行时 raw 按现有 `source=policy|vr`、`actions.json`、`states.json`、`images/` 保存；
- replay 中每个 chunk 保存 `x/action_chunk/reference_chunk/reward_chunk/done/next_x/next_reference_chunk`；
- episode_success 不允许为空；
- replay buffer 可以边采集边训练。

### Step 8：实现 eval/export

实现：
```text
rlt_eval.py
rlt_export.py
```

验收：
- 50 episode 统计 success rate、mean episode length、throughput；
- exported policy 可以单独加载并真机执行。

---

## 11. 测试计划

### 11.1 单元测试

```bash
pytest tests/rlt/test_token_module_shapes.py
pytest tests/rlt/test_chunk_dataset.py
pytest tests/rlt/test_reference_dropout.py
pytest tests/rlt/test_td_target.py
pytest tests/rlt/test_replay_buffer.py
```

关键断言：

```python
assert beta_eff[dropout_mask].eq(0).all()
assert starts == [0, 2, 4, 6, 8, 10, 12, 14, 15]
assert q_target.shape == (batch_size,)
assert actor_action.min() >= -1 and actor_action.max() <= 1
```

### 11.2 离线 smoke test

用 2-3 条专家 episode：
1. `rlt-process-dataset`；
2. `rlt-token-train --steps 100`；
3. `rlt-online-train --dry-run --max-episodes 2`；
4. `rlt-eval --dry-run --episodes 2`。

### 11.3 真机验收指标

每轮训练记录：
- success rate；
- throughput：每 10 分钟成功次数；
- episode length median；
- intervention rate；
- actor action 与 VLA reference 的 L2 distance；
- critic target mean/std；
- Q1-Q2 gap；
- reference dropout actual rate；
- replay 中 success/failure episode 数量。

最低通过标准：
- warmup 与 online 数据均可转换为 LeRobot；
- 成功/失败 episode 都进入 replay；
- intervention 数据 reference 替换正确；
- online training 不导致 action 超出 joint/action 安全范围；
- 50 episode eval 输出完整指标 JSON。

---

## 12. 常见错误与排查

### 12.1 误把 dropout 后的零 reference 用于 BC loss

错误写法：

```python
bc = ((actor_action - dropped_ref) ** 2).sum(dim=-1)
```

正确写法：

```python
bc = ((actor_action - original_ref) ** 2).sum(dim=-1)
loss = (-q + beta_eff * bc).mean()
```

dropout 样本 `beta_eff=0`。

### 12.2 人类介入数据仍使用 VLA reference

错误：
```text
介入 step: action = human, reference = vla
```

正确：
```text
介入 step: action = human, reference = human
raw / LeRobot: source="vr", complementary_info.is_intervention=1.0
replay: reference_step = action_step
```

本工程不通过新增 LeRobot 字段解决该问题，而是在 RLT replay 构造时按 `is_intervention` / `source="vr"` 将 reference 替换为 human action。否则 actor 会被 regularizer 拉回 VLA，而不是学习 intervention 的纠正动作。

### 12.3 用完整 H=50 训练 actor

RLT actor 固定输出 C=10，不输出 H=50。VLA 可以预测 H=50，但 RL 只截取前 10 步，保证更高反应性。

### 12.4 忘记冻结 VLA

必须在 token train 与 online RL 中执行：

```python
policy.eval()
for p in policy.parameters():
    p.requires_grad_(False)
```

并用 `torch.no_grad()` 提取 VLA action/reference 与 prefix tokens。

### 12.5 把 episode-level reward 均匀分给每个 step

不要这么做。本工程用 sparse terminal reward：
- 成功 episode 终点 reward=1；
- 其他 step reward=0；
- TD backup 将成功信号传播到早期 chunk。

### 12.6 忽略失败数据

失败数据必须保留。否则 critic 学不到低价值区域，actor 容易过度乐观。

---

## 13. 与论文差异说明

本实现尽量还原 RL Token，但有以下明确差异：

1. 论文基础模型为 `π0.6`，本工程使用开源可用的 `π0.5`。
2. 论文 RL token encoder/decoder 是 transformer，本工程按需求将 encoder 改为 3 层 MLP，decoder 保留 causal attention + teacher forcing，并在 decoder FFN 中使用 3 层 MLP。
3. 论文可选地同时微调 VLA，本工程固定 `alpha=0`，不实现 VLA fine-tuning。
4. 论文主要优化 critical phase，本工程将整条 episode 视为 critical phase，不实现 phase switch。
5. 论文允许 base VLA 执行非 critical phase，本工程在线与评估均使用 RLT policy 接管完整 episode。
6. 论文真机任务为 screw / zip tie / Ethernet / charger，本工程面向 ARX5 现有真机任务与数据结构。

这些差异均来自本复现的工程约束，不是遗漏。

---

## 14. 最终交付清单

开发完成后应提交：

```text
src/lerobot/policies/rlt/
src/lerobot/scripts/rlt_*.py
scripts/run_rlt_pipeline.sh
tests/rlt/
docs/rlt.md 或 rlt.md
```

并保证：

```bash
ruff check src/lerobot/policies/rlt src/lerobot/scripts/rlt_*.py tests/rlt
pytest tests/rlt
python -m compileall src/lerobot/policies/rlt src/lerobot/scripts/rlt_*.py
```

最终真机运行顺序：

```bash
rlt-record
rlt-process-dataset
rlt-token-train
rlt-warmup-collect  # 同步写入 warmup replay
rlt-online-train    # 读取 warmup replay 并继续边采集边训练
rlt-eval
rlt-export
```

所有命令均以 `rlt-` 为前缀，严格对应 RLT 的 Algorithm 1：先训练 RL token，再 warmup，随后循环采集 chunk、存入 replay、按 TD3 更新 critic/actor。

---

## 15. 一页版实现摘要

RLT 在 Evo-RL 中的最小正确实现是：

1. 从 `PI05Policy` 中只读提取 final-layer prefix token embeddings。
2. 用 3 层 MLP encoder 生成 `z_rl`。
3. 用 causal decoder + teacher forcing 重构 VLA token，训练 RL token module。
4. 冻结 VLA 与 token module。
5. 每个真机 chunk boundary：
   - VLA 给 reference chunk；
   - token module 给 `z_rl`；
   - actor 输入 `(z_rl, proprio, reference)` 输出 10-step action chunk；
   - 真机执行；
   - raw 按现有 ARX5 格式保存 executed action、success/failure、intervention segment；
   - replay 独立保存 executed action chunk、reference chunk、next reference、done 与 reward。
6. replay 中按 stride=2 构造 chunk transitions。
7. TD3 训练：
   - twin critic；
   - target networks；
   - target smoothing；
   - 2 critic updates per actor update；
   - UTD=5；
   - actor loss 为 `-Q + beta||a-reference||^2`；
   - reference dropout 时 reference 输入置零且 `beta=0`。
8. 50 episode 真机评估 success rate 与 throughput。

只要以上 8 点全部满足，便是本文档定义下的 RL Token 复现版本。

