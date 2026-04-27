# 在 Evo-RL pipeline 分支上复现 RL Token 的工程文档

> 目标：在不破坏 Evo-RL 原有 ARX5 数据采集、数据处理、LeRobotDataset 格式、pi05 SFT/value/ACP 流程的前提下，新增一套严格围绕 `rlt-collect`、`rlt-token-train`、`rlt-policy-train` 的 RL Token（RLT）复现实现。本文档面向开发交付，包含算法、数学定义、数据字段约定、模块设计、关键类/函数、命令流程和默认超参数。

---

## 0. 最终结论与实现边界

本工程应当 **只新增 RLT 相关模块与三个入口命令**，不改动现有 ARX5 raw 数据格式，不改动 LeRobotDataset schema，不新增数据处理、合并、batch 生成的离线脚本。现有仓库已经具备以下可复用能力：

1. 真机 base VLA 采集：`lerobot.scripts.lerobot_arx5_dual_infer` 已经支持 `--raw-train-record-dir`，并通过键盘 `S/R/D/0/1/2/V` 完成 raw episode 录制、成功/失败标注与 VR 人类接管。
2. Raw 数据处理：`process_arx5_raw_train_dataset` 已经串联 `merge_arx5_raw_train_segments`、`prune_arx5_raw_train_missing_success`、`convert_arx5_raw_train_to_lerobot_dataset`。
3. LeRobotDataset 合并：`lerobot-edit-dataset --operation.type=merge` 已经能合并 expert、warm-up、online RL 数据集。
4. 数据字段：转换后的数据集中已有 `episode_success`、`complementary_info.is_intervention`、`complementary_info.policy_action`、`complementary_info.collector_policy_id` 等字段，可以直接用于 RLT replay 动态构造。

因此，本工程只实现：

```text
rlt-collect       # 真机 RLT 采集 / 最终评测入口
rlt-token-train   # RL token encoder-decoder 训练入口
rlt-policy-train  # TD3-style actor-critic 训练入口
```

所有 online RL 循环由人工在 shell 中重复执行命令决定，不实现后台异步训练，不实现自动 loop，不实现 LIBERO，不实现 critical/full phase 切换，不实现 base VLA 与 RL policy 的阶段切换；本项目把 **整个 episode 都视为 critical phase**。

---

## 1. 用户需求约束逐条落实

### 1.1 模型与算法约束

| 编号 | 需求 | 本工程的确定实现 |
|---|---|---|
| 1 | RL Token Encoder 和 Decoder 都使用 3 层，Decoder 用 causal attention + teacher forcing | `RLTokenModule` 中 encoder 使用 `num_encoder_layers=3`，decoder 使用 `num_decoder_layers=3`，decoder 输入为 `[z_rl, \bar z_{1:i-1}]`，训练时一次性 teacher-forcing，使用严格 causal mask。 |
| 2 | π0.6 未开源，使用 π0.5 权重 | Base VLA 固定使用 Evo-RL 已支持的 `policy.type=pi05` 和 `--base-policy-path` 指向的 pi05 checkpoint，例如 `lerobot/pi05_base` 或任务 SFT checkpoint。 |
| 3 | 训练 RL Token Transformer 时冻结 VLA | `rlt-token-train` 中 base VLA 全部 `requires_grad=False`，只训练 `RLTokenModule`；不实现 VLA SFT 或 LoRA 微调。 |
| 4 | 数据集、模型和 Evo-RL 兼容，成功失败、人类干预等字段复用原仓库 | Replay 从 merged LeRobotDataset 动态读取 `episode_success` 和 `complementary_info.is_intervention`；raw 录制和转换继续用原 ARX5 脚本。 |
| 5 | critic 使用 TD3 风格，包括 two critic updates per actor update 和 update-to-data ratio 5 | 实现 twin Q critics、target actor、target critics、min-Q target、Polyak update；每 2 次 critic update 更新 1 次 actor；每次 `rlt-policy-train` 根据新增 replay chunk 数执行 `5 × 新增chunk数` 个 critic update。 |
| 6 | reference action dropout 比例从小到大递增，dropout 生效时 beta=0，不影响 loss | `dropout_prob` 从 0.1 线性增至 0.5；reference 被置零的样本上 `beta_eff=0`，即不计算 BC regularizer。 |
| 7 | Subsampling Action Chunks stride=2 | replay start indices 按 episode 内 frame index `0,2,4,...` 构造，并强制包含 `L-C` 的最后一个 terminal chunk。 |
| 8 | 步骤命令均以 `rlt-` 为前缀，严格按 Algorithm 1 | 新增 `rlt-collect`、`rlt-token-train`、`rlt-policy-train`；warm-up 仍用原 ARX5 base VLA 命令采集，因为 warm-up 在 Algorithm 1 中是 base policy 数据预填充。 |
| 9 | 使用真机，不用 LIBERO | `rlt-collect` 复用 ARX5 双臂 runtime；不接入模拟环境。 |
| 10 | 全流程视为 critical phase | 从 episode 第 0 帧到终止帧全部参与 replay；不实现 handover phase。 |
| 11 | 忽略异步训练和真机执行 | 采用 “采集一轮数据 → 处理并 merge → 训练” 的同步离线循环。 |
| 12 | 完全使用原有 ARX5 数据采集、处理、人类干预、数据格式 | 不新增数据转换脚本，不修改 raw/LeRobot schema；RLT 特征和 replay batch 运行时动态构造。 |
| 13 | 只围绕三个 RLT 逻辑实现 | 只新增三个 console scripts 和其依赖的 `lerobot.rlt.*` 模块。 |

---

## 2. RLT 在本文档中的固定默认超参数

为保证开发实现确定、唯一，所有未由用户直接指定的参数固定如下。

### 2.1 RL token module

```yaml
rl_token:
  d_model: 2048
  num_encoder_layers: 3
  num_decoder_layers: 3
  num_heads: 8
  dim_feedforward: 4096
  dropout: 0.1
  activation: gelu
  layer_norm_eps: 1.0e-5
  token_train_steps: 10000
  token_batch_size: 8
  token_lr: 1.0e-4
  token_weight_decay: 1.0e-4
  token_grad_clip_norm: 1.0
  token_scheduler: cosine
  token_warmup_steps: 500
  drop_language_embeddings: true
```

说明：π0.5 的 VLM hidden size 为 2048，因此 RL token 维度固定为 2048。论文中在固定任务语言指令下可丢弃 language embeddings；本工程每次 RLT 针对一个真机任务训练，因此 `drop_language_embeddings=true` 固定启用，避免 decoder 把容量浪费在固定 prompt 的重建上。

### 2.2 RLT actor-critic

```yaml
rlt_policy:
  chunk_length_C: 10
  subsample_stride: 2
  gamma: 0.99
  tau: 0.005
  update_to_data_ratio: 5
  critic_updates_per_actor_update: 2
  actor_hidden_layers: 3
  critic_hidden_layers: 3
  hidden_dim: 512
  activation: silu
  actor_fixed_std: 0.05
  actor_lr: 1.0e-4
  critic_lr: 1.0e-4
  weight_decay: 1.0e-4
  batch_size: 256
  grad_clip_norm: 10.0
  beta: 1.0
  reference_dropout_min: 0.1
  reference_dropout_max: 0.5
  reference_dropout_warmup_ratio: 0.3
  td3_target_policy_noise: 0.2
  td3_target_noise_clip: 0.5
  action_norm_clip: 5.0
  reward_success_terminal: 1.0
  reward_failure_terminal: 0.0
  reward_nonterminal: 0.0
```

说明：论文 Appendix B 使用 `C=10`，50 Hz 下每个 chunk 对应 0.2 秒；ARX5 双臂动作为 14 维，因此 actor 输出为 `10 × 14 = 140` 维。本文档统一采用 3 hidden-layer、hidden dim 512 的 MLP，以覆盖困难任务，不再区分 screw 与其他任务。

### 2.3 动作与状态归一化

RLT actor-critic 不改变数据集格式，但训练时在内存中使用 dataset stats 做归一化：

```text
a_norm = (a_raw - mean_action) / (std_action + 1e-6)
s_norm = (s_raw - mean_state) / (std_state + 1e-6)
```

其中 `mean/std` 从 `dataset.meta.stats['action']` 和 `dataset.meta.stats['observation.state']` 读取。actor 输出 `a_norm`，运行时再反归一化为真机 joint/gripper action。为避免异常探索，`a_norm` 在训练 target smoothing、采样和运行前都裁剪到 `[-5, 5]`。

---

## 3. Evo-RL 现有数据流与 RLT 兼容性

### 3.1 Raw ARX5 episode 格式

原仓库 raw recording 目录结构如下：

```text
raw_root/
  episode_0000/
    meta.json
    segments/
      segment_0000_policy/
        images/{camera_name}/frame_000000.png ...
        actions.json
        states.json
        meta.json      # source=policy
      segment_0001_vr/
        images/{camera_name}/frame_000000.png ...
        actions.json
        states.json
        meta.json      # source=vr
```

`episode_XXXX/meta.json` 中关键字段：

```json
{
  "task": "Fold the towel and put it on the edge of the table",
  "dt_s": 0.1,
  "fps": 10,
  "action_keys": ["right_joint_1.pos", "...", "left_joint_7.pos"],
  "camera_names": ["base", "left_wrist", "right_wrist"],
  "collector_policy_id_policy": "policy",
  "collector_policy_id_human": "human",
  "episode_success": 0,
  "has_vr_takeover": true
}
```

原 ARX5 runtime 中 `D` 结束当前录制窗口后，用户必须按：

```text
0 = failure, 写入 episode_success=0
1 = success, 写入 episode_success=1
2 = abandon, 删除整个 episode 目录
```

VR 接管对应 segment source 为 `vr`；转换为 LeRobotDataset 后，这些帧会得到 `complementary_info.is_intervention=1`。

### 3.2 LeRobotDataset 中 RLT 需要读取的字段

转换脚本会写入如下字段：

| 字段 | 形状 | RLT 用法 |
|---|---:|---|
| `observation.state` | `[D]`，双臂 ARX5 默认 `D=14` | 构造 proprioceptive state `s^p_t`。 |
| `observation.images.*` | 多摄像头图像 | 输入 frozen pi05，提取 VLA final embeddings 与 VLA reference action。 |
| `action` | `[D]` | 真实执行动作；构造 executed action chunk `a_{t:t+C-1}`。 |
| `task` | string | 送入 pi05 tokenizer；每个 RLT run 固定一个任务 prompt。 |
| `episode_index` | scalar | 按 episode 构造 start indices。 |
| `frame_index` | scalar | 计算 terminal reward 与 chunk 边界。 |
| `index` | scalar | 可作为 cache key。 |
| `complementary_info.is_intervention` | `[1]` | 若某 step 为人类接管，则该 step 的 reference action 被替换为 human executed action。 |
| `complementary_info.policy_action` | `[D]` | 保留但 RLT 不依赖；因为 online RLT rollout 中它会等于 actor 执行动作，不等于 base VLA reference。 |
| `complementary_info.collector_policy_id` | string | 仅用于日志统计。 |
| `meta/episodes/*.parquet: episode_success` | string: `success/failure` | 构造 sparse terminal reward。 |

重要决定：RLT **不使用** `complementary_info.policy_action` 作为 VLA reference。原因是 warm-up base VLA 数据中 `policy_action≈VLA action`，但 RLT online rollout 中 `policy_action` 会变成 RLT actor 的动作；为了保持定义一致，`rlt-policy-train` 对每个 replay start frame 动态调用 frozen base VLA 重新采样 reference chunk `\tilde a_{t:t+C-1}`。如果某些 step 是人类接管，则按 step mask 覆盖：

\[
\tilde a_{t+j} =
\begin{cases}
  a_{t+j}, & \text{if } \mathrm{is\_intervention}_{t+j}=1,\\
  \pi_{\mathrm{vla}}(s_t,\ell)_j, & \text{otherwise.}
\end{cases}
\]

这样既满足论文 “intervention replaces the VLA reference in the replay buffer” 的设定，也不需要新增任何 dataset 字段。

---

## 4. RL Token 算法完整定义

### 4.1 VLA final embeddings

令 frozen pi05 VLA 为：

\[
z = f(s, \ell; \theta_{\mathrm{vla}}) \in \mathbb{R}^{M \times d_z},\quad d_z=2048.
\]

其中：

- `s` 包含多摄像头图像和 proprioceptive state；
- `\ell` 是任务语言指令；
- `z_{1:M}` 是 pi05 PaliGemma VLM prefix tokens 的 final hidden states；
- 本工程固定 `drop_language_embeddings=true`，因此 `z_{1:M}` 只保留 image patch tokens 的 final hidden states。

在 Evo-RL pi05 代码中，不需要改动 `PI05Policy` 主类，只新增外部 helper：

```python
@torch.no_grad()
def extract_pi05_vlm_final_embeddings(
    policy: PI05Policy,
    batch: dict[str, torch.Tensor],
    *,
    drop_language_embeddings: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (z, pad_mask), where z is final VLM prefix hidden state [B, M, 2048]."""
```

实现要点：

1. 调用 `policy._preprocess_images(batch)` 得到 pi05 需要的 image tensors 与 masks。
2. 读取 `batch[observation.language.tokens]` 与 `batch[observation.language.attention_mask]`。
3. 调用 `policy.model.embed_prefix(images, img_masks, tokens, masks)` 得到 prefix embeddings 与 masks。
4. 调用 `policy.model.paligemma_with_expert.forward(inputs_embeds=[prefix_embs, None], ...)` 得到 VLM final hidden state。
5. 根据 image token 数截断掉 language tokens。
6. 整个过程置于 `torch.no_grad()`，且输出 `z.detach()`。

### 4.2 Encoder 产生 RL token

新增 learnable embedding：

\[
e_{\mathrm{rl}} = e_\phi(\langle \mathrm{rl}\rangle) \in \mathbb{R}^{d_z}.
\]

把它 append 到 VLA token 序列末尾：

\[
[z_{1:M}, e_{\mathrm{rl}}] \in \mathbb{R}^{(M+1)\times d_z}.
\]

3 层 Transformer Encoder 输出最后一个位置：

\[
z_{\mathrm{rl}} = g_\phi([z_{1:M}, e_{\mathrm{rl}}])_{M+1}
\in \mathbb{R}^{2048}.
\]

### 4.3 Decoder 自回归重建 VLA embeddings

定义 stop-gradient：

\[
\bar z_i = \operatorname{sg}(z_i).
\]

Decoder 使用 teacher-forcing。训练时第 `i` 个 token 的输入只能看到：

\[
[z_{\mathrm{rl}}, \bar z_1, \ldots, \bar z_{i-1}].
\]

实现上一次性构造 decoder 输入：

```text
decoder_input[:, 0, :]     = z_rl
decoder_input[:, 1:M, :]   = z[:, 0:M-1, :].detach()
decoder_target[:, 0:M, :]  = z[:, 0:M, :].detach()
```

使用 causal mask，保证 decoder output position `i` 不能看到 target token `z_i` 或之后 tokens。线性输出头 `h_\phi` 映射到 2048 维：

\[
\hat z_i = h_\phi\left(d_\phi([z_{\mathrm{rl}},\bar z_{1:i-1}])_i\right).
\]

RL token reconstruction loss：

\[
\mathcal{L}_{\mathrm{ro}}(\phi)
= \mathbb{E}_{D}\left[\frac{1}{M}\sum_{i=1}^{M}\left\|\hat z_i - \bar z_i\right\|_2^2\right].
\]

本工程固定不训练 VLA，因此总 loss 就是 `L_ro`，即论文中的 `\alpha=0`：

\[
\phi^* = \arg\min_\phi \mathcal{L}_{\mathrm{ro}}(\phi).
\]

训练完成后，`\theta_{\mathrm{vla}}` 和 `\phi` 全部冻结。

---

## 5. RLT actor-critic 算法完整定义

### 5.1 状态、动作与 reference action

在 replay start frame `t`：

\[
x_t = \left[\operatorname{LN}(z_{\mathrm{rl}}(s_t)),\; \operatorname{norm}(s^p_t)\right].
\]

其中：

- `z_rl(s_t)` 来自 frozen RL token module；
- `s^p_t` 是 `observation.state`；
- `norm` 使用 dataset stats 的 mean/std；
- `LN` 是 `RLTActorCritic` 内部的 LayerNorm。

VLA reference chunk：

\[
\tilde a_{t:t+C-1} \sim \pi_{\mathrm{vla}}(\cdot\mid s_t,\ell),\quad C=10.
\]

Replay 中 executed action chunk：

\[
a_{t:t+C-1} = [a_t,\ldots,a_{t+C-1}],
\]

直接来自 LeRobotDataset 的 `action` 字段。

### 5.2 Sparse terminal reward

原论文使用人工 sparse binary success label。Evo-RL 数据中 success 是 episode-level 字段 `episode_success`，因此本工程定义：

\[
r_k =
\begin{cases}
1, & k = T-1 \text{ and episode\_success=success},\\
0, & \text{otherwise.}
\end{cases}
\]

失败 episode 的 terminal reward 也是 0，不额外加入负奖励。这样严格对应原文 `r_T=1 for success and r_T=0 otherwise`。

对于 chunk start `t`，C-step reward 部分为：

\[
R_t^{(C)} = \sum_{j=0}^{C-1}\gamma^j r_{t+j}.
\]

若 `t+C >= T`，则该 transition 为 terminal，bootstrapping 项置零。

### 5.3 Replay start indices 构造

对长度为 `L` 的 episode：

1. 若 `L < C`，跳过该 episode 并打印 warning。
2. 加入所有 stride=2 的 start：`0, 2, 4, ..., <= L-C`。
3. 若 `L-C` 不在上述集合中，额外加入 `L-C`，保证最后一个 chunk 覆盖 terminal reward。

因此每条 replay transition 为：

\[
\langle x_t, a_{t:t+C-1}, \tilde a_{t:t+C-1}, R_t^{(C)}, x_{t+C}, \tilde a_{t+C:t+C+C-1}, done_t\rangle.
\]

其中 `x_{t+C}` 只有在 `done_t=false` 时参与 target Q；若 `done_t=true`，`x'` 可填最后一帧但 loss 中 mask 掉 bootstrap。

### 5.4 Critic loss：TD3 twin Q

构造两个 critics：

\[
Q_{\psi_1}(x,a_{1:C}),\quad Q_{\psi_2}(x,a_{1:C}).
\]

Target actor 输出下一状态动作：

\[
\mu' = \mu_{\theta'}(x',\tilde a'),
\]

加入 TD3 target smoothing noise：

\[
\epsilon \sim \operatorname{clip}(\mathcal{N}(0,0.2^2), -0.5, 0.5),
\quad a' = \operatorname{clip}(\mu' + \epsilon, -5, 5).
\]

Target Q：

\[
y = R_t^{(C)} + (1-done_t)\gamma^C\min_{i=1,2}Q_{\psi_i'}(x', a').
\]

Critic loss：

\[
\mathcal{L}_Q(\psi_1,\psi_2)=
\mathbb{E}_{B}\left[(Q_{\psi_1}(x,a)-y)^2+(Q_{\psi_2}(x,a)-y)^2\right].
\]

### 5.5 Actor loss：reference-conditioned Gaussian policy

Actor 输入 `x` 和 reference action chunk `\tilde a`，输出 Gaussian mean：

\[
\pi_\theta(a_{1:C}\mid x,\tilde a_{1:C})=
\mathcal{N}(\mu_\theta(x,\tilde a_{1:C}), \sigma^2 I),
\quad \sigma=0.05.
\]

训练时使用 reparameterized sample：

\[
a_\theta = \mu_\theta(x,\tilde a)+\sigma\epsilon,
\quad \epsilon\sim\mathcal{N}(0,I).
\]

Actor loss：

\[
\mathcal{L}_\pi(\theta)=
\mathbb{E}_{B}\left[-Q_{\psi_1}(x,a_\theta)+\beta_{\mathrm{eff}}\lVert a_\theta-\tilde a\rVert_2^2\right].
\]

### 5.6 Reference action dropout

每个 actor update batch 中，对每个样本独立采样 mask：

\[
m_i \sim \operatorname{Bernoulli}(p_{drop}).
\]

若 `m_i=1`：

```text
actor_input_ref_i = 0
beta_eff_i = 0
```

若 `m_i=0`：

```text
actor_input_ref_i = ref_i
beta_eff_i = beta
```

Dropout 概率随全局 actor update step 线性增加：

\[
p_{drop}(u)=p_{min}+(p_{max}-p_{min})\cdot
\min\left(1,\frac{u}{0.3U}\right),
\]

其中 `p_min=0.1`，`p_max=0.5`，`U` 是当前 `rlt-policy-train` run 的预期 actor update 总数。若未来需要固定 dropout，只需把 min/max 设成相同值；但本工程默认使用递增策略。

### 5.7 Update-to-data ratio 与自动继续训练

`rlt-policy-train` 每次启动时：

1. 动态构造当前 merged dataset 的 replay index，得到 `N_current` 个 replay chunks。
2. 如果 `output_dir/checkpoints/last/rlt_policy.pt` 存在，则自动加载，并读取 checkpoint 中的 `seen_replay_chunks=N_seen`。
3. 本轮应执行的 critic update 数：

\[
N_{update}=5\cdot\max(0,N_{current}-N_{seen}).
\]

4. 每执行 2 次 critic update，执行 1 次 actor update。
5. 训练结束后保存新的 `seen_replay_chunks=N_current`。

这样 online loop 中用户不需要传 `--resume` 或 `--stage`，只要继续使用相同 `--output-dir` 即可自动基于新增数据继续训练。

---

## 6. 代码架构设计

### 6.1 新增文件

```text
src/lerobot/rlt/
  __init__.py
  configuration_rlt.py        # dataclass config，三个脚本共用
  pi05_features.py            # frozen pi05 feature / VLA reference extraction
  token_module.py             # RLTokenModule: encoder-decoder transformer
  actor_critic.py             # RLTActor, TwinQCritic, RLTActorCritic
  replay.py                   # RLTReplayBuilder, in-memory replay tensors
  normalization.py            # RLTActionStateNormalizer
  checkpointing.py            # save/load token and policy checkpoints
  train_token.py              # token training loop library
  train_policy.py             # TD3-style training loop library
  runtime_policy.py           # RLT runtime wrapper for real robot inference
  arx5_collect.py             # ARX5 collection loop shared by rlt-collect

src/lerobot/scripts/
  rlt_token_train.py          # console command: rlt-token-train
  rlt_policy_train.py         # console command: rlt-policy-train
  rlt_collect.py              # console command: rlt-collect
```

### 6.2 修改现有文件

只允许做如下最小修改：

```toml
# pyproject.toml
[project.scripts]
rlt-collect="lerobot.scripts.rlt_collect:main"
rlt-token-train="lerobot.scripts.rlt_token_train:main"
rlt-policy-train="lerobot.scripts.rlt_policy_train:main"
```

不修改：

- `convert_arx5_raw_train_to_lerobot_dataset.py`
- `process_arx5_raw_train_dataset.py`
- `merge_arx5_raw_train_segments.py`
- `prune_arx5_raw_train_missing_success.py`
- `lerobot_edit_dataset.py`
- 原 `lerobot_arx5_dual_infer.py` 的现有行为
- 原 pi05 training / value / ACP pipeline

如果为了复用 runtime helper 需要重构 ARX5 代码，应当只做“纯搬移函数到共享模块”的无行为变更重构，并保持旧入口测试通过。

---

## 7. 关键类与函数设计

### 7.1 `RLTConfig`

```python
from dataclasses import dataclass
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
    hidden_layers: int = 3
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

@dataclass
class RLTPathsConfig:
    dataset_root: Path
    dataset_repo_id: str
    base_policy_path: Path | str
    token_checkpoint: Path | None = None
    policy_output_dir: Path | None = None
    token_output_dir: Path | None = None
```

### 7.2 `RLTokenModule`

```python
class RLTokenModule(nn.Module):
    def __init__(self, cfg: RLTTokenConfig):
        super().__init__()
        self.cfg = cfg

        self.rl_embedding = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

        # Encoder: non-causal self-attention over [z_1, ..., z_M, e_rl].
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.num_heads,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=cfg.num_encoder_layers,
        )

        # Decoder: causal self-attention only.
        # Do NOT use nn.TransformerDecoder here, because TransformerDecoderLayer
        # includes an additional cross-attention block. The RL Token paper's
        # decoder objective is better implemented as a decoder-only causal
        # Transformer over [z_rl, z_1, ..., z_{M-1}].
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.num_heads,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=cfg.num_decoder_layers,
        )

        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.final_ln = nn.LayerNorm(cfg.d_model)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.rl_embedding, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Boolean causal mask for Transformer self-attention.

        Shape: [seq_len, seq_len]
        mask[i, j] = True means position i is NOT allowed to attend to position j.

        Therefore position i can only attend to positions <= i.
        """
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def encode(
        self,
        z: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            z: [B, M, D], detached VLA final embeddings.
            pad_mask: [B, M], True for valid tokens, False for padded tokens.

        Returns:
            z_rl: [B, D]
        """
        b = z.shape[0]
        rl = self.rl_embedding.expand(b, 1, -1)

        enc_in = torch.cat([z, rl], dim=1)  # [B, M + 1, D]

        src_key_padding_mask = None
        if pad_mask is not None:
            rl_valid = torch.ones(b, 1, dtype=torch.bool, device=z.device)
            enc_valid = torch.cat([pad_mask, rl_valid], dim=1)  # [B, M + 1]
            src_key_padding_mask = ~enc_valid  # PyTorch expects True for padding.

        enc_out = self.encoder(
            enc_in,
            src_key_padding_mask=src_key_padding_mask,
        )

        z_rl = enc_out[:, -1, :]  # [B, D]
        return self.final_ln(z_rl)

    def decode(
        self,
        z_rl: torch.Tensor,
        z_target: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Causal teacher-forcing decoder.

        The decoder input is:

            [z_rl, z_1, z_2, ..., z_{M-1}]

        The decoder target is:

            [z_1,  z_2, z_3, ..., z_M]

        Therefore pred[:, i] is trained to reconstruct z_target[:, i].
        Because of the causal mask, pred[:, i] cannot see z_target[:, i]
        or any future token.

        Args:
            z_rl: [B, D]
            z_target: [B, M, D], detached VLA embeddings.
            pad_mask: [B, M], True for valid target tokens.

        Returns:
            pred_z: [B, M, D]
        """
        b, m, _ = z_target.shape

        # Teacher-forcing input:
        # position 0 receives z_rl and predicts z_1;
        # position i receives z_i and predicts z_{i+1}.
        dec_in = torch.cat(
            [
                z_rl[:, None, :],        # [B, 1, D]
                z_target[:, :-1, :],     # [B, M - 1, D]
            ],
            dim=1,
        )  # [B, M, D]

        causal_mask = self._make_causal_mask(m, z_target.device)

        tgt_key_padding_mask = None
        if pad_mask is not None:
            # Decoder input position 0 is z_rl and is always valid.
            # Decoder input positions 1...M-1 correspond to previous target tokens.
            rl_valid = torch.ones(b, 1, dtype=torch.bool, device=z_target.device)
            dec_valid = torch.cat([rl_valid, pad_mask[:, :-1]], dim=1)  # [B, M]
            tgt_key_padding_mask = ~dec_valid  # PyTorch expects True for padding.

        dec_out = self.decoder(
            dec_in,
            mask=causal_mask,
            src_key_padding_mask=tgt_key_padding_mask,
        )

        pred_z = self.out_proj(dec_out)  # [B, M, D]
        return pred_z

    def forward(
        self,
        z: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Args:
            z: [B, M, D], VLA final embeddings.
            pad_mask: [B, M], True for valid tokens, False for padded tokens.

        Returns:
            pred_z: [B, M, D]
            z_target: [B, M, D]
            target_valid_mask: [B, M] or None
        """
        # Frozen VLA embeddings. No gradient should flow into the VLA.
        z_target = z.detach()

        z_rl = self.encode(z_target, pad_mask=pad_mask)
        pred_z = self.decode(z_rl, z_target, pad_mask=pad_mask)

        return pred_z, z_target, pad_mask

    def reconstruction_loss(
        self,
        z: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Masked reconstruction loss:

            L_ro = mean_i || pred_z_i - stopgrad(z_i) ||_2^2

        The loss is averaged only over valid target tokens.
        """
        pred_z, z_target, target_valid_mask = self.forward(z, pad_mask=pad_mask)

        loss_per_token = (pred_z - z_target).pow(2).mean(dim=-1)  # [B, M]

        if target_valid_mask is not None:
            loss_per_token = loss_per_token * target_valid_mask.float()
            denom = target_valid_mask.float().sum().clamp_min(1.0)
            loss = loss_per_token.sum() / denom
        else:
            loss = loss_per_token.mean()

        return loss
```

`RLTokenModule` 由 3 层 non-causal Transformer Encoder 和 3 层 causal Transformer Decoder 组成。Encoder 输入为 `[z_1, ..., z_M, e_rl]`，输出最后一个位置作为 `z_rl`。Decoder 不使用 `nn.TransformerDecoder`，而使用带严格 causal self-attention mask 的 decoder-only Transformer block。Decoder 的 teacher-forcing 输入为 `[z_rl, \bar z_1, ..., \bar z_{M-1}]`，目标为 `[\bar z_1, ..., \bar z_M]`。在 causal mask 下，第 `i` 个输出位置只能访问 `z_rl` 和 `\bar z_{1:i-1}`，不能访问当前目标 token `\bar z_i` 或任何未来 token，因此严格对应论文中的 `d_\phi([z_rl, \bar z_{1:i-1}])`。

实际实现中必须注意：

- `z` 必须在进入 `RLTokenModule` 后立即 `detach()`，避免 VLA 反向传播；
- `pad_mask` 语义固定为 `True = valid token`，传给 PyTorch Transformer 时需要取反，因为 PyTorch 的 `src_key_padding_mask=True` 表示 padding；
- Encoder 的 padding mask 为 `[pad_mask, True]`，最后的 RL token 永远有效；
- Decoder 的输入 mask 为 `[True, pad_mask[:, :-1]]`，第一个 `z_rl` 位置永远有效；
- Decoder 的 causal mask 使用 upper-triangular mask，保证位置 `i` 不能 attend 到 `j > i`；
- reconstruction loss 只在 `pad_mask=True` 的 target token 上计算；
- checkpoint 只保存 `RLTokenModule.state_dict()`、`RLTTokenConfig`、normalization/config metadata，不保存整个 pi05 policy。

### 7.3 `RLTActor` 与 `TwinQCritic`

```python
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512, hidden_layers: int = 3):
        super().__init__()
        layers = [nn.LayerNorm(in_dim)]
        last = in_dim
        for _ in range(hidden_layers):
            layers += [nn.Linear(last, hidden_dim), nn.SiLU()]
            last = hidden_dim
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class RLTActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, cfg: RLTPolicyConfig):
        super().__init__()
        self.action_dim = action_dim
        self.std = cfg.actor_fixed_std
        self.net = MLP(state_dim + action_dim, action_dim, cfg.hidden_dim, cfg.hidden_layers)

    def mean(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, ref], dim=-1))

    def sample(self, x: torch.Tensor, ref: torch.Tensor, *, deterministic: bool, clip: float) -> torch.Tensor:
        mu = self.mean(x, ref)
        if deterministic:
            a = mu
        else:
            a = mu + self.std * torch.randn_like(mu)
        return torch.clamp(a, -clip, clip)

class TwinQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, cfg: RLTPolicyConfig):
        super().__init__()
        self.q1 = MLP(state_dim + action_dim, 1, cfg.hidden_dim, cfg.hidden_layers)
        self.q2 = MLP(state_dim + action_dim, 1, cfg.hidden_dim, cfg.hidden_layers)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)
```

### 7.4 `RLTReplayBuilder`

```python
@dataclass
class RLTTransitionBatch:
    x: torch.Tensor          # [B, 2048 + D]
    action: torch.Tensor     # [B, C*D], normalized executed action
    ref: torch.Tensor        # [B, C*D], normalized reference action
    reward_c: torch.Tensor   # [B]
    x_next: torch.Tensor     # [B, 2048 + D]
    ref_next: torch.Tensor   # [B, C*D]
    done: torch.Tensor       # [B], bool/float

class RLTReplayBuilder:
    def __init__(self, dataset, base_policy, token_module, normalizer, cfg):
        ...

    def build_index(self) -> list[RLTReplayIndexItem]:
        """Use episode_index/frame_index and stride=2; include terminal start L-C."""

    def materialize_to_cpu_tensors(self) -> RLTReplayTensors:
        """Compute z_rl/ref/actions/rewards once for current run; keep tensors on CPU."""

    def sample(self, batch_size: int, device: torch.device) -> RLTTransitionBatch:
        ...
```

`materialize_to_cpu_tensors()` 的实现顺序：

1. 读取 `dataset.hf_dataset.with_format(None)` 和 `dataset.meta.episodes.with_format(None)`。
2. 按 episode 构造 start indices。
3. 对 start frame 批量构造 pi05 input，提取 `z_rl`。
4. 对 start frame 批量采样 base VLA reference chunk，并取前 `C=10`。
5. 从 dataset 连续读取 `action[t:t+C]` 和 `is_intervention[t:t+C]`。
6. 对 intervention step 覆盖 reference。
7. 构造 `reward_c` 与 `done`。
8. 对 next frame `t+C` 重复提取 `x_next` 与 `ref_next`，terminal 样本可填零并由 done mask 屏蔽。
9. 将 action/ref/state 用 `RLTActionStateNormalizer` 转为 normalized tensors。

---

## 8. 三个命令的设计

### 8.1 `rlt-token-train`

用途：训练 RL token encoder-decoder。输入 merged LeRobotDataset 和 base pi05 checkpoint，输出 RL token module checkpoint。

最小命令：

```bash
rlt-token-train \
  --dataset.root=/root/.cache/huggingface/lerobot/towel_all_merged \
  --dataset.repo_id=towel_all_merged \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --output-dir=outputs/rlt/token/towel_rlt_token \
  --device=cuda \
  --wandb.enable=true \
  --wandb.disable_artifact=true
```

固定行为：

- 加载 pi05 base policy；
- 冻结 pi05；
- 加载 merged dataset；
- 从 pi05 VLM final image embeddings 中训练 3-layer encoder + 3-layer causal decoder；
- 保存：

```text
outputs/rlt/token/towel_rlt_token/
  checkpoints/
    last/
      rl_token.pt
      rlt_token_config.json
```

`rl_token.pt` 内容：

```python
{
  "model_state_dict": rl_token.state_dict(),
  "config": asdict(token_cfg),
  "base_policy_path": str(base_policy_path),
  "global_step": step,
}
```

### 8.2 `rlt-policy-train`

用途：训练 TD3-style actor-critic。输入 merged LeRobotDataset、base pi05 checkpoint、RL token checkpoint；动态构造 replay batch，不保存 batch、不修改 dataset。

最小命令：

```bash
rlt-policy-train \
  --dataset.root=/root/.cache/huggingface/lerobot/towel_all_merged \
  --dataset.repo_id=towel_all_merged \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_rlt_token/checkpoints/last/rl_token.pt \
  --output-dir=outputs/rlt/policy/towel_rlt_td3 \
  --device=cuda \
  --wandb.enable=true \
  --wandb.disable_artifact=true
```

固定行为：

- 若 `output-dir/checkpoints/last/rlt_policy.pt` 不存在：初始化 actor/critic/target nets。
- 若存在：自动加载 actor/critic/target/optimizer/global step/seen replay chunks。
- 从当前 merged dataset 重新动态构造 replay。
- 本轮训练步数：`5 × max(0, N_current - N_seen)`。
- 每 2 次 critic update 更新一次 actor。
- 保存：

```text
outputs/rlt/policy/towel_rlt_td3/
  checkpoints/
    last/
      rlt_policy.pt
      rlt_policy_config.json
```

`rlt_policy.pt` 内容：

```python
{
  "actor": actor.state_dict(),
  "critic": critic.state_dict(),
  "actor_target": actor_target.state_dict(),
  "critic_target": critic_target.state_dict(),
  "actor_optimizer": actor_optim.state_dict(),
  "critic_optimizer": critic_optim.state_dict(),
  "normalizer": normalizer.state_dict(),
  "global_critic_updates": n_critic,
  "global_actor_updates": n_actor,
  "seen_replay_chunks": n_current,
  "config": asdict(policy_cfg),
  "base_policy_path": str(base_policy_path),
  "token_checkpoint": str(token_checkpoint),
}
```

### 8.3 `rlt-collect`

用途：真机采集或最终评测。

#### 8.3.1 Online RL 数据采集

```bash
rlt-collect --mode rlt \
  --task "Fold the towel and put it on the edge of the table" \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_rlt_token/checkpoints/last/rl_token.pt \
  --policy-checkpoint=outputs/rlt/policy/towel_rlt_td3/checkpoints/last/rlt_policy.pt \
  --raw-train-record-dir=/mnt/data/dataset/arx5/towel_rlt_round_001_raw \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --duration 0.02 \
  --safe-mode
```

固定行为：

- mode=`rlt` 时，运行 RLT actor；
- actor 使用 stochastic action，即 `mu + 0.05 * noise`；
- 开启 raw recording 后，仍使用原 `TrainRawEpisodeRecorder`；
- 人类可按 `V` 进入 VR 接管；VR segment 转换后仍是 `is_intervention=1`；
- episode 成功/失败标注仍按原 `D -> 0/1/2` 逻辑；
- RLT 不保存额外 reference 字段，后续训练重新从 base VLA 动态采样 reference。

#### 8.3.2 最终真机评测

```bash
rlt-collect --mode eval \
  --task "Fold the towel and put it on the edge of the table" \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_rlt_token/checkpoints/last/rl_token.pt \
  --policy-checkpoint=outputs/rlt/policy/towel_rlt_td3/checkpoints/last/rlt_policy.pt \
  --record-dir=/mnt/data/eval_records/towel_rlt_final \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --duration 0.02 \
  --safe-mode
```

固定行为：

- mode=`eval` 时 actor deterministic，直接用 mean；
- 默认不写 raw train dataset，不并入训练集；
- 若需要保存普通 inference record，用 `--record-dir`；
- 不执行在线训练。

---

## 9. 完整 RLT 工作流命令

下面是从 warm-up 开始，到 online RL 循环，再到最终测试的完整流程。左侧为命令类型，右侧为中文注释。

```text
# =========================
# RLT 三个新增命令说明
# =========================
rlt-collect --mode rlt        # 用 base VLA + RL token + TD3 actor 在真机采集 online RL 数据，允许 VR 人类干预与 episode_success 标注
rlt-collect --mode eval       # 用最终 RLT 策略做真机测试；默认只写 eval record，不合并进训练集
rlt-token-train               # 训练 RL token encoder-decoder；冻结 base VLA；输出 RL token checkpoint
rlt-policy-train              # 训练 / 自动继续训练 TD3-style actor-critic；动态构造 replay，不改 dataset 格式

# =========================
# Warm-up：先用 base VLA 采集数据
# =========================
lerobot.scripts.lerobot_arx5_dual_infer ... --raw-train-record-dir warmup_raw ...
                              # 用 base pi05 / 任务 SFT pi05 真机采集 warm-up episodes；按原 ARX5 raw 格式保存；允许原有 VR 干预和成功/失败标注

process_arx5_raw_train_dataset ...
                              # 复用原仓库脚本：merge raw segments、删除缺失 episode_success 的 episode、转换成 LeRobotDataset

lerobot-edit-dataset --operation.type=merge ...
                              # 复用原仓库命令：合并 expert 数据、warm-up 数据和已有 online RL 数据，得到总 merged dataset

rlt-token-train ...
                              # 训练 RL token encoder-decoder；训练后冻结 base VLA 和 RL token module

rlt-policy-train ...
                              # 初始训练 TD3 actor-critic；从 merged dataset 动态构造 replay；UTD=5；two critic updates per actor update

# =========================
# Online RL 循环：手动重复，不实现自动 loop
# =========================
Loop:

rlt-collect --mode rlt ...
                              # 用当前 RLT 策略真机采集一轮 online RL 数据；允许 VR 人类干预和 episode_success 标注

process_arx5_raw_train_dataset ...
                              # 复用原仓库脚本：将本轮 online RL raw 数据转换为 LeRobotDataset

lerobot-edit-dataset --operation.type=merge ...
                              # 复用原仓库命令：把本轮 online RL 数据合并进总训练集

rlt-policy-train ...
                              # 自动加载上次 actor-critic checkpoint；只按新增 replay chunks 执行 UTD=5 的继续训练

# =========================
# 最终测试
# =========================
rlt-collect --mode eval ...
                              # 用最终 RLT 策略做真机测试；deterministic actor；默认不并入训练集，写入单独 eval 记录目录
```

---

## 10. `rlt-collect` 真机运行逻辑

### 10.1 每个 chunk boundary 的执行顺序

在 mode=`rlt` 或 mode=`eval` 下，每个 chunk boundary：

1. 从 ARX5 双臂和 RealSense 摄像头读取 observation。
2. 调用 frozen base pi05 得到 full VLA action chunk：

   \[
   \tilde a_{1:H},\quad H=50.
   \]

3. 取前 `C=10` 步作为 RLT reference。
4. 用同一个 observation 提取 pi05 VLM final embeddings，再用 frozen `RLTokenModule.encode()` 得到 `z_rl`。
5. 读取 proprio state `s^p`，归一化。
6. 将 reference action chunk 归一化。
7. Actor 输出 normalized RLT action chunk：

   - mode=`rlt`：`a_norm = mu + 0.05 * noise`；
   - mode=`eval`：`a_norm = mu`。

8. 裁剪 `a_norm` 到 `[-5,5]`，反归一化为真实 joint/gripper action。
9. 执行 `C=10` 个控制步。
10. 如果 raw recording active，使用原 recorder 将 executed action 与 observation 写入 `segment_*_policy`。
11. 如果用户按 `V`，进入原 VR 接管逻辑，并写入 `segment_*_vr`。

### 10.2 为什么 `duration` 建议为 0.02

论文实验使用 50 Hz 控制频率，`C=10` 对应 0.2 秒；ARX5 原示例有些使用 `--duration 0.1`，对应 10 Hz。为尽量复现论文设定，RLT 默认文档推荐 `--duration 0.02`。如果真实硬件或 pi05 推理延迟无法支撑 50 Hz，则应先保持原仓库可稳定运行的频率；但 RLT 算法参数仍固定 `C=10`，表示每次 actor 输出 10 个实际执行步。

### 10.3 安全裁剪

`rlt-collect` 必须保留原 ARX5 safe mode 思路：

- `--safe-mode` 下每个 chunk 前需要键盘确认；
- `--max-joint-step` 默认沿用原 dual infer 的 `0.02`；
- RLT action 在反归一化后必须再次调用 `_clip_safe_actions`；
- 相机断连时沿用原逻辑：双臂回 home 或 protect mode。

---

## 11. 训练实现细节

### 11.1 `rlt-token-train` 训练 loop

伪代码：

```python
def train_rl_token(cfg):
    dataset = make_dataset(cfg.dataset)
    base_policy, preprocessor, _ = load_pi05_policy(cfg.base_policy_path)
    freeze(base_policy)
    token_module = RLTokenModule(cfg.token).to(device)
    optimizer = AdamW(token_module.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = cosine_with_warmup(optimizer, warmup=500, total=10000)

    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4)
    iterator = cycle(loader)

    for step in range(10000):
        batch = next(iterator)
        batch = preprocessor(batch)
        with torch.no_grad():
            z, pad_mask = extract_pi05_vlm_final_embeddings(
                base_policy, batch, drop_language_embeddings=True
            )
        pred, target = token_module(z, pad_mask)
        loss = masked_mse(pred, target, pad_mask)
        loss.backward()
        clip_grad_norm_(token_module.parameters(), 1.0)
        optimizer.step(); optimizer.zero_grad(); scheduler.step()
        save_last_every_n_steps(...)
```

### 11.2 `rlt-policy-train` 训练 loop

伪代码：

```python
def train_rlt_policy(cfg):
    dataset = make_dataset(cfg.dataset)
    base_policy, preprocessor, postprocessor = load_pi05_policy(cfg.base_policy_path)
    freeze(base_policy)
    token_module = load_rl_token(cfg.token_checkpoint).eval()
    normalizer = RLTActionStateNormalizer.from_dataset_stats(dataset.meta.stats)

    replay = RLTReplayBuilder(
        dataset=dataset,
        base_policy=base_policy,
        token_module=token_module,
        normalizer=normalizer,
        cfg=cfg.policy,
    ).materialize_to_cpu_tensors()

    actor, critic, target_actor, target_critic, optimizers, state = load_or_init(cfg.output_dir)
    n_new = replay.num_chunks - state.seen_replay_chunks
    n_critic_updates = 5 * max(0, n_new)

    for k in range(n_critic_updates):
        batch = replay.sample(batch_size=256, device=device)

        with torch.no_grad():
            next_a = target_actor.sample(batch.x_next, batch.ref_next, deterministic=True, clip=5.0)
            noise = torch.randn_like(next_a) * 0.2
            noise = noise.clamp(-0.5, 0.5)
            next_a = (next_a + noise).clamp(-5.0, 5.0)
            q1_t, q2_t = target_critic(batch.x_next, next_a)
            y = batch.reward_c + (1.0 - batch.done) * (0.99 ** 10) * torch.minimum(q1_t, q2_t)

        q1, q2 = critic(batch.x, batch.action)
        critic_loss = mse(q1, y) + mse(q2, y)
        update_critic(critic_loss)

        if (k + 1) % 2 == 0:
            ref_input, beta_eff = apply_reference_dropout(batch.ref, global_actor_step)
            a_pi = actor.sample(batch.x, ref_input, deterministic=False, clip=5.0)
            q_pi, _ = critic(batch.x, a_pi)
            bc = ((a_pi - batch.ref) ** 2).sum(dim=-1)
            actor_loss = (-q_pi + beta_eff * bc).mean()
            update_actor(actor_loss)
            polyak_update(actor, target_actor, tau=0.005)
            polyak_update(critic, target_critic, tau=0.005)

    save_checkpoint(seen_replay_chunks=replay.num_chunks)
```

注意：target actor 使用 deterministic mean 再加 TD3 smoothing noise；当前 actor 训练使用 stochastic sample；eval 使用 deterministic mean。

---

## 12. Replay 动态构造中的边界情况

### 12.1 episode 太短

若 `episode_length < C`，跳过，并在日志中输出：

```text
[WARN] skip episode_index=12 because length=7 < chunk_length=10
```

### 12.2 terminal chunk 的 next state

若 `t+C >= T`：

```text
done = 1
x_next = zeros_like(x)
ref_next = zeros_like(ref)
target = R_t^(C)
```

### 12.3 成功 reward 传播

只有包含最后一帧的 chunk 能直接得到 terminal success reward。更早的 chunk 通过 TD bootstrap 学到成功价值：

```text
terminal chunk: y = gamma^j * 1
previous chunks: y = gamma^C * min(Q_target(x_next, actor_target(...)))
```

这正是 TD 相比 MC 在 chunk-level sparse reward 下的作用：episode-level 成功标签先影响 terminal chunk，再通过多次 TD backup 逐步向前传播。

### 12.4 人类干预 chunk

对每个 step 使用 `is_intervention` 覆盖 reference：

```python
ref_chunk[intervention_mask] = action_chunk[intervention_mask]
```

这样 actor 的 BC regularizer 会把人类纠正动作当作 reference，不会把 actor 拉回错误的 VLA proposal。

### 12.5 merged dataset 中多任务

本工程每个 RLT policy 只面向一个固定真机任务。`rlt-token-train` 和 `rlt-policy-train` 启动时检查 `dataset.meta.tasks`：

- 如果只有一个 task，正常训练；
- 如果有多个 task，要求用户通过 `--task-filter` 指定唯一任务字符串；
- `--task-filter` 只是 DataLoader/replay 的运行时过滤，不修改 dataset 文件。

为了保证命令确定，推荐每个 merged dataset 只包含一个任务。

---

## 13. 与现有 Evo-RL ACP/value 流程的关系

RLT 不复用现有 `lerobot-value-train`、`lerobot-value-infer`、`run_acp_pipeline.sh`，原因如下：

1. ACP/value 当前训练的是 episode length / success 归一化 value target，用于 advantage-conditioned prompt 或 policy training；RLT 需要的是 TD3 twin critic `Q(x,a_chunk)`。
2. ACP pipeline 会写 ACP annotations 或 instance table；RLT 明确要求不改 dataset 格式、不额外保存 batch。
3. RLT actor 直接输出 action chunk，不是修改 pi05 prompt，也不是 SFT pi05。

但 RLT 仍复用现有基础设施：

- `make_dataset` / LeRobotDataset；
- pi05 policy loading、preprocessor、postprocessor；
- ARX5 dual infer 的 camera/arm/keyboard/VR/recorder；
- `process_arx5_raw_train_dataset`；
- `lerobot-edit-dataset`。

---

## 14. 工程实现步骤

### Step 1：新增 `lerobot.rlt` package 与三个 console scripts

1. 创建 `src/lerobot/rlt/`。
2. 创建 `src/lerobot/scripts/rlt_token_train.py`、`rlt_policy_train.py`、`rlt_collect.py`。
3. 修改 `pyproject.toml` 添加 `rlt-*` entry points。
4. 确保 `python -m lerobot.scripts.rlt_token_train --help`、`rlt-token-train --help` 均可运行。

### Step 2：实现 frozen pi05 feature extraction

1. 在 `pi05_features.py` 中实现：

```python
load_pi05_bundle(base_policy_path, device)
prepare_dataset_batch_for_pi05(...)
extract_pi05_vlm_final_embeddings(...)
sample_pi05_reference_chunk(...)
```

2. `sample_pi05_reference_chunk` 应返回 **物理 action space** 的 VLA action chunk，即经过 postprocessor 后的结果，方便与 dataset raw action 对齐。
3. 在 replay 中再统一 normalize。

### Step 3：实现 `RLTokenModule`

1. 3-layer encoder；
2. 3-layer decoder；
3. causal attention；
4. teacher-forcing；
5. masked MSE；
6. checkpoint save/load。

### Step 4：实现 replay materialization

1. 读取 episode metadata 和 frame columns。
2. 构造 stride=2 start indices。
3. 批量提取 `z_rl`、VLA reference、executed action、reward、done。
4. 对 action/state normalize。
5. 保存到 CPU tensors，不写磁盘。

### Step 5：实现 TD3 training

1. Actor、twin critic、target networks。
2. Critic TD loss。
3. Actor loss with reference BC regularizer。
4. Reference dropout with beta zeroing。
5. UTD=5 和 two critic updates per actor update。
6. Auto-resume by checkpoint existence。

### Step 6：实现真机 RLT runtime

1. 复用 ARX5 dual infer 的硬件连接、camera parsing、keyboard、VR takeover、raw recorder。
2. 新增 `RLTRuntimePolicy`：

```python
class RLTRuntimePolicy:
    def predict_action_chunk(self, observation: dict[str, Any]) -> list[dict[str, float]]:
        ref_full = base_pi05_predict(observation)
        ref_c = ref_full[:C]
        z_rl = extract_token(observation)
        state = normalize_state(observation["state"])
        action_norm = actor.sample(...)
        action_raw = normalizer.unnormalize_action(action_norm)
        return action_dicts[:C]
```

3. mode=`rlt` 使用 stochastic；mode=`eval` 使用 deterministic。
4. raw recorder 只记录 executed action，不记录 VLA reference。

### Step 7：端到端 smoke check

在无硬件环境中只做 import 和 mock forward：

```bash
python -m lerobot.scripts.rlt_token_train --help
python -m lerobot.scripts.rlt_policy_train --help
python -m lerobot.scripts.rlt_collect --help
```

在真机环境中按完整流程跑 1 个短 episode，检查：

```text
raw episode 有 meta.json
D 后能写 episode_success
process_arx5_raw_train_dataset 成功
merged dataset 有 episode_success / is_intervention 字段
rlt-policy-train 能构造 replay chunks
rlt-collect --mode eval 能加载 actor checkpoint 并输出动作
```

---

## 15. 推荐目录与命名规范

```text
outputs/rlt/
  token/
    <task_tag>_token/
      checkpoints/last/rl_token.pt
  policy/
    <task_tag>_td3/
      checkpoints/last/rlt_policy.pt
  logs/
    <task_tag>/

datasets/arx5/
  <task>_expert_lerobot/
  <task>_warmup_raw/
  <task>_warmup_lerobot/
  <task>_rlt_round_001_raw/
  <task>_rlt_round_001_lerobot/
  <task>_all_merged/
```

命名规则：

- `<task_tag>` 使用小写英文、数字、下划线；
- 每一轮 online RL raw 目录带 round 编号；
- eval records 单独放，不参与 merge。

---

## 16. 关键风险与规避策略

### 16.1 VLA reference 重采样与原 rollout reference 不一致

由于不修改 dataset 格式，online RLT rollout 时不会保存当时的 base VLA reference。训练时重新从 base VLA 采样 reference 是可接受的，因为论文 actor objective 本来就是对 `\tilde a \sim \pi_{vla}(\cdot|s,\ell)` 的期望。对于人类干预 step，用 executed human action 覆盖 reference，保证干预数据不被错误 VLA proposal 污染。

### 16.2 训练速度慢

`rlt-policy-train` 需要多次调用 pi05 提取 `z_rl` 和 reference。为避免每个 TD batch 都重复跑 VLA，本设计在每次 train run 开始时把当前 replay 全量 materialize 到 CPU tensors。这样训练循环只跑小 MLP，速度足够快。

### 16.3 action scale 不稳定

所有 actor/critic action 都在 normalized action space 中训练，使用 dataset stats mean/std。真机输出前反归一化并经过 safe clipping。

### 16.4 failure episode 没有负 reward

严格按论文设定，failure terminal reward 为 0。critic 通过 success episode 学到正价值，failure episode 提供低价值对照。不要在初版加入负奖励，否则会偏离论文和用户要求。

### 16.5 旧命令入口跑到旧安装包

运行时推荐显式设置：

```bash
export PYTHONPATH=/path/to/Evo-RL/src:$PYTHONPATH
```

否则 `rlt-*` 或 `lerobot-*` 可能解析到环境中旧版本包。

---

## 17. 完整示例：一轮真实任务复现

```bash
# 0. 环境
cd /mnt/data/lhm/Evo-RL
conda activate evo-rl
export PYTHONPATH=$PWD/src:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0

# 1. warm-up：base VLA 真机采集
python -m lerobot.scripts.lerobot_arx5_dual_infer \
  --task "Fold the towel and put it on the edge of the table" \
  --policy-path /mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --raw-train-record-dir /mnt/data/datasets/arx5/towel_warmup_raw \
  --duration 0.02 \
  --safe-mode

# 2. warm-up raw -> LeRobotDataset
python -m lerobot.scripts.process_arx5_raw_train_dataset \
  --raw-record-dir /mnt/data/datasets/arx5/towel_warmup_raw \
  --merged-dir /mnt/data/datasets/arx5/towel_warmup_raw_merged \
  --output-root /mnt/data/datasets/arx5/towel_warmup_lerobot \
  --repo-id towel_warmup_lerobot \
  --overwrite

# 3. 合并 expert + warm-up
ln -s /mnt/data/datasets/arx5/towel_expert_lerobot ~/.cache/huggingface/lerobot/towel_expert_lerobot
ln -s /mnt/data/datasets/arx5/towel_warmup_lerobot ~/.cache/huggingface/lerobot/towel_warmup_lerobot
lerobot-edit-dataset \
  --repo_id=towel_all_merged \
  --operation.type=merge \
  --operation.repo_ids="['towel_expert_lerobot','towel_warmup_lerobot']"

# 4. 训练 RL token
rlt-token-train \
  --dataset.root=/root/.cache/huggingface/lerobot/towel_all_merged \
  --dataset.repo_id=towel_all_merged \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --output-dir=outputs/rlt/token/towel_token \
  --device=cuda \
  --wandb.enable=true \
  --wandb.disable_artifact=true

# 5. 初始训练 RLT actor-critic
rlt-policy-train \
  --dataset.root=/root/.cache/huggingface/lerobot/towel_all_merged \
  --dataset.repo_id=towel_all_merged \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_token/checkpoints/last/rl_token.pt \
  --output-dir=outputs/rlt/policy/towel_td3 \
  --device=cuda \
  --wandb.enable=true \
  --wandb.disable_artifact=true

# 6. Online RL round 1：RLT 真机采集
rlt-collect --mode rlt \
  --task "Fold the towel and put it on the edge of the table" \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_token/checkpoints/last/rl_token.pt \
  --policy-checkpoint=outputs/rlt/policy/towel_td3/checkpoints/last/rlt_policy.pt \
  --raw-train-record-dir=/mnt/data/datasets/arx5/towel_rlt_round_001_raw \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --duration 0.02 \
  --safe-mode

# 7. Round 1 raw -> LeRobotDataset
python -m lerobot.scripts.process_arx5_raw_train_dataset \
  --raw-record-dir /mnt/data/datasets/arx5/towel_rlt_round_001_raw \
  --merged-dir /mnt/data/datasets/arx5/towel_rlt_round_001_raw_merged \
  --output-root /mnt/data/datasets/arx5/towel_rlt_round_001_lerobot \
  --repo-id towel_rlt_round_001_lerobot \
  --overwrite

# 8. 合并到总训练集
ln -s /mnt/data/datasets/arx5/towel_rlt_round_001_lerobot ~/.cache/huggingface/lerobot/towel_rlt_round_001_lerobot
lerobot-edit-dataset \
  --repo_id=towel_all_merged \
  --operation.type=merge \
  --operation.repo_ids="['towel_expert_lerobot','towel_warmup_lerobot','towel_rlt_round_001_lerobot']"

# 9. 继续训练 actor-critic：不需要 --resume，自动加载 outputs/rlt/policy/towel_td3/checkpoints/last
rlt-policy-train \
  --dataset.root=/root/.cache/huggingface/lerobot/towel_all_merged \
  --dataset.repo_id=towel_all_merged \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_token/checkpoints/last/rl_token.pt \
  --output-dir=outputs/rlt/policy/towel_td3 \
  --device=cuda \
  --wandb.enable=true \
  --wandb.disable_artifact=true

# 10. 最终测试
rlt-collect --mode eval \
  --task "Fold the towel and put it on the edge of the table" \
  --base-policy-path=/mnt/data/lhm/Evo-RL/checkpoints/towel300_0408/pretrained_model \
  --token-checkpoint=outputs/rlt/token/towel_token/checkpoints/last/rl_token.pt \
  --policy-checkpoint=outputs/rlt/policy/towel_td3/checkpoints/last/rlt_policy.pt \
  --record-dir=/mnt/data/eval_records/towel_rlt_final \
  --left-can-port can0 \
  --right-can-port can1 \
  --cameras base:150622073629 left_wrist:352122273179 right_wrist:409122272986 \
  --duration 0.02 \
  --safe-mode
```

---

## 18. 开发完成标准

必须满足以下条件，才认为本 RLT 工程实现完成：

1. `rlt-token-train --help`、`rlt-policy-train --help`、`rlt-collect --help` 可正常运行。
2. 不执行任何 RLT 命令时，原有 `lerobot-arx5-dual-infer`、`process_arx5_raw_train_dataset`、`lerobot-edit-dataset`、`lerobot-train`、`lerobot-value-train` 行为不变。
3. `rlt-token-train` 训练时 base pi05 所有参数梯度为 None 或 `requires_grad=False`。
4. `rlt-policy-train` 不向 dataset 目录写入任何新字段、parquet、annotation 或 batch 文件。
5. `rlt-policy-train` 日志明确打印：

```text
num_replay_chunks=N_current
seen_replay_chunks=N_seen
new_replay_chunks=N_new
critic_updates=5*N_new
actor_update_every=2 critic updates
chunk_length=10
stride=2
```

6. `rlt-collect --mode rlt` 可用原 `D -> 0/1/2` 完成 success/failure/abandon；VR 接管后转换出的 LeRobotDataset 中 `complementary_info.is_intervention` 正确为 1。
7. `rlt-collect --mode eval` 默认不写 `raw-train-record-dir`，不会被误合并回训练集。
8. 所有 checkpoints 能在不同进程中重新加载。

---

## 19. 不应实现的内容

为避免偏离需求，以下内容明确不在本工程中实现：

1. 不实现 π0.6；只使用 pi05。
2. 不实现 VLA 微调或 LoRA 微调。
3. 不实现 LIBERO 或任何仿真环境。
4. 不实现 base VLA 与 RL policy 的自动 handover classifier。
5. 不实现 critical phase detection；整个 episode 均为 critical phase。
6. 不实现异步 “robot rollout while training”。
7. 不新增数据处理、合并、格式转换脚本。
8. 不修改 LeRobotDataset schema。
9. 不保存离线 RLT batch 到 dataset。
10. 不使用 ACP/value pipeline 替代 TD3 critic。

---

## 20. 论文与本工程的对应关系

| 论文概念 | 本工程落地 |
|---|---|
| `f(s, l; theta_vla)` | frozen pi05 PaliGemma VLM final image token embeddings。 |
| `z_rl` | `RLTokenModule.encode(z)` 输出的 2048-d token。 |
| `L_ro` | `rlt-token-train` 的 masked MSE reconstruction loss。 |
| optional VLA fine-tuning | 固定不实现，等价于 `alpha=0`。 |
| warmup `N_warm` | 使用原 ARX5 base VLA 命令采集 warm-up episodes，再 merge 到 dataset。 |
| replay buffer `B` | `rlt-policy-train` 从 merged LeRobotDataset 动态 materialize 的 in-memory replay tensors。 |
| human intervention | 原 ARX5 VR takeover；转换后 `is_intervention=1`；训练时 human action 覆盖 reference。 |
| sparse success/failure reward | `episode_success` 转 terminal reward：success=1，failure=0。 |
| action chunk `C` | 固定 `C=10`。 |
| subsampling stride | 固定 `stride=2`。 |
| TD3 critic | twin Q + target networks + min-Q target + target smoothing。 |
| two critic updates per actor update | `critic_updates_per_actor_update=2`。 |
| update-to-data ratio 5 | 对新增 replay chunks 执行 `5 × new_chunks` 次 critic update。 |
| reference action dropout | 0.1→0.5 线性递增；dropout 样本 `ref=0` 且 `beta_eff=0`。 |

## 21. 重要复现约定：

1. rlt-policy-train 首次运行从 dataset stats 初始化 normalizer；resume 时必须从 checkpoint 加载 normalizer，不允许用新 merged dataset stats 覆盖。
2. VLA reference chunk 在 replay materialization 时动态采样，但采样随机种子必须由 dataset_repo_id、episode_index、frame_index、base_policy_path 和 rlt_reference_seed 决定，保证 resume 可复现。
3. RLToken decoder 的 memory 只能是 z_rl，不得传入 encoder full sequence；decoder loss、decoder self-attention 和 encoder attention 都必须正确处理 invalid/padded tokens。
4. 论文 critic/actor 输入包含 proprioceptive position and velocity，复现时暂时只用 position，无需包含 velocity。

