# mcc-snn: A Minimal-Consciousness, Delay-Memory & GW‑Routed Modular SNN

目标：打造一个具备最小意识核（MCC）、自发脉冲、主动思考与自我探索、元学习、世界模型、延迟记忆（D‑MEM）及GW 路由的条件计算（MoE）能力的脉冲神经网络（SNN）。
理念：Autonomy‑first（主体性优先）。默认不依赖外部工具；在不确定且内部知识不足时才可“对照实验式”有限开启外部资源。
收益：在可解释与生物启发的基础上实现能耗友好（事件驱动+条件计算）、可塑结构增长与从词/短语到句子+图像/视频的跨模态学习。

## 目录

- 一页总览
- 设计原则
- 系统架构
- 项目结构
- 安装与依赖
- 快速开始
- 核心模块说明
- 最小意识核（MCC）
- 延迟记忆子网（D‑MEM）
- 世界模型（预测编码）
- 元学习与内在动机（好奇心）
- GW 路由 + 条件计算（MoE）
- 结构增长/修剪（Evo‑Fuzzy）
- 训练课程与日程
- 配置文件示例
- 关键伪代码与接口骨架
- 评估指标与可视化
- 能耗与稀疏度核算
- 常见故障与修复
- 路线图
- 贡献指南
- 许可
- 术语表

## 一页总览

MCC（最小意识核）：Pacemaker/Noise（自发/节律） + Salience/Novelty（显著/新奇） + Global Workspace（点火/广播） + Working Memory（短保持/序列绑定） + Meta‑Monitor（内省：置信/不确定/冲突）。

D‑MEM（延迟记忆）：使用可塑的突触/传导延迟 + 权重，形成时空链与重放；独立子网，支持 write/read/consolidate/erase 四门控。

世界模型（WMdl）：脉冲预测编码回路（自上而下预测 + 误差驱动学习），可在静默期进行内在想象与反事实。

元学习/好奇心：三因子学习（STDP×调质）；内在奖励 r_int = w₁ LP + w₂ Surprise·(1-boredom) + w₃ Novelty + w₄ Empowerment；点火片段加成。

GW‑MoSNN（条件计算）：固定感知前端+GW 点火+丘脑样门控路由到少数专家（K≪M）处理，减少计算量与能耗。

Evo‑Fuzzy 结构塑形：按惊讶/拥塞/熵/能耗决定微列（μCol）的复制‑变异‑重连与修剪；模糊聚类为 μCol/神经元赋予多重角色隶属度。

课程：S0（自发/弱刺激）→ S1（词/短语↔图像）→ S2（句子↔图像/槽位）→ S3（视频事件分段/叙述）。

## 设计原则

Autonomy‑first：默认只用内部记忆与技能学习；外部工具可选且可关闭。

条件计算：GW 决定路由到少量专家，其余专家静默（零突触运算）。

延迟记忆为一等公民：通过延迟可塑性存储序列与情景，天然可重放与补全。

近临界运行：分支因子 κ≈1，既敏感又不爆震。

能耗与稀疏：事件驱动、掩码屏蔽、脉冲预算与稀疏正则。

可解释与可观测：点火/广播/重放/内省/好奇心等均有可视化与指标。

## 系统架构
感知编码(语音/图像/视频) ──→ 皮层SNN ─────────────────────────────────┐
            │                                                       │
            └─→ MCC = {Pacemaker, Salience, GW, WM, Meta} ─────┐   │
                                                               │   │
             世界模型 WMdl(预测编码/想象)  ←───────────────┐   │   │
             元学习(Meta-Learn: 三因子/门控/慢快权重)     │   │   │
             记忆 D‑MEM(延迟链) ⇄ (write/read/consolidate/erase) │   │
                                                               │   │
             GW‑Router(丘脑样门控) ─→ 选择 K 个专家 EX₁..EX_K ─┘   │
                                                               │   │
             合并/读出 → 行为/报告/语言                         │   │
             内在奖励 r_int & 外在奖励 r_ext → 学习更新           └──┘

## 项目结构
mcc-snn/
├─ mcc_snn/
│  ├─ core/                 # MCC
│  │  ├─ pacemaker.py
│  │  ├─ salience.py
│  │  ├─ workspace.py
│  │  ├─ wm.py
│  │  └─ introspect.py
│  ├─ memory/
│  │  ├─ delay_mem.py       # D‑MEM: 延迟层 + HDP 更新 + 门控 API
│  │  └─ episodic_index.py  # 键值索引与指纹（可选）
│  ├─ worldmodel/
│  │  ├─ pred_code.py
│  │  └─ imagination.py
│  ├─ meta/
│  │  ├─ plasticity.py      # STDP + 资格迹 + 第三因子
│  │  ├─ eprop_head.py      # e-prop / surrogate 读出与策略
│  │  └─ evo_fuzzy.py       # 结构增长/修剪 + 模糊聚类
│  ├─ router/
│  │  ├─ router.py          # GW→Top-K 路由 + 负载均衡
│  │  └─ experts.py         # 专家集合与掩码层
│  ├─ agents/
│  │  ├─ actor_critic.py
│  │  └─ curiosity.py
│  ├─ skills/               # 可选：内部技能模块
│  ├─ utils/
│  │  ├─ encoders.py        # Poisson/Latency/DVS
│  │  ├─ masks.py           # MaskLinear/MaskConv
│  │  ├─ energy.py          # 统计 synops/spikes
│  │  └─ viz.py
├─ configs/
│  ├─ s0_minimal.yaml
│  ├─ s1_words.yaml
│  ├─ s2_sentence.yaml
│  ├─ s3_video.yaml
│  └─ moe_router.yaml
├─ scripts/
│  ├─ train.py
│  ├─ eval_ignition.py
│  ├─ eval_memory.py
│  ├─ eval_lang.py
│  ├─ eval_router_energy.py
│  └─ gen_toy_data.py
├─ tests/
│  ├─ test_delay_mem.py
│  ├─ test_router_mask.py
│  └─ test_ignition.py
├─ README.md
└─ pyproject.toml / setup.cfg

## 安装与依赖

Python 3.10+

建议后端：PyTorch + SpikingJelly（activation_based）
也可替换为 Norse / snnTorch / Brian2（需适配 backends 层）。

### 示例安装

python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio   # 按你的 CUDA 环境选择版本
pip install spikingjelly numpy pyyaml matplotlib tqdm tensorboard
pip install scipy scikit-learn
pip install -e .

## 快速开始
1) S0：自发与点火（无外部输入）
python scripts/train.py --config configs/s0_minimal.yaml --duration 180
python scripts/eval_ignition.py --logdir runs/s0_minimal/last


预期：无输入仍有稀疏自发（0.5–5Hz），偶发点火且不爆震；κ≈1±0.05。

2) S1：词/短语 ↔ 图像（延迟记忆写入/检索）
python scripts/gen_toy_data.py --task words_images
python scripts/train.py --config configs/s1_words.yaml
python scripts/eval_memory.py --logdir runs/s1_words/last
python scripts/eval_lang.py   --logdir runs/s1_words/last --task naming


预期：词-图命名成功率↑；D‑MEM 提示‑检索成功且重放时间误差在可控范围。

3) 条件计算（GW‑Router 节能对照）
python scripts/train.py --config configs/moe_router.yaml
python scripts/eval_router_energy.py --logdir runs/moe_router/last


预期：与全局密集模型相比，synops/spikes 明显下降，精度不降或略升。

## 核心模块说明
### 最小意识核（MCC）

Pacemaker/Noise：Izhikevich/ALIF + OU 噪声；提供 θ/γ 节律与自发脉冲。

Salience/Novelty：由预测误差/冲突估计显著性，调制 GW 阈值/学习率。

GW（Global Workspace）：软 k‑WTA + 慢突触（NMDA/α函数）；超过阈值触发点火并广播。

WM（工作记忆）：短时保持与序列绑定（θ‑γ 分块）。

Meta‑Monitor：读出置信/不确定/冲突；决定是否写入记忆/是否探索/是否巩固。

### 关键超参（起点）

mcc:
  pmc: {N:64, ring_delay_ms: 8, ou_sigma: 0.6, target_rate_hz: 3.0}
  sn:  {err_tau_ms:50, gain_max: 2.0}
  gw:  {hubs:160, ignite_thr:0.58, nmda_tau_ms:100, wta_inh:0.85, k_select:2}
  wm:  {microcolumns:3, neurons_per_uCol:[80,20], stf_tau_ms:200}
  mm:  {conf_window_ms:300, temp_base:0.7}

### 延迟记忆子网（D‑MEM）

机制：为每条突触维护权重 w与离散延迟 d∈[0,Dmax]；通过延迟可塑性（HDP）让 t_pre + d 对齐 t_post*，配合 STDP 学到序列链。

接口：write(key, seq) / read(cue) / consolidate() / erase(policy)，由 GW+Meta 门控。

键编码：θ‑γ 相位+稀疏群体编码，减少链间串扰。

### D‑MEM 配置片段

memory:
  delay: {dmax: 120, dt_ms: 1, eta_d: 0.1, delta_step: 1, delay_entropy_reg: 1e-4}
  stdp:  {A_plus:0.01, A_minus:0.012, tau_plus:20, tau_minus:20}
  gates: {write_thr:{surprise:0.7, conf:0.3}, consolidate_interval_s:180, erase_policy:"low_use"}

### 世界模型（预测编码）

路径：感觉编码 → 预测 → 误差 → 更新；误差进入 Salience/Meta 形成内在动机与门控信号。

静默/睡眠：D‑MEM 重放 → WMdl 想象 → 慢权重巩固，防灾变遗忘。

### 元学习与内在动机（好奇心）

三因子学习：Δw ∝ STDP_eligibility × m(t)，其中 m(t)=β₁RPE + β₂LP + β₃Surprise + β₄Empowerment。

内在奖励：r_int = w₁LP + w₂Surprise·(1-boredom) + w₃Novelty + w₄Empowerment；点火片段×boost。

可塑性门控：Enable = 1{Surprise>τ_s ∧ Conf<τ_c ∧ Energy<τ_e}。

e‑prop/替代梯度：用于读出/策略/值函数头，保障端到端稳定。

### GW 路由 + 条件计算（MoE）

思路：固定感知前端（稀疏特征）→ GW 点火 → Router 计算专家打分，Top‑K 专家被丘脑样门控打开；其余专家掩码=0（不产生突触运算）。

负载均衡：加入均衡损失与容量限制，避免“热专家”。

与 D‑MEM 耦合：将“路由键/专家ID/相位”写入 D‑MEM，回忆时直达相关专家以进一步节能。

### Router 配置片段

router:
  experts: {M:16, K:2}
  proto_dim: 64
  balance: {z_loss: 1e-3, usage_ema_tau: 1000}
  mask_type: "binary"  # 真屏蔽突触计算

结构增长/修剪（Evo‑Fuzzy）

指标：惊讶 S、拥塞 C、表示熵 H、能耗 E、校准/进步 R；

模糊规则：如 IF S高 ∧ C高 ∧ H低 ∧ E可用 → Grow强；

单位：微列（μCol）复制‑变异‑重连；低效 μCol 修剪/合并；

近临界调参：在线估计 κ，调 I→E、适应电流与噪声至 κ≈1。

## 训练课程与日程

S0 自发/弱刺激（仅内在动机）：稳定 κ≈1、可观测点火；D‑MEM 学基本链。

S1 词/短语 ↔ 图像：θ‑γ 键控写入；命名/对齐任务；可选少量外部“词典”对照（默认关闭）。

S2 句子 ↔ 图像（槽位）：agent/verb/patient 以相位/时间窗分配；评估结构泛化。

S3 视频事件：以点火峰作片段边界；写入事件链；评估分段 F1 与叙述一致性。

条件计算贯穿全程：先 K=1 再逐步升到 2/3；保持均衡与能耗优势。

## 配置文件示例

### configs/s0_minimal.yaml

backend: {engine: torch-spkj, device: cuda}
mcc:
  pmc: {N:64, ring_delay_ms:8, ou_sigma:0.6, target_rate_hz:3.0}
  sn:  {err_tau_ms:50, gain_max:2.0}
  gw:  {hubs:120, ignite_thr:0.6, nmda_tau_ms:100, wta_inh:0.8, k_select:2}
  wm:  {microcolumns:2, neurons_per_uCol:[80,20], stf_tau_ms:200}
  mm:  {conf_window_ms:300}
memory:
  delay: {dmax:100, dt_ms:1, eta_d:0.1, delta_step:1}
  stdp:  {A_plus:0.01, A_minus:0.012, tau_plus:20, tau_minus:20}
plasticity:
  third_factor: {rpe:0.3, lp:0.4, surprise:0.2, empower:0.1, ignition_boost:2.0}
curiosity:
  w: {lp:0.45, surprise:0.25, novelty:0.2, empower:0.1}
runtime: {dt_ms:1.0, duration_s:180, seed:2025}
logging: {tensorboard:true, logdir:runs/s0_minimal}
safety:  {spike_budget_per_s: 2.0e6}


### configs/s1_words.yaml

include: configs/s0_minimal.yaml
dataset: {name: toy_words_images, stage: S1}
router:  {experts:{M:8, K:1}, balance:{z_loss:1e-3}}
evo:
  eval_interval_s: 120
  theta_g: 0.65
  budget: {spike_per_s:2.0e6, max_total_neurons:120000}
  mutation: {w_sigma:0.05, rewire_p:0.03}


### configs/moe_router.yaml

include: configs/s1_words.yaml
router:
  experts: {M:16, K:2}
  balance: {z_loss:1e-3, usage_ema_tau:1000}
  mask_type: binary
energy:
  log_synops: true
  compare_dense: true

## 关键伪代码与接口骨架

### 延迟层（核心前向，示意）

# mcc_snn/memory/delay_mem.py
class DelayLayer(nn.Module):
    def __init__(self, n_pre, n_post, dmax, dt_ms=1):
        ...
        self.W = nn.Parameter(torch.zeros(n_post, n_pre))
        self.D = nn.Parameter(torch.randint(low=0, high=dmax+1, size=(n_post, n_pre)),
                              requires_grad=False)  # 整数延迟
    def forward(self, pre_spikes):  # [B, n_pre, T]
        # 用环形缓冲 + scatter_add 实现 I_syn[t + D] += W * pre_spike[t]
        ...
        return I_syn  # [B, n_post, T]
    def update_delays(self, pre_ts, post_peak_ts, m):  # HDP：对齐到 post 峰
        # D ← D + round(clip(η_d * (post_peak_ts - (pre_ts + D)), -1, +1))
        ...


### GW 点火 + 路由（Mask 触发条件计算）

# mcc_snn/router/router.py
class GWRouter(nn.Module):
    def __init__(self, M, K, proto_dim, balance):
        ...
    def route(self, z_gw, context):
        scores = self.scorer(z_gw, context)     # 与专家原型相似度
        topk = scores.topk(self.K, dim=-1).indices
        mask = torch.zeros_like(scores).scatter_(1, topk, 1.0)  # [B, M]
        bal_loss = balance_regularizer(scores)  # 均衡损失
        return mask, bal_loss


### 掩码层（零突触运算）

# mcc_snn/utils/masks.py
class MaskLinear(nn.Linear):
    def forward(self, x, mask_row=None, mask_col=None):
        w = self.weight
        if mask_row is not None: w = w * mask_row[:, None]
        if mask_col is not None: w = w * mask_col[None, :]
        return F.linear(x, w, self.bias)


### 训练循环（简化版）

for batch in loader:
    x = encode(batch)                    # 稀疏感知前端
    pacer = pmc.step(); sal = salience(err_hist, pacer)
    ign, z_gw = gw(x, sal, pacer)        # 点火-广播
    mask, L_bal = router.route(z_gw, context=wm.state)

    y_parts, energy_cost = [], 0.0
    for e in active_experts(mask, K):
        y_e = experts[e](x)              # 仅 K 个专家计算
        y_parts.append(y_e); energy_cost += log_synops(y_e)

    y = merge(y_parts)
    r_ext = task_reward(y, batch)
    r_int = curiosity(err_now, err_ema_prev, err_ema_now, meta, ign, s=z_gw, a=None, s_next=None)
    r_tot = r_ext + lam * r_int

    # 局部三因子 + e-prop 头
    plasticity.update(pre, post, modulator=r_tot.detach())
    eprop_head.update(z_gw, y, r_tot)

    # D‑MEM：根据门控写/读/巩固/擦除
    if gates.write(meta, sal, energy_cost): delay_mem.write(key=z_gw, seq=x)
    if need_recall: recall = delay_mem.read(cue=z_gw)

    # 结构成长/修剪
    evo_fuzzy.step(metrics={'surprise':err_now, 'congestion':gw.queue(),
                            'entropy':rep_entropy(z_gw), 'energy':spike_rate(),
                            'calib':meta.calibration})

    # 近临界调参
    tune_EI_to_target(kappa_estimate(), target=1.0)

    loss = task_loss(y, target) + γ*L_bal + λ_energy*energy_cost
    loss.backward(); optimizer.step(); optimizer.zero_grad()

## 评估指标与可视化

意识样动态：点火指数、广播覆盖度峰值、P3/晚正成分样脉冲波形（近似指标）；

延迟记忆：提示‑检索成功率、重放时间误差（ms）、链干扰率；

近临界：分支因子 κ 分布、雪崩幂律；

好奇/主动学习：LP 曲线、RND 误差随访问衰减、赋能下界上升；

条件计算节能：synops/spikes/s、活跃专家数 K 的利用率、负载均衡曲线；

语言/多模态：ABX（音系）、词‑指称命名成功率、槽位‑填充准确率、句子‑图像对齐 NDCG；

内省校准：Brier/ECE、type‑2 AUROC；

主体性：外部工具关闭与开启对照（若启用），外部依赖率随时间下降。

## 能耗与稀疏度核算

全局密集：E_dense ≈ E_sens + M·E_ex

GW‑MoSNN：E_mod ≈ E_sens + E_router + K·E_ex

理论节能比：E_mod / E_dense ≈ K/M（当 E_router 可忽略）

代码侧记录：synops、spikes/s、活跃比例、路由命中分布。

## 常见故障与修复

自发爆震：提升 I→E、增大适应电流、降低 OU σ 或增相关时间、提高 GW 阈值/抑制。

延迟塌缩：增加延迟熵正则、扩大 dmax、延迟更新单步裁剪±1。

路由塌缩（热专家）：增大均衡损失、容量限制、温度退火、周期性再均衡。

被噪声“好奇”诱捕：用 LP 主导的内在奖励，并对 RND 做访问衰减；不确定度门控探索温度。

灾变遗忘：固定节律睡眠/静默重放，将快权重痕迹灌入慢权重；必要时结构冗余与修剪。

扩张过快：拉长评估间隔，设置“先修剪后扩张”，硬性脉冲预算上限。

## 路线图

v0：MCC 自发+点火；D‑MEM 写/读；基本评估脚本

v1：GW‑Router 条件计算；能耗统计与对照

v2：S1 词/短语↔图像；LP 主导好奇；近临界调参自动化

v3：S2 句子槽位；结构增长/修剪（Evo‑Fuzzy）

v4：S3 视频事件；睡眠/巩固；主体性与外部依赖对照

v5：硬件映射/更多后端（可选）

## 贡献指南

代码风格：ruff/black/isort（可选）

单元测试：pytest -q（覆盖：延迟层、路由掩码、点火检测）

提交信息：feat: / fix: / docs: / refactor: / perf: / test:

PR 请附：运行截图（点火曲线/延迟回放/路由能耗图）与配置文件。

## 许可

建议 MIT 或 Apache‑2.0。
示例（MIT）：

MIT License
Copyright (c) 2025 ...
Permission is hereby granted, free of charge, to any person obtaining a copy...

## 术语表

MCC：Minimal Consciousness Core，最小意识核

GW：Global Workspace，全局工作区/点火-广播

D‑MEM：Delay‑based Memory，基于延迟的记忆子网

HDP：Hebbian Delay Plasticity，延迟可塑性规则

LP：Learning Progress，学习进步

MoE：Mixture of Experts，专家混合/条件计算

κ：分支因子，近临界性指标

synops：突触运算次数估计，用于能耗近似统计
