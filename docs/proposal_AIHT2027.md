# 魔搭 AI 公开赛 2027 报名提案（主选 4.2 + 备选 4.3 · FinEvo 在线市场行为自进化升级版）

- **参赛选手**：张明旺（浙江大学硕士研究生）
- **魔搭个人主页**：`https://modelscope.cn/profile/AAAlife`
- **GitHub 主页**：`https://github.com/ST-q`
- **参赛开源仓库（10/10 单测 · 15年×三股池×高中低频博弈与 22 方法 Arena）**：`https://github.com/ST-q/FinRSI-Agent`
- **魔搭创空间 7-Tab 交互演示台（Streamlit）**：`https://modelscope.cn/studios/AAAlife/FinRSI-Studio`
- **魔搭 Hub 同步评测基准**：`https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench`

---

## 赛事官网在线提交精炼版（受限于平台表单总 JSON <= 1024 字符）

```text
【背景与PR】浙大硕士(https://github.com/ST-q )，深耕量化多因子与自进化Agent，提交微软量化PR(microsoft/RD-Agent#1620,#1621)与长程Agent修复(bytedance/deer-flow#9911)，完成IQuest竞赛FA3算子加速。
【主选4.2三端开源：自进化金融AI FinEvo】代码: https://github.com/ST-q/FinRSI-Agent ；在线创空间: https://modelscope.cn/studios/AAAlife/FinRSI-Studio ；评测集: https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench
突破AQuA(arXiv:2608.12841)/Qlib/RD-Agent离线搜索+测试冻结痛点，构建「6维市场行为感知+10年情景核记忆+CUSUM漂移更新+在线Qwen4动态合成与淘汰AST符号因子」闭环(T+H因果门控0泄露)：1)28龙头多模态(巨潮首次披露+事件)流式评测RankIC达+0.0682(22方法第1，超AQuA的-0.031)；2)沪深300/中证500/中证2000共298股83.8万日线(10年训练12-21→5年回测22-26×高频2D/中频5D/低频20D)连续5年正IC，中证2000样本外RankIC达+0.092~+0.148(NW-t达9.6~13.3)。
【备选4.3】行为核记忆、技能合成与门控回退底座可直接迁移至4.3长程任务与AGX博弈赛季。
```

---

## 完整技术提案正文（导师评审扩展版）

### 一、选题动机与过往相关经历
我是浙江大学硕士研究生，研究与工程方向长期聚焦「量化金融多因子投研」与「自演化 AI Agent 运行时（Harness）」的交叉领域，同时具备底层推理算子优化经验，与主选课题 4.2 及备选课题 4.3 高度契合：
1. **自动化研发与 Agent 框架开源贡献（GitHub: `https://github.com/ST-q`）**：
   - `microsoft/RD-Agent`（自动化研发与量化因子演化智能体）：提交因子评测器大规模数值溢出与 Spearman RankIC NaN 修复（`https://github.com/microsoft/RD-Agent/pull/1620`）及 CoSTEER 跨轮演化知识图谱精确错误匹配修复（`https://github.com/microsoft/RD-Agent/pull/1621`）；
   - `bytedance/deer-flow`（深度研究长程 Agent Harness）：提交多格式文档转换后的上下文字符预算统计修复（`https://github.com/bytedance/deer-flow/pull/9911`）。
2. **量化投研与高性能系统实践**：长期构建严格时间截点（Point-in-Time）多因子研发与截面 IC/RankIC/Barra 风险归因回测体系；在 IQuest 竞赛中完成《View Sink Attention：基于 FlashAttention-3 融合 8 个 Sink Token》底层算子融合加速。

### 二、主选课题 4.2 核心突破：超越 `AQuA (arXiv:2608.12841)` 的在线市场行为自适应自进化金融 AI（`FinEvo`）
现有量化自演进工作（如 `AQuA: arXiv:2608.12841v3`、`Qlib`、`RD-Agent` 静态切分模式）采用 **离线研发期搜索 + 部署测试期完全冻结（Offline-Frozen）** 范式，且因子挖掘与模型适应割裂，一旦遭遇 A 股市场参与者行为突变（如 2020–2021 机构核心资产抱团瓦解、微盘流动性冲击、题材高换手退潮），静态挖掘出的因子即发生严重 Alpha 衰减乃至反向崩塌。

为此，我们在开源仓库 `FinRSI-Agent`（Apache-2.0）中构建了 **100% 因果门控（仅在 `T+H` 远期标签真实收盘兑现 `<= t` 后解锁反馈，`0` 前视泄露）的运行期市场行为自适应持续自进化系统 `FinEvo`**：
1. **6 维实时市场参与者行为传感器（`MarketBehaviorSensor`）**：实时刻画动量/反转自相关、高换手拥挤溢价、ROE 质量资金流向、巨潮首次披露盈余漂移敏感度、截面离散度与羊群压力；
2. **10 年情景行为核记忆 + CUSUM 概念漂移在线镜像下降 + 动态 Barra 风格风险中性化**：实时匹配历史上相似行为状态下的有效博弈结构，并在检测到风格漂移时动态剥离极端波动率/高 Beta 暴露；
3. **魔搭在线 `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen3.8-Flash-Next` 动态白名单 AST 符号因子诞生与凋亡（`Skill Birth & Apoptosis`）**：盘中行为漂移触发大模型结合实时行为指纹诊断并合成全新 Python AST 符号因子，经已兑现影子窗口生存门控（`Shadow Survival Gate`）核验后动态入池，自动淘汰衰退因子。

### 三、多尺度实证结果（全部 0 前视泄露，10/10 单元防泄露测试通过）
1. **28 龙头多模态（巨潮首次实际披露财报 + 事件 + 日线）22 方法同台评测（`2024–2026`）**：
   - 离线冻结的 `AQuA-Sealed-DSL-Frozen` 留出期 RankIC 跌至 `-0.0309`（多头超额 `-17.99%`），`Qlib-LGBM` 为 `-0.0254`，`RDAgent-CoSTEER` 为 `-0.0427`；
   - **`FinEvo-LiveQwen3.8-Flash-Online`** 取得 **RankIC `+0.0682`（22 方法第 1，行业中性 RankIC `+0.0572`）**；**`FinEvo-LiveQwen4-35B-Online`** 取得 **五分位单调性 `+0.90`（第 1）、Q5-Q1 年化价差 `+54.26%`（第 1）、Qlib 多头超额 `+30.92%`（IR `+1.46`）**。
2. **15 年跨周期（10 年训练 `2012–2021` → 5 年样本外持续进化回测 `2022–2026`）× 三大宽基股池（`沪深300` / `中证500` / `中证2000` 共 298 股 `837,839` 条因果后复权日线）× 高中低频（高频 `2D` 微观 T+1 隔夜日内博弈 / 中频 `5D` 拥挤度反转 / 低频 `20D` 慢动量质量锚定）**：
   - 离线在 `2020–2021` 选因子的 `AQuA-Sealed-DSL` 在沪深300与中证500全线翻负（5 年样本外 RankIC `-0.028 ~ -0.049`）；
   - **`FinEvo-LiveQwen4-MultiGame`**（在线执行 45 次 `Qwen4-35B-A3B` 行为诊断并存活 25 个新 AST 因子）在 **三大股池所有高/中频博弈周期连续 5 年（2022–2026）全部保持正 RankIC（`5/5`）**，并在 **中证2000** 取得样本外 **2D RankIC `+0.0920`（NW t `+13.28`，扣双边 28bps 后年化超额 `+2.19%`，Sharpe `+1.19`）、5D RankIC `+0.1083`（NW t `+9.95`）、20D RankIC `+0.1484`（NW t `+9.59`，年化超额 `+3.98%`，Sharpe `+1.45`，PSR `100%`）**！

### 四、备选课题 4.3 解题思路与共享 Harness 迁移设计
`FinRSI-Agent` 底层的因果行为核记忆、白名单代码技能动态合成与影子验证自动回滚底座已与金融领域逻辑完全解耦。若匹配至课题 4.3，可在平台统一开源基座模型与魔搭 xGPU 环境下直接迁移至两周封闭赛季的长程任务与 AGX 9 款博弈游戏（含最后 2 款未知规则新游戏的跨任务快速适应与防退化回滚）。
