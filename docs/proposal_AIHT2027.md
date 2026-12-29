# 魔搭 AI 公开赛 2027 报名初步提案（主选 4.2 + 备选 4.3）

- **参赛选手**：张明旺（浙江大学硕士研究生）
- **魔搭个人主页**：`https://modelscope.cn/profile/AAAlife`
- **GitHub 主页**：`https://github.com/ST-q`
- **参赛开源仓库（已上线可复现基线、28 股真实多模态 PIT 与 10 策略 RSI Arena）**：`https://github.com/ST-q/FinRSI-Agent`
- **魔搭创空间交互演示台（Streamlit）**：`https://modelscope.cn/studios/AAAlife/FinRSI-Studio`
- **魔搭 Hub 同步评测基准**：`https://modelscope.cn/datasets/AAAlife/FinRSI-OpenWorld-Bench`

---

## 表单填报正文（可直接提交）

【一、选题动机与过往相关经历】
我是浙江大学硕士研究生，研究与工程方向长期聚焦「量化金融多因子投研」与「自演化 AI Agent 运行时（Harness）」的交叉领域，同时具备底层推理算子优化经验，与主选课题 4.2 及备选课题 4.3 高度契合：
1. 自动化研发与 Agent 框架开源贡献（GitHub: https://github.com/ST-q ）：
   - microsoft/RD-Agent（自动化研发与量化因子演化智能体）：提交因子评测器大规模数值溢出与 Spearman RankIC NaN 修复（https://github.com/microsoft/RD-Agent/pull/1620 ）及 CoSTEER 跨轮演化知识图谱精确错误匹配修复（https://github.com/microsoft/RD-Agent/pull/1621 ）；
   - bytedance/deer-flow（深度研究长程 Agent Harness）：提交多格式文档转换后的上下文字符预算统计修复（https://github.com/bytedance/deer-flow/pull/9911 ）。
2. 量化投研与高性能系统实践：长期基于 SuperMind / AkShare 构建严格时间截点（Point-in-Time）多因子研发与截面 IC/RankIC 风险归因回测体系；在 IQuest 竞赛中完成《View Sink Attention：基于 FlashAttention-3 融合 8 个 Sink Token》底层算子融合加速。

【二、主选课题 4.2 理解、解题架构与已开源原型（FinRSI-Agent）】
开放世界股票投研智能体的三大核心痛点在于：① 财报报告期与实际披露日混淆、盘后复盘混入导致的隐性前视泄露；② 仅凭单一收益曲线或主观 LLM 自评导致的过拟合；③ 将单轮提示词反思误作 RSI，或无门控自修改导致风格切换期能力崩塌。
为此，我已预先搭建并开源可一键复现的参赛原型仓库 FinRSI-Agent（Apache-2.0，原生接入魔搭 API-Inference Qwen 模型与 AkShare 接口）：https://github.com/ST-q/FinRSI-Agent
1. 数据层严格防前视泄露（PITSnapshotStore）：精确区分财报会计期（report_period）与公告披露时间戳（published_at），自动拦截盘后复盘（is_post_market_recap）及未到 T+5 兑现期的收益标签，配套不可篡改的 RetrievalAuditLog 与防泄露单测，确保零未来信息泄露。
2. 确定性过程核验与多维回测协议：摒弃主观 LLM-as-Judge，采用确定性程序逐条核验 Agent 引用财务/行情数值精度与时间戳合法性（Process Score），联合评估方向准确率、截面 IC/RankIC/ICIR、扣费后多空组合夏普比率/最大回撤/换手率、置信度校准误差 ECE，以及跨市场工况（牛市成长、高波回撤、震荡轮动）泛化能力。
3. 验证门控与自动回滚的受控 RSI（ControlledRSIHarness）：构建「L1 归因轨迹缓冲 + L2 工况作用域语义规则压缩」双层记忆与版本化量化技能库（PEAD 盈余公告漂移、信源可靠度过滤、高波回撤反转保护、波动率置信度校准）。每轮演化在 T+5 标签兑现后进行结构化错误归因，候选补丁须通过时序验证窗口（Validation Gate）综合指标与最差工况下界检验方可合入 VersionLedger，过拟合有害修改自动触发 Rollback；留出测试集全程 freeze() 锁死。
4. 首版 3 轮 RSI 五组消融实测结果：在覆盖科技半导体、新能源、生物医药、大消费 4 大板块 24 只标的的留出窗口测试中（0 前视泄露），FinRSI-Full-Gated 相比无更新基线与单轮反思，RankIC 从 -0.0393 / -0.0355 提升至 +0.2254（ICIR +0.76），方向准确率提升 +10.07% 至 57.99%，夏普比率达 +2.99（最大回撤 3.09%），成功自动回滚第 3 轮过拟合反手补丁（对比无门控 RSI 在牛市工况崩塌至 -0.0896），在三类风格切换工况下均保持正 RankIC。

【三、备选课题 4.3 解题思路与共享 Harness 迁移设计】
FinRSI-Agent 底层的 ControlledRSIHarness 已将「双层记忆分层与遗忘合并、任务后成败归因复盘、可组合代码/策略技能合成、固定预算上下文压缩、自我修改检查点与有害修改自动回退」解耦为通用长程自演化底座。若匹配至课题 4.3，可在平台统一开源基座模型与魔搭免费 xGPU 托管环境下，将该验证门控自演化 Harness 直接适配至两周封闭赛季的通用长程任务与 AGX 9 款博弈游戏（含最后 2 款未知规则新游戏的跨任务快速迁移与防退化回滚）。

【四、希望深入探索的问题】
1. 非平稳风格剧烈切换下，如何设定记忆遗忘衰减与验证门控统计显著性阈值，兼顾快速工况适应与历史核心能力留存；
2. 在固定调用预算下，如何让中小参数开源 Qwen 模型通过结构化技能沉淀减少冗余推理 Token，并在 A 股与港美股跨市场评测中实现稳定正增益，最终沉淀为魔搭与社区可复用的金融 RSI 标准基准与插件。
