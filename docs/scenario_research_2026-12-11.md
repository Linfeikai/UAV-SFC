# UAV-SFC 场景重设：文献与低成本诊断（2026-12-11）

本次目标是寻找能体现联合运动与部署算法作用的合理场景。完成的是近期文献检索、现有代码机制审计和5组静态环境小样本诊断；没有训练新模型、没有修改旧科学源码、没有启动服务器作业。动态场景目前是明确的设计方案，尚未实现或验证。

## 原环境为何很容易收敛到静止

当前环境每UE每slot Poisson(.5)，20个UE期望产生10条任务；候选列表只暴露每个UE队首任务，最多部署K=6条，时隙末未取任务全部清空。UE初始位置是两簇热点加均匀背景，但一集内不移动。热点并非不存在，而是不随时间变化。

对应代码：core/uenode.py:43；core/sfc_env.py:982-1005、1086-1125、1287-1327。任务选择采用固定EDF顺序，学习动作目前只决定运动和VNF映射。

令A~Binomial(20,1-exp(-.5))为某slot至少有一条任务的UE数，则理想准入数为min(6,A)。长期总完成/总到达不超过E[min(6,A)]/(20*.5)=57.81088856%，前提为同样到达规则且全部准入任务都成功。它是比值的长期上界，不是每个有限测试批次必然满足的数值上界，也不是所有可能环境版本的上界。旧学习结果53.5275%已接近这一瓶颈；改变CPU或学习率不能消除它。

K=12时同一模型下长期理想准入比为78.44219410%；仍有每UE每slot仅一条队首的限制。没有把该准入值当作实测完成率。

## 近期论文依据

1. **Graph-Deep-Reinforcement-Learning-Based Joint Computation Offloading and SFC Deployment in UAV-Assisted Edge Computing**（2026）。Author accepted manuscript. Heterogeneous compute, task queues, graph representation, joint offloading/SFC deployment. Table II: UAV CPU4-6GHz,1000cycles/bit,input1000-5000Kb,SFC2-4VNFs.。链接：https://pure.manchester.ac.uk/ws/portalfiles/portal/1668271918/TCCN.pdf

2. **Cognitively-Inspired Two-Stage Diffusion Policy for Adaptive Resource Scheduling in Sustainable UAV-Assisted Mobile Edge Computing Systems**（2026）。Publisher full text. TS-Diff combines SAC pretraining and diffusion actor; single UAV, static UEs, task offloading and laser charging. Not an SFC reproduction.。链接：https://link.springer.com/article/10.1007/s12559-026-10653-z

3. **Joint optimization of multiple path planning, charging scheduling and VNF deployment in rechargeable UAVs-enabled edge networks**（2026）。Publisher indexed abstract and snippets. Limited VNF storage, charging stations, genetic deployment stage and improved MAPPO. Full parameter table unavailable.。链接：https://www.sciencedirect.com/science/article/abs/pii/S1389128626003890

4. **Multi-Agent Reinforcement Learning for SLA-Aware Network Slicing in UAV-Enabled MEC**（2026）。arXiv preprint. User mobility, stochastic arrivals, onboard computing/energy, predictive MAPPO. Network slicing rather than SFC; used only as scenario evidence.。链接：https://arxiv.org/html/2607.09295v1

5. **DRL-Based SFC Deployment in Time-Aware Aerial Computing Systems**（2025）。Publisher abstract/metadata; TCE71(4),November2025. Cost-aware time-expanded graph and long-term SFC routing/deployment in SAGIN, not exact low-altitude UAV reproduction.。链接：https://ieeexplore.ieee.org/document/11124575/

这些论文支持轨迹、异构计算、时变需求、VNF资源约束和充电之间的耦合；没有一篇论文证明复制其参数即可让扩散算法超过强基线。TS-Diff是单UAV普通任务卸载；SLA预印本研究网络切片；time-aware工作研究SAGIN，均不冒充本项目的多UAV-SFC复现。访问时间2026-12-11；选取2025–2026相关工作，不声称检索穷尽。

TCCN表II的4–6GHz需与1000cycles/bit、1000–5000Kb任务一起理解。只提高本环境CPU而不匹配计算需求、时隙和队列，可能消除算力竞争。下一阶段需记录到达计算量/可用CPU周期和传输时延/截止时间等压力指标。

## 本地5组小样本诊断

每组两种策略，各6集、40步，种子731000–731005。静态策略为现有observation-only候选0；另一种是8个静止运动部署候选中的单步模拟器择优，明确读取仿真反馈，不是学习策略，也不是全策略空间的理论上界。所有候选在每组内使用相同物理配置和相同种子。改变K时同步改变CandidateGeometry和动作维度，没有用K6旧模型推理K12。

|设置|静态候选0完成率|模拟器择优诊断|差值/百分点|同批实际任务准入上限|
|---|---:|---:|---:|---:|
|原 setting：λ=.5 / CPU500MHz / K6|51.8717%|53.5993%|+1.7277|56.9724%|
|仅降低负载：λ=.3 / CPU500MHz / K6|73.4666%|75.1895%|+1.7229|78.5665%|
|旧 balanced：λ=.3 / CPU300MHz / K6|62.9910%|65.1275%|+2.1365|78.5665%|
|候选：λ=.25 / CPU300MHz / K6|67.1756%|69.8049%|+2.6293|85.6658%|
|扩大准入：λ=.5 / CPU500MHz / K12|66.9683%|69.9712%|+3.0029|77.3756%|

五组均没有观测到坠毁。这里只能比较同一行内的策略差异。跨行的绝对完成率变化包含环境影响，不能称为算法提升；6集也不能支持正式安全或泛化结论。降低λ而不改CPU的候选选择空间只比原场景略有变化；扩大K和降低负载同时保留算力竞争这两种改法，候选选择空间更值得后续考察。

可复现脚本：experiments/research_20261211/diagnose_scenarios.py。原始每集结果、参数、源码版本、脚本/配置哈希和耗时：admission_and_static_screen.json。

## 优先新场景：移动热点下的异构空中边缘SFC服务

主版本建议heterogeneous_hotspot_k12_v1：4UAV、20UE、500m×500m、CPU500MHz、Poisson λ=.5、M12/K12、40步×8秒；保留原奖励、电池、通信、碰撞、异构VNF及数据模板。K改变使动作从104维变为200维，算法需按新空间训练，不能直接复用旧模型并声称公平泛化。

先建立同参数静态用户对照heterogeneous_admission12_static_v1，再加入动态：80%UE维持两个热点结构，热点中心以连续、有界路径移动；名义速度1m/s，筛查.5/1/1.5m/s。UE保持相对簇中心的位置，边界处理必须连续，不能每步重采样位置导致瞬移。移动发生在新任务生成之前，观测中的来源位置必须与通信使用的位置一致。不能向算法提供未来轨迹；任何当前趋势或历史观测特征都应同样提供给对应学习基线。

该设计的因果对照是K6/静态 → K12/静态 → K12/移动热点；先独立检验准入改动，再检验移动带来的影响。移动目标并不自动意味着学习算法有优势：必须加入安全的需求追踪移动启发式，而不仅是把它与固定不动对照比较。

备选场景为λ=.25、CPU300MHz、K6，保留104维动作，更适合先研究部署选择；本次诊断差距2.6293个百分点，但同样没有完成学习确认。

VNF缓存容量、迁移成本、跨时隙队列和长时充电留作独立后续版本。这些都需要新增状态、资源约束或事件逻辑，不能伪装成改几个YAML值就已实现。特别是现有时隙末清队列机制，不能直接声称已具备持续排队或在线VNF迁移能力。

## 进入训练前的证据门槛

用至少20集新种子732000–732019检查：固定/追踪移动的收益、完成与失败原因、候选选择空间、飞行能耗和坠毁；查明时间和数据单位、动作空间、观测及环境配置确实生效。若强移动启发式已基本消除可优化空间，继续更换机制而不是直接购买长训练。

正式比较需同时包含静态全状态零移动、普通全状态、仅观测、需求追踪移动启发式、同观测同预算SAC/PPO，以及按新维度重训的部署评分器。保持最多两组GPU训练并行。冻结环境后使用独立验证733000–733019、确认734000–734049、最终735000–735099，并做42/43/44从头训练复现。

原最低门槛仍是同批最强可行启发式完成率+0.5个百分点、坠毁率≤5%、平均回报不低于对照，另报能耗、存活、时延。小样本模拟器诊断不能替代这些学习结果。
