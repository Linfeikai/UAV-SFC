# Deployment diffusion local pilot, 2026-12-12

## Question and frozen setting

Can a conditional diffusion actor learn whole task placement from the successful tree teacher, while keeping the exact `small_queued_sfc_v1` / `queue_cpu1_bw2` scene and track6 flight fixed? This is an offline deployment actor experiment, not joint DiffusionSAC or learned flight. Prior successful tree evidence and failed joint runs remain closed.

Scene: two UAVs, eight stationary hotspot UEs, CPU1GHz per UAV, bandwidth parameter2MHz, M8/K2, max four VNFs/chain, 40 slots, Poisson arrival mean0.25 per UE/slot, existing queue/deadline/reward/physics. Use `load_protocol()` plus explicit overrides; no generic defaults.

## Mechanism and boundaries

- Reuse the existing `_EpsilonNet` and cosine schedule for eight-dimensional whole-plan DDIM (8 reverse steps, x0 prediction). Decode an entire placement jointly; keep track6 flight fixed.
- The 264-dimensional observed context includes raw scene/context plus public R0 action load/geometry descriptors. Training-only normalization is saved in the checkpoint.
- At inference there is no teacher/reward scoring or simulator call. Generate a joint eight-VNF mapping and project by Euclidean distance onto capacity-decoded legal actions. Enumeration is action decoding, not candidate-outcome execution.
- This bounded prototype supports the frozen two-UAV/eight-VNF scene. No scalability or SAC claim.

## Data and predeclared decision

Reuse only original training labels from tree training groups42/43/44, not their weights as student weights. Tree42 checkpoint SHA256 is pinned. New64 teacher rollouts use seeds780000-780063. These generate demonstrations with zero new counterfactual branches. Existing original-reward training labels replace a teacher action only when it loses more than0.2 immediate reward to the labeled best action.

Holdout: previous three training-only episode holdouts. Select among500/1500/3000/6000 updates by lowest original-reward regret. These holdouts never train student parameters or normalization.

Fresh validation781000-781019: frozen selected student, separately named teacher diagnostic, and all18 registered rules on identical arrivals. Teacher never runs inside student inference. Only if completion >= strongest rule+0.5pp, observed crash<=5%, and reward>=that rule, proceed to50 fresh confirmation episodes782000-782049. Otherwise stop this pilot and preserve failure; no extra training based on validation results. Confirmation seeds remain unused if validation fails. No final-test or independent-replica success claim from this pilot.

Smoke uses separate seeds779700 and779800-779801, two updates; smoke is solely a pipeline check. Sixteen deployment/model/environment tests passed before the official run. Runtime source snapshots and hashes preserve the actual scientific code. Local CPU only, no server or automation activity.

## 实测结果：本地第一轮未达标

科学代码提交13067e6，独立运行`deployment_diffusion_v1_seed42`。新64局老师轨迹收集2560条示范，加上三组历史训练数据1920个状态，共4480个训练状态。只复用训练标签，学生网络从头拟合；三个历史训练留出集共480个状态。新增反事实试算步0，新增实际老师轨迹环境步2560。

留出数据选择3000次更新的模型：原奖励损失0.21614，R0为0.22008，老师为0.14119。继续到6000次更新后训练损失下降，但留出损失反而增至0.26245，因此没有使用6000次模型。选择在新验证前冻结。

新验证781000–781019，每策略20局，学生、单独老师诊断和18条规则共400局，同批到达哈希和逐集任务守恒全部一致。配置逐字段核对，与已成功的树模型场景完全相同。

|策略|完成率%|平均回报|坠毁%|存活步|机群J/步|已完成任务平均时延s|
|---|---:|---:|---:|---:|---:|---:|
|部署扩散学生|47.36842|113.15536|0|40|189.09293|3.43982|
|同批最强规则track6_r0|47.79682|113.65387|0|40|189.51275|3.43902|
|冻结树老师（独立诊断）|50.12240|120.87596|0|40|189.47665|3.43355|

学生相对最强规则完成率低0.42840个百分点，回报低0.49851；完成率差的配对episode bootstrap95%区间[-1.45197,0.81201]。没有达到预设+0.5个百分点和回报门槛，不能报告成功。学生推理均值6.732ms/决策，正式流程128.23秒，stderr为空。时延是各自完成任务集合的均值，不能作为同任务因果改善。

由于验证门槛未过，按预先协议没有启动50局确认。782000–782049仍未生成；781000–781019已使用，不能作为调参后的新测试集。没有运行最终测试或独立训练复现，没有连接服务器、租GPU或恢复自动化。

## 失败定位和结论边界

在训练留出数据上按实际待部署VNF数分组：7个VNF的166个状态中，学生奖励损失0.17325，R0为0.22558；但最拥挤的8个VNF/两条长链的207个状态中，学生损失0.36221，R0为0.32940、老师为0.20820。主要缺口出现在两条长链竞争资源时，直接模仿老师的整套动作尚不足以保留其决策质量。该诊断使用训练留出数据，没有用新验证结果选择另一个模型。

这次结果支持继续研究链间竞争的表示和基于实际奖励的整套动作选择；不支持继续无条件加长当前模仿训练，也不支持现在就租4090。尚未实施后续新机制；当前无活动实验。之前树方法的成功证据保持原样，不能用老师的50.12%代替学生成绩。

学生选中模型SHA256：`9653c46e90333eac893097e22edde27da1ef9488f472569c8a68255d79d850c7`。

机器结论：`experiments/research_20261212/deployment_diffusion_v1_outcome.json`。完整训练集、示范、选中模型与各检查点、20局逐策略验证、诊断、配置、源码快照和日志保存于独立运行目录；发布包和逐文件SHA256另存。实时协议已关闭，禁止盲目重复启动。
