# 按近期论文重新设计 UAV-SFC 场景（2026-12-11）

## 本次问题与证据标准

用户已授权修改环境和算法。本次先核对论文原文的参数表和任务机制，再实现独立的小规模排队环境，做配对筛查。降低负载、提高算力或完成率跨场景上涨均不算算法提升。仿真枚举是训练前诊断，不是学习策略，也不是全局最优上界。

## 原文核对

以下参数来自原论文/作者稿；检索访问日期2026-12-11。论文之间系统不同，不能拼接参数后声称复现。

|论文|原文明确的设置|对本项目的启发与限制|
|---|---|---|
|Chai等，Graph-Deep-Reinforcement-Learning-Based Joint Computation Offloading and SFC Deployment in UAV-Assisted Edge Computing，IEEE TCCN，2026，作者接受稿Table II|带宽10 MHz；UAV算力4–6 GHz；输入1000–5000 Kb；1000 cycles/bit；每链2–4 VNFs；用户队列容量20、UAV队列30|任务确实有有限队列；算力必须与数据量/计算量一起看。不是只把CPU加到GHz即可成功。|
|Cognitively-Inspired Two-Stage Diffusion Policy for Adaptive Resource Scheduling in Sustainable UAV-Assisted Mobile Edge Computing Systems，2026，Table 2及System Model|单UAV；静止用户10–25；400×400 m；高度60 m；40步、每步8 s；0.5 MHz；Poisson任务；系统描述有限任务buffer|可从较小决策规模开始，静止用户也可研究UAV飞行。不是多UAV-SFC论文；其8秒slot不能直接配上我们缩短的1.5秒服务窗口而假定压力相同。|
|Hierarchical Task Offloading and Trajectory Optimization in Low-Altitude Intelligent Networks Via Auction and Diffusion-based MARL，arXiv:2512.11862v1，2025预印本，Table II及Simulation Setup|1000×1000 m、4个任务区域；10 MHz；任务0.5–1.0 Mbits、300 cycles/bit；UAV/TBS/ABS为2/3/4 GHz；任务队列；长期轨迹与逐slot卸载分开|支持减小每层动作和显式排队。该系统含地面/空中基站且非SFC，不能拿它的成绩或参数整体当作本项目复现。|

原始来源：

1. https://pure.manchester.ac.uk/ws/portalfiles/portal/1668271918/TCCN.pdf （Table II，正文页9）
2. https://link.springer.com/article/10.1007/s12559-026-10653-z （System Model）
3. https://link.springer.com/article/10.1007/s12559-026-10653-z/tables/2
4. https://arxiv.org/html/2512.11862v1 （Table II，III-B，V-A）

## 与旧环境的实质区别

旧热点短训每步最多部署12条SFC、4架UAV，动作200维；没有接到的任务会在当步结束全部删除。旧生成器还直接读取模块级任务参数，config里的DATA_SIZE_RANGES没有实际覆盖作用。

新环境 **small_queued_sfc_v1** 使用独立类 \core/queued_sfc_env.py\，不改旧环境。其任务生成器直接读取TASK_PROFILE，使用唯一的逐UE任务序号，保存每条新到达的内容指纹。每步候选依然采用固定EDF、每UE只暴露一条队首；没有声称学习接单顺序。

候选设计（本项目的设计，不是某篇论文的原数值复现）：

- 2 UAV（GPU/general）、8 UE、M8/K2、3–4 VNFs；动作20维。
- 地图500×500 m，高度60 m，40 slot，每slot2 s，飞行0.5 s、服务1.5 s。
- 每UE每slot Poisson λ=.25，即平均全体2条/slot，不是25%的Bernoulli到达概率。
- 输入0.5–1.0 Mbit；整条SFC总基础计算量=输入bits×1000 cycles/bit，均分至各VNF，再应用原硬件亲和减速。输出数据按原VNF缩放。
- 截止6 s；每UE最多4条，溢出丢尾，未接单任务可等下一slot，过期计timeout。
- **已接单的执行仍限于当步服务窗口**，不能跨slot接着执行；这是接单前队列，不能称为全执行队列复现。
- 奖励、电池、碰撞、传播模型和其他物理限制沿用参考配置。筛查CPU .5/1/2 GHz、带宽 .5/2/10 MHz，另测减速倍率2的敏感性。
- 原始场景最终保留种子735000–735099未用于筛查。

## 计量与检查

所有策略按同一seed的新到达事件逐条匹配；不再比较策略相关的整个待办队列。分母是完整40slot的全部到达，坠毁也不缩小分母；末步后不再生成不可服务的额外任务。末尾待办单列cutoff，同时计未完成/丢弃。完成+超时+丢弃+坠毁失败按实际生成任务守恒。

队列等待、到期、尾部保留、初始溢出、飞行坠毁、结算坠毁和完整时域均有检查。原热点环境回归检查保留。代码与配置在运行前提交推送，原模型/科学代码保持独立。

## 筛查进度

- 第一轮：4设置×2用户速度×7策略×6种子=336个策略回合。
- 第二轮：4设置×1速度×8策略×6种子=192个策略回合。
- 小规模部署枚举：3设置×3策略×3种子=27个策略回合。
- 以上共555个策略回合，复用筛查种子737000–737005，不能说555个独立种子。
- 另外在738000–738019做独立场景选择比较；其结果仍用于选择场景，不是学习算法的最终确认。

第一轮0.5 MHz下，1 GHz静止R0所选任务的“最优当前上传时延”均值约2.76 s，已经大于1.5 s服务窗口；整链最优单任务计算时间均值约0.75 s。说明该组合压力主要来自通信/时间窗口，不能靠加CPU解决。

第二轮将带宽与算力联合调整。初步选择1 GHz/2 MHz继续复核，而不是只追求最高绝对完成率。三种子静止用户筛查里，全状态规则52.8302%，固定相同飞行的完整部署枚举55.6604%，差2.8302个百分点；此时还没有纳入新种子上更强的规则，不能据此宣布场景合格。

后续结果和明确决策见本报告补充段与归档JSON。
