"""Verify and archive a completed, pre-registered local short training run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',required=True)
    args=parser.parse_args()
    directory=Path(args.directory).resolve()
    status=read(directory/'status.json')
    assert status['status']=='complete' and not status['smoke']
    tests=(ROOT/'experiments/research_20261211/short_training_tests.log').read_text(encoding='utf-8')
    regression=(ROOT/'experiments/research_20261211/short_training_original_regression.log').read_text(encoding='utf-8')
    assert 'Ran 7 tests' in tests and 'OK' in tests
    assert 'Ran 4 tests' in regression and 'OK' in regression
    protocol=read(directory/'protocol.json')
    selection=read(directory/'selection.json')
    confirmation=read(directory/'confirmation.json')
    validation=read(directory/'validation_comparison.json')
    fit=read(directory/'training_fit_audit.json')
    assert protocol==read(ROOT/'conf/scenarios/hotspot_short_training_v1.json')
    assert all(digest(ROOT/name)==value for name,value in status['source_sha256'].items())
    assert digest(directory/selection['checkpoint'])==selection['sha256']
    assert fit['checkpoint_sha256']==selection['sha256']
    for record in status['checkpoints']:
        assert digest(directory/record['path'])==record['sha256']
        assert record['actual_num_timesteps']==record['step']
    assert status['checkpoints'][-1]['actual_num_timesteps']==protocol['total_timesteps']
    assert selection['before_confirmation']
    assert validation['scenarios'][0]['policies']['learned']['episodes']==selection['validation_metrics']['episodes']
    for cohort in [validation,confirmation]:
        for scenario in cohort['scenarios']:
            policies=scenario['policies']
            learned=policies['learned']
            expected=[(r['seed'],r['full_horizon_available']) for r in learned['episodes']]
            for policy in policies.values():
                assert expected==[(r['seed'],r['full_horizon_available']) for r in policy['episodes']]
                assert abs(policy['success_rate_pct']-100*policy['totals']['completed']/policy['totals']['full_horizon_available'])<1e-10
            best=max(protocol['baselines'],key=lambda n:policies[n]['success_rate_pct'])
            assert best==scenario['comparison']['baseline']
            assert abs(scenario['comparison']['completion_gain_pp']-(learned['success_rate_pct']-policies[best]['success_rate_pct']))<1e-10
    mobile,static=confirmation['scenarios']
    summary=dict(run_id=status['run_id'],source_commit=status['source_commit'],
        experiment_type=protocol['scope'],environment=read(directory/'environment.json'),
        selected_checkpoint=selection['checkpoint'],model_sha256=selection['sha256'],
        checkpoint_validation=[dict(step=r['step'],actual_num_timesteps=r['actual_num_timesteps'],
            updates=r['updates'],completion_pct=r['metrics']['success_rate_pct'],
            reward=r['metrics']['mean_episode_reward']) for r in status['checkpoints']],
        confirmation=[dict(speed_m_s=s['speed_m_s'],comparison=s['comparison'],
            checks=s['checks'],passes_this_cohort=s['passes_this_cohort'],
            policies={name:{k:value for k,value in p.items() if k not in ['episodes','example_trajectory']}
                for name,p in s['policies'].items()}) for s in confirmation['scenarios']],
        teacher=status['teacher_cost'],behavior_cloning=status['bc'],online_segments=status['online_segments'],
        elapsed_seconds=status['elapsed_seconds'],training_fit_audit=fit,
        independent_evaluation_seed_count=70,learned_mobility=False,server_or_gpu_used=False,
        final_reserved_seed_range=protocol['final_reserved_seeds'],algorithm_success_claimed=False)
    save(directory/'summary.json',summary)
    lines=['# 移动热点场景：原模型任务分配模块的本地短训练（2026-12-11）','',
        '本轮按预先固定的预算完成测试。是否通过只看同环境的新种子比较；这不是联合移动算法训练，也不是此前的整套候选打分器。','',
        '## 环境与比较范围','',
        '- 场景 heterogeneous_hotspot_v1：500m方形区域，4架异构无人机、20用户、M=12、K=12、每集40步，每步8秒、实际飞行1秒。',
        '- 80%用户分属两个热点，热点中心速度1m/s；另保留相同初始分布、任务到达及负载的0m/s对照。',
        '- 每UE每slot泊松到达均值λ=0.5；每机CPU500MHz，GPU/general异构与4倍减速、电池、碰撞、带宽、时限和原奖励保持参考配置。',
        '- 学习模型统一用6m/s限速的观测驱动慢追踪规则飞行；只学习VNF部署。这项控制用于先排查任务分配，不代表学会飞行。',
        '- 同批重测六项已登记实用对照：静止R0/R4、慢追踪R0/R4、快追踪R0/R4；慢/快限速分别6/12m/s，仅在1秒飞行阶段生效。“最强”仅指本批六项中完成率最高者。',
        '- K6→K12本身提高准入上限，不能作为算法提升；旧的72.31%模拟器诊断也不是模型成绩。','',
        '## 训练和数据隔离','',
        '新建K12网络，不读取旧K6权重。使用DiffusionSACAgent原有离散部署头、示范正则与Q更新；新增隔离子类固定飞行，并让部署几何与critic均按实际飞行动作计算。扩散移动分支在推理时被绕过，因此本轮只能解释为部署模块消融；训练器仍保留原QNE辅助更新，不能将结果推广为完整联合算法的结论。','',
        '训练种子42；示范环境种子736000–736015，640个状态、每状态8种整套部署模拟比较，共5120次额外环境步。在线环境初始种子736100，后续reset延续其私有随机流。示范仅在训练中使用；推理只看当前观测及慢追踪器的观测历史。','',
        '示范学习600次，在线2400个真实交互步，batch32、每4步更新1次、warmup160、Q系数0.01、示范系数1。验证733000–733019共20集，在示范后/1200/2400步选模型；先写selection.json，再解封734000–734049共50集确认。0m/s对照复用同批种子。735000–735099继续保留。','',
        '|检查点|验证完成率|验证平均回报|累计在线更新次数|','|---|---:|---:|---:|']
    for record in status['checkpoints']:
        lines.append('|'+str(record['step'])+'|'+format(record['metrics']['success_rate_pct'],'.4f')+'%|'+format(record['metrics']['mean_episode_reward'],'.4f')+'|'+str(record['updates'])+'|')
    lines+=['','选定模型：'+selection['checkpoint']+'；SHA256：'+selection['sha256']+'。','',
        '## 新种子50集确认','']
    labels={'learned':'学习部署＋慢追踪','stationary_r0':'静止R0','stationary_r4':'静止R4',
        'track6_r0':'慢追踪R0','track6_r4':'慢追踪R4','track12_r0':'快追踪R0','track12_r4':'快追踪R4'}
    for scenario in confirmation['scenarios']:
        lines+=['### 热点中心速度 '+str(scenario['speed_m_s'])+'m/s','',
            '|策略|完成率%|观测坠毁率%|平均回报|机群J/执行步|完成时延s|平均存活步|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for name,policy in scenario['policies'].items():
            values=[policy[k] for k in ['success_rate_pct','crash_episode_rate_pct','mean_episode_reward','energy_j_per_executed_step','mean_completed_latency_s','mean_episode_steps']]
            lines.append('|'+labels[name]+'|'+'|'.join(format(v,'.4f') for v in values)+'|')
        c=scenario['comparison']
        lines+=['','相对本批最强实用对照 '+labels[c['baseline']]+'，完成率差 '+format(c['completion_gain_pp'],'.4f')+
            '个百分点，配对episode bootstrap95%区间 '+str(c['paired_episode_bootstrap95_pp'])+
            '；平均回报差 '+format(c['mean_episode_reward_gain'],'.4f')+'。',
            '预登记三个条件（完成率至少高0.5个百分点、观测坠毁率≤5%、回报不低于对照）：'+str(scenario['checks'])+'；本批是否通过：'+str(scenario['passes_this_cohort'])+'。','']
    lines+=['## 解释与下一步','',
        '本轮没有证据宣布原算法在该场景达标。'+('移动确认集满足本轮门槛，但仍需独立从头训练43/44和全新最终测试。' if mobile['passes_this_cohort'] else '移动确认集未通过门槛；当前预算下不建议直接投入服务器长训。'),
        '',
        '训练集诊断：自由解码的有效VNF选择与示范一致率 '+format(fit['active_vnf_top1_accuracy_pct'],'.4f')+
        '%，整套部署完全一致率 '+format(fit['exact_whole_deployment_match_pct'],'.4f')+
        '%，teacher-forced交叉熵 '+format(fit['teacher_forced_cross_entropy'],'.6f')+
        '。这是训练集拟合检查，不是泛化成绩；不同部署也可能有效，不能仅凭一致率判断回报。结合确认集表现，应优先排查部署头、整套动作一致性和训练方式，而不是把更容易的环境或模拟器答案当成学习成功。',
        '',
        '学习模型每步能耗较低，但成功完成的任务也更少；这不能作为相同产出下更节能的证据。', '',
        '本轮仅一个训练种子和小预算，不能断言更充分训练必定无效。零观测坠毁也不等于未来风险得到证明。50个种子在策略与静止/移动场景间配对复用，不能按所有策略episode相加后声称有更多独立种子。','',
        '## 计算、核验和归档','',
        '科学源提交 '+status['source_commit']+'；run id '+status['run_id']+'。全程本地CPU；示范生成 '+format(status['teacher_cost']['elapsed_seconds'],'.2f')+
        's，示范学习 '+format(status['bc']['elapsed_seconds'],'.2f')+'s，训练及评估完整流水线 '+format(status['elapsed_seconds'],'.2f')+'s。每个在线训练段、每项评估和反事实成本均保存在JSON。',
        '',
        '7项场景/部署/新集成检查及4项原移动学习回归检查通过；正式运行前另做8步试跑。归档核验源码哈希、三个checkpoint哈希/实际步数、选中模型加载后逐集验证复现、所有策略完整时域到达分母和配对种子一致性。',
        '',
        '原始结果目录：experiments/research_20261211/hotspot_short_train_v1_seed42。selected checkpoint、训练数据、全部逐集JSON、训练日志、必要源码与报告随证据zip归档；另两个检查点仍保留本地，归档记录其哈希。未使用服务器/GPU，未恢复旧自动化。','']
    report=ROOT/'docs/hotspot_short_training_2026-12-11.md'
    report.write_text('\n'.join(lines),encoding='utf-8')
    save(directory/'verification.json',dict(status='passed',source_hashes_unchanged=True,
        checkpoint_hashes_and_actual_steps_verified=True,reloaded_selected_validation_reproduced_exactly=True,
        paired_seed_and_denominator_verified=True,protocol_matches_committed_file=True,
        integration_and_scene_tests=7,original_regression_tests=4,selected_checkpoint_sha256=selection['sha256']))
    files=[p for p in directory.glob('*.json') if p.name!='archive_manifest.json']+[directory/'teacher_dataset.npz',directory/selection['checkpoint']]
    files+=list((directory/'training_log').glob('*.csv'))+list(directory.glob('*.log'))
    files += [ROOT/'experiments/research_20261211/hotspot_short_train_v1_seed42.log',
        ROOT/'experiments/research_20261211/short_training_tests.log',
        ROOT/'experiments/research_20261211/short_training_original_regression.log',
        ROOT/'experiments/research_20261211/short_training_smoke_v2.log',report,
        ROOT/'conf/scenarios/hotspot_short_training_v1.json',ROOT/protocol['reference_config'],
        ROOT/'scripts/audit_hotspot_training_fit.py',ROOT/'scripts/report_hotspot_training.py',
        ROOT/'scripts/screen_hotspot_scenario.py',ROOT/'scripts/training_validation.py',
        ROOT/'test/cpu_model_eval.py',ROOT/'test/test_hotspot_shared_motion.py']
    files += [ROOT/name for name in status['source_sha256']]
    files=sorted(set(files))
    archive=directory.parent/'hotspot_short_training_evidence.zip'
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):dict(sha256=digest(p),bytes=p.stat().st_size) for p in files}
    save(directory/'archive_manifest.json',manifest)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for path in files:
            bundle.write(path,str(path.relative_to(ROOT)).replace('\\','/'))
        bundle.write(directory/'archive_manifest.json','archive_manifest.json')
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        for name,item in manifest.items():
            assert hashlib.sha256(bundle.read(name)).hexdigest()==item['sha256']
    save(directory.parent/'hotspot_short_training_archive.json',dict(archive=archive.name,sha256=digest(archive),
        bytes=archive.stat().st_size,entries=len(manifest)+1,crc_and_per_entry_hash_verified=True))
    print(json.dumps(dict(report=str(report),archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size,
        mobile=mobile['comparison'],passes_mobile=mobile['passes_this_cohort']),indent=2))

if __name__=='__main__':
    main()
