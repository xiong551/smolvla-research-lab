"""Build the concise structured handoff, preserving every historical outcome."""
from pathlib import Path
import hashlib,json,statistics,sys
ROOT=Path(__file__).resolve().parent.parent;HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json


def read(p):return json.loads(Path(p).read_text())


def main():
    batch=ROOT/'results/staged_control_20261207_frozen_validation_v2'
    final=read(batch/'summary.json')
    if not final['completed']:raise RuntimeError('Final fixed cases still running')
    final_cases=[r for r in final['runs'] if r['case']['method']=='lqr']
    assert [r['case']['seed'] for r in final_cases]==[2026120731,2026120732,2026120733]
    history=[]
    for p in sorted((ROOT/'results').glob('staged_control_20261207_development_v*')):
        episode=p/('episode_assessed.json' if (p/'episode_assessed.json').exists() else 'episode.json')
        if not episode.exists():continue
        r=read(episode)
        history.append({'directory':str(p.relative_to(ROOT)),'model_id':r['model_id'],'combination_key':r['combination_key'],
            'completed':r['completed'],'success':r['success'],'termination':r.get('termination'),
            'control_steps':r['control_steps'],'sim_seconds':r.get('simulated_episode_seconds'),
            'task_wall_seconds':r.get('episode_wall_seconds'),'completion_assessed':episode.name=='episode_assessed.json'})
    records=[]
    for row in final_cases:
        r=read(Path(row['source'])/'episode.json')
        records.append({'seed':r['seed'],'combination_key':r['combination_key'],'success':r['success'],
            'initial_cube_xyz':r.get('initial_observation',{}).get('block',{}).get('xyz'),
            'final_cube_xyz':r.get('final_observation',{}).get('block',{}).get('xyz'),
            'control_steps':r['control_steps'],'simulated_seconds':r.get('simulated_episode_seconds'),
            'task_wall_seconds':r.get('episode_wall_seconds'),'initial_planning_wall_seconds':r.get('planning_and_route_check_wall_seconds'),
            'pipeline_wall_seconds':row['pipeline_wall_seconds'],'phase_steps':r.get('phase_steps'),
            'LQR_active_fraction':r.get('identified_feedback_blocks',0)/max(1,r.get('feedback_blocks_total',0)),
            'infeasible_correction_blocks':r.get('constraint_infeasible_blocks'),
            'command_peaks':r.get('command_peaks'),'source':str(Path(row['source']).resolve().relative_to(ROOT))})
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))}
    sources.update({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'parameters.json',HERE/'usage.json']})
    version='viola-three-stage-'+hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()[:12]
    core=read(batch/'preregistered.json')['frozen_control_source_sha256']
    atomic_json(HERE/'source_version.json',{'version':version,'source_sha256':sources,'verified_core_source_sha256':core,
        'simulation_only':True,'code_origin':'project additions over existing MuJoCo-Warp and Ruckig; no dependency upgrades'})
    config={'status':'validated_simulation_prototype','source_version':version,'entry':'staged_control/rollout.py',
        'method':'three-phase preview LQR with bounded correction trajectory governor',
        'trajectory':'automatic Cartesian path and C2 joint spline/time scaling; Ruckig approach/return and correction',
        'simulation_only':True,'uses_VLA':False,'object_pose_source':'known simulator state',
        'parameters':'staged_control/parameters.json','verified_core_source_sha256':core,
        'equivalent_completed_model_ids_for_zero_jitter':['VIOLA-AUTO3-LQR-5887bbe7d0ad'],
        'equivalence_evidence':'results/staged_control_20261207_release_reordering_check.json',
        'validation_model_ids':sorted(set(r['combination_key'].rsplit('|',1)[0] for r in records)),
        'validation_seeds':[2026120731,2026120732,2026120733],
        'new_episode_rule':'lookup first; completed success/failure are reused. Only missing seed/configuration keys may run.',
        'VLA_entry_preserved':'control_integrated/rollout.py remains separate'}
    atomic_json(HERE/'current_controller.json',config)
    successes=sum(r['success'] for r in records)
    result={'status':'complete','user_date_timezone':'2026-12-07 America/Phoenix','source_version':version,
        'request':'完成软件自动轨迹规划的抓取、搬运/调姿、放下三阶段LQR控制与仿真测试',
        'implemented':{'automatic_grasp_and_target_search':True,'full_three_phase_control':True,
            'actual_feedback_transitions':True,'physical_proof_lift':True,'loaded_path_replanning':True,
            'continuous_intermediate_points':True,'full_opening_volume_check':True,'constraint_governor':True,
            'all_stage_feedback':True,'real_robot':False,'uses_VLA':False,'object_attachment':False},
        'final_fixed_validation':{'successes':successes,'cases':3,'jitter_xy_half_range_m':.003,'results':records,
            'mean_simulated_seconds':statistics.mean(r['simulated_seconds'] for r in records),
            'mean_task_wall_seconds':statistics.mean(r['task_wall_seconds'] for r in records),
            'interpretation':'three small unseen XY changes after freezing; not a general success-rate estimate or real-arm result'},
        'nominal_ablation':next(r for r in final['runs'] if r['case']['method']=='nominal'),
        'development_history':history,
        'previous_validation':'results/staged_control_20261207_frozen_validation_v1/summary.json',
        'previous_validation_interpretation':'three initial planning failures retained; used for staging repair, not pooled as final independent successes',
        'model_source':'local 1ms finite differences of current simulator posture/contact state; old fixed four-mode fitted model retained separately',
        'planning_order_optimization':'same saved-state release endpoint exactly reproduced after moving mandatory cheap checks before full trajectory generation',
        'evidence':{'parameters':'staged_control/parameters.json','usage':'staged_control/usage.json',
            'current_selection':'staged_control/current_controller.json','source_version':'staged_control/source_version.json',
            'final_validation':'results/staged_control_20261207_frozen_validation_v2/summary.json',
            'independent_LQR_math':'results/staged_control_20261207_governed_math_check.json',
            'correction_stress':'results/staged_control_20261207_governor_stress.json',
            'planning_reorder_equivalence':'results/staged_control_20261207_release_reordering_check.json',
            'development_trace_checks':'results/staged_control_20261207_development_delivery_checks.json'},
        'formats':['JSON','JSONL','NPZ','MP4'],'no_charts_generated':True,
        'scope_boundaries':['known-state classical controller; not a VLA improvement experiment',
            'local simulation models and original nominal calibration; no real-arm identification or motion',
            'sampled mesh collision validation, existing self-collision settings; no global or real-world safety guarantee',
            'bounded commands do not guarantee bounded actual contact acceleration',
            'LQR plus trajectory governor does not imply a globally optimal constrained full-task solution',
            'wall times include planning/model probes and shared-host variation; no speedup claim against old VLA episodes'],
        'local_root':'simulation/viola_gpu','remote_root':str(ROOT)}
    atomic_json(HERE/'structured_results.json',result)
    active=read(ROOT/'active_scene.json')
    active['classical_three_stage_controller']={'entry':'staged_control/rollout.py','result':'staged_control/structured_results.json',
        'known_state_simulation_only':True,'validation_successes':successes,'validation_cases':3,'old_VLA_entry_retained':True}
    atomic_json(ROOT/'active_scene.json',active)
    print(json.dumps({'source_version':version,'final_successes':successes,'final_cases':3,'mean_sim_seconds':result['final_fixed_validation']['mean_simulated_seconds'],
                      'mean_task_wall_seconds':result['final_fixed_validation']['mean_task_wall_seconds']}))


if __name__=='__main__':main()
