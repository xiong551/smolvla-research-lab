"""Structured selection and paired comparison; never draw figures."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def select(development,output):
    summary=read(development/'summary.json')
    if not summary['completed']:
        raise RuntimeError('Development incomplete')
    runs=summary['runs']
    if len(runs)!=5 or any(r.get('reused') for r in runs):
        raise RuntimeError('Inspect reused records before selection')
    old=read(ROOT/'results/measured_scene_20261207_v1/model_trial_gpu1/episode.json')
    nominal=next(r for r in runs if r['label']=='nominal')
    candidates=[r for r in runs if r['label']!='nominal' and r['success'] and r['command_limits_passed']
                and r['constraint_infeasible_blocks']==0]
    # A development choice, not a user-specified acceptance threshold. Favor
    # speed among candidates that also improve the historical jerk measure.
    balanced=[r for r in candidates if r['simulated_episode_seconds']<=nominal['simulated_episode_seconds']
              and r['actual_15hz_motion']['joint_jerk_rms_rad_s3']<=old['actual_15hz_motion']['joint_jerk_rms_rad_s3']]
    pool=balanced or candidates
    if not pool:
        raise RuntimeError('No successful constrained model-based candidate; preserve baseline')
    chosen=min(pool,key=lambda r:(r['simulated_episode_seconds'],0 if r['label'].startswith('lqr') else 1,
                                 r['actual_15hz_motion']['joint_jerk_rms_rad_s3']))
    config=chosen['specification']['outer_controller']
    result={'selected_label':chosen['label'],'method':config['method'],'input_weight':config['R_normalized'],
            'model_id':chosen['model_id'],'combination_key_development':chosen['combination_key'],
            'development_seed':chosen['seed'],'validation_seeds':[2026120711,2026120712,2026120713],
            'decision_scope':'development choice only; no independent validation consulted',
            'selection_rule':'among successful, limit-compliant, feasible new controls, prioritize non-slower-than-ablation and non-rougher-than-historical-legacy; then lowest sim time; prefer LQR on time ties',
            'candidate_labels_considered':[r['label'] for r in pool],
            'all_results':[{k:r.get(k) for k in ['label','model_id','success','control_steps','simulated_episode_seconds',
                          'episode_wall_seconds','actual_15hz_motion','identified_feedback_blocks','feedback_blocks_total',
                          'mode_blocks','constraint_infeasible_blocks','command_limits_passed']} for r in runs],
            'source_development':str(development),'source_baseline':str(ROOT/'results/measured_scene_20261207_v1/model_trial_gpu1/episode.json'),
            'weights_modified':False,'real_robot_connected':False}
    atomic_json(output,result)
    print(json.dumps(result),flush=True)


def compare(selection,validation,output):
    choice=read(selection)
    summary=read(validation/'summary.json')
    if not summary['completed']:
        raise RuntimeError('Validation incomplete')
    runs=summary['runs']
    if len(runs)!=6 or any(r.get('reused') for r in runs):
        raise RuntimeError('Inspect reused results before comparison')
    pairs=[]
    for seed in choice['validation_seeds']:
        old=next(r for r in runs if r['seed']==seed and r['label']=='legacy')
        new=next(r for r in runs if r['seed']==seed and r['label']==choice['selected_label'])
        pairs.append({'seed':seed,'legacy_key':old['combination_key'],'candidate_key':new['combination_key'],
            'legacy_success':old['success'],'candidate_success':new['success'],
            'legacy_sim_seconds':old['simulated_episode_seconds'],'candidate_sim_seconds':new['simulated_episode_seconds'],
            'legacy_wall_seconds':old['episode_wall_seconds'],'candidate_wall_seconds':new['episode_wall_seconds'],
            'legacy_jerk_rms':old['actual_15hz_motion']['joint_jerk_rms_rad_s3'],
            'candidate_jerk_rms':new['actual_15hz_motion']['joint_jerk_rms_rad_s3'],
            'candidate_model_active_fraction':new['identified_feedback_blocks']/new['feedback_blocks_total'],
            'candidate_mode_blocks':new['mode_blocks'],'candidate_limits_passed':new['command_limits_passed'],
            'candidate_infeasible_blocks':new['constraint_infeasible_blocks']})
    aggregate={}
    for name in ('success','sim_seconds','wall_seconds','jerk_rms'):
        aggregate['legacy_mean_'+name]=statistics.mean([p['legacy_'+name] for p in pairs])
        aggregate['candidate_mean_'+name]=statistics.mean([p['candidate_'+name] for p in pairs])
        if name!='success':
            aggregate[name+'_reduction_percent']=100*(1-aggregate['candidate_mean_'+name]/aggregate['legacy_mean_'+name])
    aggregate.update(legacy_success_count=sum(p['legacy_success'] for p in pairs),
                     candidate_success_count=sum(p['candidate_success'] for p in pairs),episodes_per_controller=3,
                     candidate_mean_model_active_fraction=statistics.mean([p['candidate_model_active_fraction'] for p in pairs]))
    adequate=all(p['candidate_limits_passed'] and not p['candidate_infeasible_blocks'] for p in pairs)
    keep_new=adequate and aggregate['candidate_success_count']>=aggregate['legacy_success_count'] and aggregate['candidate_success_count']==3 and aggregate['sim_seconds_reduction_percent']>=0 and aggregate['wall_seconds_reduction_percent']>=0 and aggregate['jerk_rms_reduction_percent']>=0
    report={'completed':True,'selection':choice,'pairs':pairs,'aggregate':aggregate,
            'new_controller_selected_as_default':keep_new,
            'decision':'retain new simulation controller' if keep_new else 'retain legacy simulation default; new controller remains available as tested alternative',
            'default_choice_policy':'conservative engineering choice: preserve default unless success, simulation time, computer wall time and roughness all avoid regression; not a statistical significance test or user-specified numerical threshold',
            'interpretation':'fixed three-seed paired simulation development check; too few cases for a general success-rate claim',
            'attribution':'new reference allocation and removal of legacy pre-smoother feedback also change; development nominal ablation separates new-model contribution at one seed only',
            'boundaries':['official nominal joint mapping; no real-arm identification or motion',
                          'model used only inside training posture/load gate; other movement uses continuous bounded nominal reference',
                          'held model posture differs from current VLA grasp; zero held usage must not be called loaded feedback coverage',
                          '15Hz finite-difference jerk is a motion roughness measure, not a vibration spectrum',
                          'MPC may equal LQR when constraints are inactive; no superiority from servo hardware alone'],
            'source_validation':str(validation)}
    atomic_json(output,report)
    if keep_new:
        config={'label':choice['selected_label'],'method':choice['method'],'input_weight':choice['input_weight'],
                'model_id':choice['model_id'],'validation_result':str(output),'simulation_only':True}
    else:
        old=read(ROOT/'results/measured_scene_20261207_v1/model_trial_gpu1/episode.json')
        config={'label':'legacy','method':'lqr','input_weight':.04,'model_id':old['model_id'],
                'validation_result':str(output),'simulation_only':True}
    config.update(entry_point='control_integrated/rollout.py',seed_registry='control_integrated/seed-model-registry.snapshot.json',
                  note='Reuses completed seed/configuration records. Does not connect a physical robot.')
    atomic_json(HERE/'current_controller.json',config)
    print(json.dumps({'aggregate':aggregate,'new_controller_selected_as_default':keep_new,'pairs':pairs}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['select','compare'],required=True)
    p.add_argument('--development',type=Path);p.add_argument('--selection',type=Path)
    p.add_argument('--validation',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.mode=='select':select(args.development,args.output)
    else:compare(args.selection,args.validation,args.output)
