"""Frozen small validation: one no-LQR ablation, three unseen initial positions."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent.parent;HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json,progress


def main(args):
    output=args.output
    if output.exists():raise FileExistsError(output)
    output.mkdir()
    development=json.loads((args.development/'episode.json').read_text())
    if not development['success']:raise RuntimeError('Freeze only a successful development configuration')
    frozen=development['specification']['source_sha256']
    frozen=dict(frozen)
    equivalence=None
    for relative,digest in list(frozen.items()):
        current=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        if current!=digest:
            checkfile=ROOT/'results/staged_control_20261207_release_reordering_check.json'
            check=json.loads(checkfile.read_text())
            if relative!='staged_control/online_plan.py' or not check['passed'] or check.get('optimized_source_sha256')!=current or check.get('original_source_sha256')!=digest:
                raise RuntimeError('Unverified change after development: '+relative)
            frozen[relative]=current;equivalence=str(checkfile)
    cases=[{'label':'nominal_ablation','method':'nominal','seed':2026120718,'jitter':0.}]
    cases.extend({'label':'lqr_position_'+str(seed),'method':'lqr','seed':seed,'jitter':.003} for seed in args.seeds)
    atomic_json(output/'preregistered.json',{'cases':cases,'frozen_control_source_sha256':frozen,
        'development_source':str(args.development),
        'planning_check_order_equivalence':equivalence,
        'rule':'All three validation positions fixed before running; do not tune from outcomes, keep failures; no charts',
        'scope':'known-state classical control, not VLA success rate; one nominal development ablation is not a complete paired benchmark'})
    results=[]
    for case in cases:
        for relative,digest in frozen.items():
            if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen implementation changed: '+relative)
        out=output/case['label']
        cmd=[sys.executable,'-u',str(HERE/'run.py'),'--method',case['method'],'--seed',str(case['seed']),
             '--jitter',str(case['jitter']),'--output',str(out)]
        started=time.perf_counter()
        with (output/(case['label']+'.log')).open('w') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            launch={'label':case['label'],'pid':child.pid,'command':cmd,'started_wall_clock':time.time()}
            atomic_json(output/(case['label']+'_launch.json'),launch)
            progress('start frozen validation '+case['label'])
            code=child.wait()
        row={'case':case,'returncode':code,'pipeline_wall_seconds':time.perf_counter()-started,'source':str(out),'pid':child.pid}
        p=out/'episode.json'
        if p.exists():
            episode=json.loads(p.read_text())
            row.update({k:episode.get(k) for k in ['model_id','combination_key','completed','success','termination',
                'control_steps','episode_wall_seconds','simulated_episode_seconds','phase_steps','actual_15hz_motion',
                'constraint_infeasible_blocks','identified_feedback_blocks','feedback_blocks_total','planning_and_route_check_wall_seconds']})
        elif code:
            text=(output/(case['label']+'.log')).read_text()
            if any(s in text for s in ['No reachable grasp','No continuous orientation candidate','No collision-free automatic route']):
                pre=json.loads((out/'preregistered.json').read_text())
                fail={**pre,'completed':True,'success':False,'control_steps':0,'termination':'automatic planning did not find a feasible route',
                      'episode_wall_seconds':row['pipeline_wall_seconds'],'simulated_episode_seconds':0.,
                      'scope':'known-state classical pipeline planning failure','phase_steps':{},'uses_VLA':False,
                      'object_ground_truth_used_for_control':True,'real_robot_connected':False,'failed_before_control_started':True}
                atomic_json(p,fail);(out/'episodes.jsonl').write_text(json.dumps(fail,sort_keys=True)+'\n')
                row.update({k:fail[k] for k in ['model_id','combination_key','completed','success','termination','control_steps']})
            else:
                row['infrastructure_or_unclassified_error']=text[-3000:]
        results.append(row);atomic_json(output/'summary.json',{'completed':False,'runs':results,'frozen':True})
        print(json.dumps(row),flush=True)
        if row.get('infrastructure_or_unclassified_error'):raise RuntimeError('Unexpected validation launch failure')
        progress('completed frozen validation '+case['label'])
    atomic_json(output/'summary.json',{'completed':True,'runs':results,'frozen':True,
        'validation_successes':sum(bool(r.get('success')) for r in results if r['case']['method']=='lqr'),
        'validation_cases':3,'independent_of_development':True,
        'scope':'three small initial XY changes, known scene geometry, prototype simulation only'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--development',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs=3,default=[2026120731,2026120732,2026120733])
    main(p.parse_args())
