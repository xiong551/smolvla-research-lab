"""Append every completed classical pipeline attempt; preserve canonical trials."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json


def main(args):
    original=args.registry.read_bytes();registry=json.loads(original.decode('utf-8-sig'))
    pid_by_run={'staged_control_20261207_development_v1':3875581,'staged_control_20261207_development_v2':3877697,
        'staged_control_20261207_development_v3':3878511,'staged_control_20261207_development_v4':3879648,
        'staged_control_20261207_development_v5':3881232,'staged_control_20261207_development_v6':3884741,
        'staged_control_20261207_development_v7':3885806,'staged_control_20261207_development_v8':3889038,
        'staged_control_20261207_development_v9':3890176}
    folders=[p for p in (args.gpu_root/'results').glob('staged_control_20261207_development_v*') if p.is_dir()]
    for batch in (args.gpu_root/'results').glob('staged_control_20261207_frozen_validation_v*'):
        if not batch.is_dir():continue
        for p in batch.glob('*/episode.json'):
            folders.append(p.parent)
            launch=batch/(p.parent.name+'_launch.json')
            if launch.exists():pid_by_run[p.parent.name]=json.loads(launch.read_text(encoding='utf-8'))['pid']
    additions=[]
    for folder in sorted(set(folders)):
        assessed=folder/'episode_assessed.json'
        file=assessed if assessed.exists() else folder/'episode.json'
        if not file.exists():continue
        row=json.loads(file.read_text(encoding='utf-8'))
        if not row.get('completed'):continue
        stream=folder/('assessed_episodes.jsonl' if assessed.exists() else 'episodes.jsonl')
        line=stream.read_text(encoding='utf-8').splitlines()[0]
        if json.loads(line)!=row:raise RuntimeError('Saved episode/JSONL disagreement: '+str(folder))
        digest=hashlib.sha256(line.encode()).hexdigest();key=row['combination_key']
        if key in registry['combinations']:
            previous=registry['combinations'][key]
            if any(o.get('source_row_sha256')==digest for o in previous['observations']):continue
            raise RuntimeError('Unexpected duplicate complete seed/configuration: '+key)
        source='simulation/viola_gpu/'+stream.relative_to(args.gpu_root).as_posix()
        reference={'model_id':row['model_id'],'seed':row['seed'],'success':row['success'],
            'task_id':0,'initial_state_id':0,'episode_seconds':row.get('episode_wall_seconds'),
            'source_run':folder.name,'source_launch_pid':pid_by_run.get(folder.name),
            'source_line':0,'source_file':source,'local_file':stream.resolve().relative_to(args.project.resolve()).as_posix(),
            'source_row_sha256':digest,'source_row_encoding':'UTF-8 JSONL line without line ending',
            'environment_id':row['specification']['environment_id'],'evaluation_scope':row['scope'],
            'uses_VLA':False,'ground_truth_task_state':True,'control_execution_started':row.get('control_steps',0)>0,
            'completion_assessed_after_numerical_failure':assessed.exists()}
        registry['combinations'][key]={'model_id':row['model_id'],'seed':row['seed'],'configuration':row['specification'],
            'observations':[reference],'canonical_reference':reference,'observations_recorded':1,'condition_conflict':False}
        additions.append(key)
    registry['unique_completed_combinations']=len(registry['combinations'])
    registry['physical_trials_recorded']=sum(len(r['observations']) for r in registry['combinations'].values())
    registry['updated_utc']=datetime.now(timezone.utc).isoformat()
    if args.registry.read_bytes()!=original:raise RuntimeError('Registry changed concurrently; reload before writing')
    temporary=args.registry.with_suffix('.json.tmp');temporary.write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(args.registry)
    print(json.dumps({'added':additions,'unique_keys':registry['unique_completed_combinations'],
                      'historical_observations':registry['physical_trials_recorded']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--gpu-root',type=Path,required=True)
    p.add_argument('--project',type=Path,required=True);main(p.parse_args())
