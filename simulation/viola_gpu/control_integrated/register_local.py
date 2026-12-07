"""Append completed local deliveries to the project registry, preserving history."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path


def main(args):
    registry=json.loads(args.registry.read_text(encoding='utf-8-sig'))
    additions=[]
    for directory in args.results:
        for path in sorted(directory.glob('*/episode.json')):
            row=json.loads(path.read_text())
            if not row.get('completed'):
                continue
            key=row['combination_key']
            jsonl=path.with_name('episodes.jsonl')
            line=jsonl.read_text().splitlines()[0]
            stored=json.loads(line)
            if stored!=row:
                raise RuntimeError('Episode JSON and JSONL disagree: '+str(path))
            digest=hashlib.sha256(line.encode()).hexdigest()
            relative=jsonl.resolve().relative_to(args.project.resolve()).as_posix()
            remote='simulation/viola_gpu/'+jsonl.relative_to(args.gpu_root).as_posix()
            if key in registry['combinations']:
                existing=registry['combinations'][key]
                if any(o.get('source_row_sha256')==digest or o.get('source_file')==remote for o in existing['observations']):
                    continue
                raise RuntimeError('Unexpected duplicate complete key; preserve and inspect: '+key)
            reference={'model_id':row['model_id'],'seed':row['seed'],'success':row['success'],
                'task_id':0,'initial_state_id':0,'episode_seconds':row['episode_wall_seconds'],
                'source_run':directory.name,'source_launch_pid':3856852 if 'development' in directory.name else 3857944,
                'source_line':0,'source_file':remote,'local_file':relative,'source_row_sha256':digest,
                'environment_id':row['specification']['environment_id'],'evaluation_scope':row['scope'],
                'source_row_encoding':'UTF-8 JSONL line without line ending'}
            registry['combinations'][key]={'model_id':row['model_id'],'seed':row['seed'],
                'observations':[reference],'canonical_reference':reference,'observations_recorded':1,
                'condition_conflict':False,'configuration':row['specification']}
            additions.append(key)
    registry['unique_completed_combinations']=len(registry['combinations'])
    registry['physical_trials_recorded']=sum(len(r['observations']) for r in registry['combinations'].values())
    registry['updated_utc']=datetime.now(timezone.utc).isoformat()
    temporary=args.registry.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(args.registry)
    print(json.dumps({'added_complete_keys':additions,'unique_completed_combinations':registry['unique_completed_combinations'],
                      'physical_trials_recorded':registry['physical_trials_recorded']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--gpu-root',type=Path,required=True)
    p.add_argument('--results',type=Path,nargs='+',required=True)
    main(p.parse_args())
