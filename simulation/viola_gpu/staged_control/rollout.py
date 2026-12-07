"""Selected simulation entry with source verification and historical reuse."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent


def main(args):
    config=json.loads((HERE/'current_controller.json').read_text())
    if args.show_config:
        print(json.dumps(config,ensure_ascii=False,indent=2));return
    if args.seed is None:raise ValueError('--seed required for lookup or execution')
    for relative,digest in config['verified_core_source_sha256'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Selected control implementation changed: '+relative)
    from run import identity,known
    model_id,spec=identity('lqr',1.,args.jitter)
    identifiers=[model_id]
    if args.jitter==0:
        identifiers.extend(config.get('equivalent_completed_model_ids_for_zero_jitter',[]))
    previous=known()
    for identifier in identifiers:
        key=identifier+'|'+str(args.seed)
        if key in previous:
            print(json.dumps({'reused':True,'combination_key':key,'prior':previous[key],
                'no_new_episode':True,'equivalence':'same control and goals; saved-state check verified planning-check reorder' if identifier!=model_id else None}));return
    if args.describe:
        print(json.dumps({'model_id':model_id,'combination_key':model_id+'|'+str(args.seed),'scope':spec['scope'],'would_run_new_episode':False}));return
    if args.output is None:raise ValueError('--output required for a new episode')
    raise SystemExit(subprocess.call([sys.executable,'-u',str(HERE/'run.py'),'--method','lqr','--seed',str(args.seed),
        '--jitter',str(args.jitter),'--output',str(args.output)]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--jitter',type=float,default=0.)
    p.add_argument('--show-config',action='store_true');p.add_argument('--describe',action='store_true');p.add_argument('--output',type=Path)
    main(p.parse_args())
