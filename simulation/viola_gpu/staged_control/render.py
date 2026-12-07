"""Video from an existing three-stage trial; no new policy/physics episode."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import argparse,hashlib,json,sys,time,subprocess
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent/'tools'))
from render_saved_states import StateRenderer,panel,encoder
from gpu_idle_guard import atomic_json,progress


def main(trial,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    episode=json.loads((trial/'episode.json').read_text())
    if not episode['completed']:raise RuntimeError('Trial incomplete')
    rows=[json.loads(s) for s in (trial/'steps.jsonl').read_text().splitlines()]
    render=StateRenderer(ROOT/'results/measured_scene_20261207_v1/scene')
    video=out/'automatic_three_stage.mp4'
    # Use actual 1ms saved physics states at the nearest 30fps timestamp;
    # never interpolate positions or synthesize a smoother motion.
    dense=np.load(trial/'dense_trace.npz')
    sample_ids=np.minimum((np.arange(1,int(np.ceil(len(dense['qpos'])/1000*30))+1)*1000/30).round().astype(int)-1,len(dense['qpos'])-1)
    process=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s','640x544','-r','30','-i','pipe:0','-an','-c:v','h264_nvenc','-gpu','0','-preset','slow','-cq','21',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    phases={};started=time.perf_counter()
    try:
        for i,sample in enumerate(sample_ids):
            row=rows[min(sample//67,len(rows)-1)]
            phase=row['stage'];phases.setdefault(phase,(sample+1)*.001)
            observed=dict(row['observation']);q=dense['qpos'][sample]
            observed.update(q_rad=q[:6].tolist(),finger_q_m=q[6:8].tolist(),
                block={**observed['block'],'xyz':q[8:11].tolist(),'quat_xyzw':q[[12,13,14,11]].tolist()})
            image=render.frame(observed)
            title='Automatic trajectory + phase LQR | '+phase.upper()
            subtitle='Saved state | t=%.2fs | %s'%((sample+1)*.001,row['substage'])
            frame=panel(image,title,subtitle,completed=(i==len(sample_ids)-1 and episode['success']))
            process.stdin.write(frame.tobytes())
            if i in (0,len(sample_ids)//2,len(sample_ids)-1):frame.save(out/('preview_%04d.png'%i))
            if i%50==0:progress('render automatic three-stage frame '+str(i+1))
        process.stdin.close()
        if process.wait()!=0:raise RuntimeError('NVENC video encode failed')
    finally:
        if process.poll() is None:
            if process.stdin and not process.stdin.closed:process.stdin.close()
            process.wait(timeout=30)
    probe=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames,width,height,r_frame_rate,duration','-of','json',str(video)],capture_output=True,text=True,check=True)
    info=json.loads(probe.stdout)['streams'][0]
    assert int(info['nb_read_frames'])==len(sample_ids)
    np.savez_compressed(out/'frame_source_indices.npz',dense_sample_index=sample_ids)
    report={'completed':True,'scope':'saved state replay of classical control task','source_key':episode['combination_key'],
        'original_success':episode['success'],'uses_VLA':False,'video':str(video),'physics_steps':0,
        'render_wall_seconds':time.perf_counter()-started,'physical_gpu':1,'encoding':'h264_nvenc',
        'phase_begin_sim_seconds':phases,'maximum_assigned_pose_error':render.max_state_error,
        'frame_source':'nearest original 1ms physics sample at 30fps; no interpolation; at most 1/30s duration rounding',
        'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),
        'source_steps_sha256':hashlib.sha256((trial/'steps.jsonl').read_bytes()).hexdigest(),**info}
    atomic_json(out/'report.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.trial,a.output)
