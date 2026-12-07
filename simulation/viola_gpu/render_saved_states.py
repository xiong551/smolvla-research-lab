"""Render existing completed states. No integration, policy or new trial.

One recorded pose per original 67ms sample, no interpolation. MuJoCo Warp
forward/refit/render and NVIDIA video encoding run on the remote 4090.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ.get('SMOLVLA_CUDA_ORDER','1')
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time
import numpy as np
import mujoco
import mujoco_warp as mw
import warp as wp
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'tools'))
from gpu_idle_guard import atomic_json,progress


class StateRenderer:
    def __init__(self,scene):
        wp.init();wp.set_device('cuda:0')
        self.model=mujoco.MjModel.from_xml_path(str(scene/'scene.xml'))
        data=mujoco.MjData(self.model)
        self.m=mw.put_model(self.model)
        self.d=mw.put_data(self.model,data,nworld=1,nconmax=512,njmax=512)
        self.block=int(self.model.joint('blue_block_joint').qposadr[0])
        self.rc=mw.create_render_context(self.model,nworld=1,cam_res=(640,480),render_rgb=[True],render_depth=[False],use_shadows=True,use_textures=False)
        self.rgb=wp.empty((1,480,640),dtype=wp.vec3,device='cuda:0')
        self.graph=None
        self.max_state_error=0.

    def frame(self,obs):
        pose=np.zeros((1,self.model.nq),dtype=np.float32)
        pose[0,:6]=obs['q_rad'];pose[0,6:8]=obs['finger_q_m']
        pose[0,self.block:self.block+3]=obs['block']['xyz']
        x,y,z,w=obs['block']['quat_xyzw']
        pose[0,self.block+3:self.block+7]=[w,x,y,z]
        self.d.qpos.assign(pose)
        if self.graph is None:
            mw.forward(self.m,self.d);mw.refit_bvh(self.m,self.d,self.rc)
            mw.render(self.m,self.d,self.rc);mw.get_rgb(self.rc,0,self.rgb)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                mw.forward(self.m,self.d);mw.refit_bvh(self.m,self.d,self.rc)
                mw.render(self.m,self.d,self.rc);mw.get_rgb(self.rc,0,self.rgb)
            self.graph=cap.graph
        else:
            wp.capture_launch(self.graph);wp.synchronize()
        self.max_state_error=max(self.max_state_error,float(np.abs(self.d.qpos.numpy()-pose).max()))
        return Image.fromarray(np.clip(self.rgb.numpy()[0]*255,0,255).astype(np.uint8))


def font(size):
    path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default()


def panel(image,title,time_label,completed=False):
    canvas=Image.new('RGB',(640,544),'#f5f7fb');canvas.paste(image,(0,40))
    draw=ImageDraw.Draw(canvas)
    draw.text((12,10),title,font=font(17),fill='#182b43')
    draw.text((12,522),time_label,font=font(14),fill='#334a62')
    if completed:
        draw.rectangle((500,488,632,514),fill='#e3f3e5')
        draw.text((512,493),'FINISHED',font=font(16),fill='#125628')
    return canvas


def encoder(path,width,height):
    return subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-n',
        '-f','rawvideo','-pix_fmt','rgb24','-s',str(width)+'x'+str(height),'-r','1000/67','-i','pipe:0',
        '-an','-c:v','h264_nvenc','-gpu','0','-preset','slow','-cq','21','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(path)],stdin=subprocess.PIPE)


def main(out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    source=ROOT/'results/integrated_control_20261207_validation_v1'
    records={}
    for label,folder in [('legacy','2026120711_legacy'),('candidate','2026120711_lqr_r008')]:
        episode=json.loads((source/folder/'episode.json').read_text())
        steps=[json.loads(s)['observation'] for s in (source/folder/'steps.jsonl').read_text().splitlines()]
        assert episode['completed'] and len(steps)==episode['control_steps']
        records[label]={'episode':episode,'observations':steps,'source':str(source/folder)}
    renderer=StateRenderer(ROOT/'results/measured_scene_20261207_v1/scene')
    processes={key:encoder(out/(key+'.mp4'),640,544) for key in records}
    combined=encoder(out/'comparison.mp4',1280,568)
    report={'scope':'render_only_from_saved_states','seed':2026120711,'new_VLA_evaluation':False,
            'physics_integration_steps':0,'real_robot_connected':False,'state_sample_dt_seconds':.067,
            'interpolation':False,'playback':'1x simulation time; completed panel holds its last frame',
            'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES']),'encoding':'h264_nvenc',
            'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for row in records.values() for p in [Path(row['source'])/'episode.json',Path(row['source'])/'steps.jsonl']}}
    last={};started=time.perf_counter()
    try:
        frames=max(len(r['observations']) for r in records.values())
        for i in range(frames):
            for key,row in records.items():
                n=len(row['observations'])
                if i<n:
                    image=renderer.frame(row['observations'][i])
                    title='Legacy LQR + Ruckig' if key=='legacy' else 'New identified LQR | R=0.08'
                    label='Recorded state | t=%.3fs / %.3fs'%((i+1)*.067,row['episode']['simulated_episode_seconds'])
                    last[key]=panel(image,title,label,completed=(i==n-1))
                    processes[key].stdin.write(last[key].tobytes())
            canvas=Image.new('RGB',(1280,568),'#e9eef5')
            canvas.paste(last['legacy'],(0,0));canvas.paste(last['candidate'],(640,0))
            d=ImageDraw.Draw(canvas)
            d.text((12,548),'Saved-state replay | same seed 2026120711 | 1x simulation time | finished side holds',font=font(14),fill='#293f59')
            combined.stdin.write(canvas.tobytes())
            if i in (0,55,frames-1):canvas.save(out/('preview_%03d.png'%i))
            if i%30==0:progress('rendered recorded-state comparison frame '+str(i+1))
        for process in list(processes.values())+[combined]:
            process.stdin.close()
            if process.wait()!=0:raise RuntimeError('NVIDIA encoder failed')
        report.update(completed=True,render_and_encode_wall_seconds=time.perf_counter()-started,
            maximum_assigned_pose_error=renderer.max_state_error,
            sources={key:{'combination_key':row['episode']['combination_key'],'success_recorded':row['episode']['success'],
                'frames':len(row['observations']),'simulation_seconds':row['episode']['simulated_episode_seconds'],
                'original_trial_wall_seconds':row['episode']['episode_wall_seconds'],'source':row['source']} for key,row in records.items()})
        assert renderer.max_state_error==0.
        report['videos']={}
        for name in ('legacy','candidate','comparison'):
            p=out/(name+'.mp4')
            probe=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                '-show_entries','stream=nb_read_frames,width,height,r_frame_rate,duration','-of','json',str(p)],capture_output=True,text=True,check=True)
            info=json.loads(probe.stdout)['streams'][0]
            expected=frames if name=='comparison' else len(records[name]['observations'])
            assert int(info['nb_read_frames'])==expected
            report['videos'][name]={'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),**info}
        atomic_json(out/'report.json',report)
        print(json.dumps(report),flush=True)
    finally:
        for process in list(processes.values())+[combined]:
            if process.poll() is None:
                if process.stdin and not process.stdin.closed:process.stdin.close()
                process.wait(timeout=30)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
