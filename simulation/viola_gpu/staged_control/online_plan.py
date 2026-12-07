"""Replan loaded paths from measured grasp geometry, not assumed alignment."""
import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation
from planner import cells,generate_segment,STAGE_LIMITS
from cartesian import generate as generate_cartesian


def loaded_transfer(task,route):
    cfg=task.sim.cfg;current=task.pose();localp,localr=task.held
    choices=[]
    # Orientation changes only if needed for reachability; all candidates
    # explicitly move the real held cube in collision prediction.
    rotations=[current[:3,:3]]
    rotations.extend(Rotation.from_rotvec([0,angle,0]).as_matrix()@current[:3,:3] for angle in (-.10,.10))
    for ri,r in enumerate(rotations):
        offset=r@localp;cube_r=r@localr
        halfz=cfg['cube_size_m']/2*np.abs(cube_r[2]).sum()
        minimum_tcp=cfg['table_top']+cfg['box_outer_size_m'][2]+halfz+.012-offset[2]
        for extra in (0.,.008,.016):
            height=max(current[2,3],minimum_tcp+extra)
            for cell in cells(cfg):
                for fraction in (0.,.5,1.):
                    xy=cell['center'].copy()
                    xy[0]=cell['allowed_low'][0]+.003+fraction*(cell['allowed_high'][0]-cell['allowed_low'][0]-.006)
                    above=current[:3,3].copy();above[2]=height
                    endpoint=np.r_[xy-offset[:2],height]
                    choices.append({'rotation':r,'rotation_choice':ri,'lift_xyz':above,'preplace_xyz':endpoint,
                        'target_xy':xy,'cell':cell['index'],'required_tcp_height_m':minimum_tcp,
                        'predicted_payload_half_height_m':halfz,'height_extra_m':extra})
    xyz=[];rot=[]
    for c in choices:
        xyz.extend([c['lift_xyz'],c['preplace_xyz']]);rot.extend([c['rotation'],c['rotation']])
    solved=task.planner.kin.solve(xyz,rot,task.obs['q_rad'],multistart=5,iterations=500)
    feasible=[];checked=[]
    for i,c in enumerate(choices):
        ids=slice(i*2,i*2+2)
        if max(solved['position_error_m'][ids])>.003 or max(solved['orientation_error_rad'][ids])>.13:continue
        c['q_lift'],c['q_preplace']=solved['q'][ids]
        c['cost']=float(np.abs(c['q_lift']-task.nominal[:6]).sum()+np.abs(c['q_preplace']-c['q_lift']).sum()+
                        4*c['rotation_choice']+c['height_extra_m']*10)
        feasible.append(c)
    feasible.sort(key=lambda c:c['cost'])
    for c in feasible:
        segments=[]
        for name,start,v,a,end in [('loaded_lift',task.nominal[:6],task.nominal[6:12],task.nominal[12:],c['q_lift']),
                                   ('loaded_transfer',c['q_lift'],np.zeros(6),np.zeros(6),c['q_preplace'])]:
            try:refs,info=generate_cartesian(task.planner.kin,start,end,STAGE_LIMITS['transfer'])
            except ValueError:
                segments.append({'name':name,'check':{'passed':False,'reason':'Cartesian path infeasible'}});break
            check=task.collider.check(refs,task.obs['finger_q_m'],task.obs['block']['xyz'],task.obs['block']['quat_xyzw'],task.held)
            segments.append({'name':name,'check':check})
            if not check['passed']:break
        checked.append({'cell':c['cell'],'height':float(c['lift_xyz'][2]),'rotation_choice':c['rotation_choice'],'segments':segments})
        if len(segments)==2 and all(r['check']['passed'] for r in segments):
            result=copy.deepcopy(route)
            result.update(cell=c['cell'],target_xy=c['target_xy'].tolist(),lift_xyz=c['lift_xyz'].tolist(),
                          preplace_xyz=c['preplace_xyz'].tolist(),loaded_rotation=c['rotation'].tolist(),
                          q_lift_loaded=c['q_lift'].tolist(),q_preplace_loaded=c['q_preplace'].tolist(),
                          actual_grasp_offset_tcp_m=localp.tolist(),predicted_cube_half_height_m=float(c['predicted_payload_half_height_m']),
                          software_replanned_after_physical_grasp=True)
            return result,{'candidate_count':len(choices),'kinematically_feasible':len(feasible),'checked':checked,
                           'selected':{k:result[k] for k in ['cell','target_xy','lift_xyz','preplace_xyz','actual_grasp_offset_tcp_m','loaded_rotation']}}
    raise ValueError('No collision-free loaded route for actual grasp: '+json.dumps({'feasible':len(feasible),'checked':checked})[:2000])


def release(task,route):
    cfg=task.sim.cfg;rotation=np.array(route['loaded_rotation']);localp,localr=task.held
    offset=rotation@localp
    minimum_cube_z=cfg['table_top']+cfg['box_wall_thickness_m']+cfg['cube_size_m']/2+.004
    minimum_tcp_z=minimum_cube_z-offset[2]
    levels=np.arange(minimum_tcp_z,task.pose()[2,3]+.004,.005)
    cell=next(c for c in cells(cfg) if c['index']==route['cell'])
    points=[]
    for height in levels:
        for fraction in (.5,0.,1.):
            xy=cell['center'].copy()
            xy[0]=cell['allowed_low'][0]+.003+fraction*(cell['allowed_high'][0]-cell['allowed_low'][0]-.006)
            points.append(np.r_[xy-offset[:2],height])
    points=np.array(points)
    if not len(points):raise ValueError('No release height below current loaded pose')
    solved=task.planner.kin.solve(points,rotation,task.obs['q_rad'],multistart=6,iterations=450)
    checked=[]
    for j,p in enumerate(points):
        if solved['position_error_m'][j]>.003 or solved['orientation_error_rad'][j]>.13:continue
        q=solved['q'][j]
        # These conditions were already required after full path generation.
        # Check them first: most low poses cannot open their jaws inside a cell,
        # so expensive Cartesian optimization would be discarded anyway.
        endpoint_refs=np.tile(np.r_[q,np.zeros(12)],(2,1))
        endpoint=task.collider.check(endpoint_refs,task.obs['finger_q_m'],task.obs['block']['xyz'],task.obs['block']['quat_xyzw'],task.held,allow_floor=True)
        record={'tcp_xyz':p.tolist(),'endpoint_collision_check':endpoint};checked.append(record)
        if not endpoint['passed']:continue
        opening_refs=np.tile(np.r_[q,np.zeros(12)],(800,1))
        opening_fingers=np.minimum(0.,np.array(task.obs['finger_q_m'])[None,:]+np.arange(1,801)[:,None]*.00004)
        opening=task.collider.check(opening_refs,opening_fingers,task.obs['block']['xyz'],task.obs['block']['quat_xyzw'],task.held,allow_floor=True)
        record['opening_collision_check']=opening
        if not opening['passed']:continue
        from gpu_idle_guard import progress
        progress('release candidate endpoint/opening feasible '+str(j))
        try:refs,info=generate_cartesian(task.planner.kin,task.nominal[:6],q,STAGE_LIMITS['place'])
        except ValueError:continue
        check=task.collider.check(refs,task.obs['finger_q_m'],task.obs['block']['xyz'],task.obs['block']['quat_xyzw'],task.held,allow_floor=True)
        record['collision_check']=check
        if check['passed']:
            return q,{'selected_tcp_xyz':p.tolist(),'predicted_cube_release_center_m':(p+offset).tolist(),
                'height_candidates':len(points),'checked':checked,'software_selected':True,
                'optimization':'same endpoint/opening/path acceptance, cheaper mandatory checks first'}
    raise ValueError('No collision-free release height for measured held cube')
