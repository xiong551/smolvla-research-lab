"""Select automatically solved poses only after checking generated paths."""
import copy
import numpy as np
from planner import generate_segment,STAGE_LIMITS,gpu
from cartesian import generate as generate_cartesian


def select_route(sim,planner,plan,collider,progress=lambda text:None):
    obs=sim.observation();cfg=sim.cfg;checks=[]
    ordered=sorted(enumerate(plan['candidates']),key=lambda pair:(abs(pair[1]['orientation']['tilt_rad']),pair[1]['orientation']['height_offset_m'],pair[1]['cost']))
    for index,original in ordered:
        c=copy.deepcopy(original);grasp=np.array(c['grasp_q']);lift,preplace,_=np.array(c['waypoint_q'])
        tp=planner.kin.fk(gpu(grasp))[0].detach().cpu().numpy()
        relativep=tp[:3,:3].T@(np.array(obs['block']['xyz'])-tp[:3,3]);relativer=tp[:3,:3].T
        jobs=[('approach',obs['q_rad'],lift,'grasp',False,0.),('descend',lift,grasp,'grasp',False,0.)]
        routechecks=[]
        for name,start,end,phase,held,finger in jobs:
            if name=='descend':
                try:ref,info=generate_cartesian(planner.kin,start,end,STAGE_LIMITS[phase])
                except ValueError:
                    routechecks.append({'segment':name,'passed':False,'reason':'Cartesian descend IK or timing infeasible'});break
            else:ref,info=generate_segment(start,np.zeros(6),np.zeros(6),end,STAGE_LIMITS[phase])
            report=collider.check(ref,[finger,finger],obs['block']['xyz'],obs['block']['quat_xyzw'],
                                  (relativep,relativer) if held else None)
            routechecks.append({'segment':name,'trajectory':info,**report})
            progress('route candidate%s %s collision%s'%(index,name,report['passed']))
            if not report['passed']:break
        record={'candidate_index':index,'checks':routechecks,'selected':False};checks.append(record)
        if len(routechecks)!=2 or not all(r['passed'] for r in routechecks):continue
        # Loaded transfer and release must use the measured grasp. The former
        # pipeline wrongly rejected a hypothetical low transfer before running
        # the software re-planner that would replace it after physical grasp.
        c['loaded_route_requires_measured_grasp_replanning']=True
        record['selected']=True
        return c,checks
        # Lowest collision-free release height is selected by software. Search
        # up from cube resting height; stop below transfer clearance.
        offset_world=tp[:3,:3]@relativep
        bottom=cfg['table_top']+cfg['box_wall_thickness_m']+cfg['cube_size_m']/2+.005-offset_world[2]
        levels=np.arange(bottom,c['preplace_xyz'][2]+.0001,cfg['cube_size_m']/4)
        if len(levels)==0:continue
        points=np.repeat(np.array(c['release_xyz'])[None,:],len(levels),axis=0);points[:,2]=levels
        solved=planner.kin.solve(points,np.array(c['grasp_rotation']),preplace,multistart=5,iterations=400)
        for j,point in enumerate(points):
            if solved['position_error_m'][j]>.003 or solved['orientation_error_rad'][j]>.15:continue
            release=solved['q'][j]
            ref,info=generate_segment(preplace,np.zeros(6),np.zeros(6),release,STAGE_LIMITS['place'])
            report=collider.check(ref,[-.02,-.02],obs['block']['xyz'],obs['block']['quat_xyzw'],
                                  (relativep,relativer),allow_floor=True)
            record['checks'].append({'segment':'release_height_search','release_tcp_xyz':point.tolist(),
                                     'trajectory':info,**report})
            progress('route candidate%s release_height%.3f collision%s'%(index,point[2],report['passed']))
            if report['passed']:
                c['release_xyz']=point.tolist();c['waypoint_q'][2]=release.tolist()
                c['release_height_chosen_by_collision_search']=True
                c['expected_cube_release_height_m']=float((planner.kin.fk(gpu(release))[0].detach().cpu().numpy()[:3,3]+offset_world)[2])
                record['selected']=True
                return c,checks
    raise RuntimeError('No collision-free automatic route: '+str(checks)[:2500])
