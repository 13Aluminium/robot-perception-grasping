"""Candidate grasp generation and ranking."""
from typing import List, Dict
import numpy as np

def score_grasp(pose3d):
    x,y,z=pose3d
    return float(1.0/(1e-3+abs(x)+abs(y)+z))

def plan_grasps(poses:List[Dict]) -> List[Dict]:
    candidates=[]
    for p in poses:
        x,y,z=p['pose_3d']
        for yaw in (-0.5,0.0,0.5):
            cand={'target':p['label'],'grasp_pose':[x,y,z,yaw], 'score':score_grasp((x,y,z)) - abs(yaw)*0.1}
            candidates.append(cand)
    return sorted(candidates, key=lambda c: c['score'], reverse=True)
