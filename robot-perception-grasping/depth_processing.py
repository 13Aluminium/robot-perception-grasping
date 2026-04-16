"""Depth to 3D conversion utilities."""
from typing import Dict, List
import numpy as np

def bbox_center(box):
    x1,y1,x2,y2=box
    return int((x1+x2)/2), int((y1+y2)/2)

def detections_to_poses(detections:List[Dict], depth:np.ndarray, intrinsics:Dict) -> List[Dict]:
    fx, fy, cx, cy = intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']
    poses=[]
    for d in detections:
        u,v=bbox_center(d['bbox'])
        z=float(depth[v,u])
        x=(u-cx)*z/fx; y=(v-cy)*z/fy
        poses.append({**d, 'pose_3d':[x,y,z]})
    return poses
