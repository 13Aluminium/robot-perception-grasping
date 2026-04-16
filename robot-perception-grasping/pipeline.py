"""End-to-end detection + depth + grasp planning."""
import argparse, time, yaml, cv2, numpy as np
from detect import Detector
from depth_processing import detections_to_poses
from grasp_planner import plan_grasps

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--rgb', required=True)
    ap.add_argument('--depth', required=True)
    ap.add_argument('--intrinsics', default='configs/camera_intrinsics.yaml')
    args=ap.parse_args()
    with open(args.intrinsics,'r',encoding='utf-8') as f: intr=yaml.safe_load(f)
    rgb=cv2.imread(args.rgb); depth=np.load(args.depth)
    detector=Detector()
    t0=time.time(); det=detector.predict(rgb); poses=detections_to_poses(det, depth, intr); grasps=plan_grasps(poses); dt=time.time()-t0
    print({'detections':det, 'top_grasp': grasps[0] if grasps else None, 'fps': 1.0/max(dt,1e-6)})
if __name__=='__main__': main()
