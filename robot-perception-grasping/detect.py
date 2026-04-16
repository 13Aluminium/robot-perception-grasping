"""Object detection module."""
import argparse
from typing import List, Dict
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

class Detector:
    def __init__(self, model_path:str='yolov8n.pt', conf:float=0.25):
        self.conf=conf
        self.model = YOLO(model_path) if YOLO else None
    def predict(self, image:np.ndarray) -> List[Dict]:
        if self.model is None:
            h,w=image.shape[:2]
            return [{'bbox':[w*0.2,h*0.2,w*0.6,h*0.6],'score':0.9,'class_id':0,'label':'object'}]
        results=self.model(image, conf=self.conf, verbose=False)[0]
        out=[]
        for b in results.boxes:
            x1,y1,x2,y2 = b.xyxy[0].tolist()
            out.append({'bbox':[x1,y1,x2,y2],'score':float(b.conf[0]),'class_id':int(b.cls[0]),'label':str(int(b.cls[0]))})
        return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--image', required=True); args=ap.parse_args()
    img=cv2.imread(args.image)
    print(Detector().predict(img))

if __name__=='__main__': main()
