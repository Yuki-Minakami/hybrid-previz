"""Measure continuous source camera motion and retain cut candidates for inspection."""
from pathlib import Path
import argparse
import json

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

parser=argparse.ArgumentParser()
parser.add_argument('folder',type=Path)
parser.add_argument('keys',nargs='+')
args=parser.parse_args()
cv.setNumThreads(1)

def process(q):
    meta=json.loads((q/'source.json').read_text())
    cuts=sorted(set(meta['starts']))
    frames=sorted((q/'frames').glob('*.jpg'))
    transforms=[]
    previous=None
    total=np.eye(3)
    scores=[]
    for i,f in enumerate(frames):
        img=cv.imdecode(np.fromfile(f,dtype=np.uint8),cv.IMREAD_GRAYSCALE)
        height,width=img.shape
        if previous is None or i in cuts:
            total=np.eye(3)
            transforms.append(total.copy())
            scores.append(None)
            previous=img
            continue
        mask=np.full(img.shape,255,dtype=np.uint8)
        border=9
        mask[:border]=mask[-border:]=0
        mask[:,:border]=mask[:,-border:]=0
        mask[int(height*.35):int(height*.91),int(width*.27):int(width*.71)]=0
        features=cv.goodFeaturesToTrack(previous,350,.009,5,mask=mask)
        if features is not None and len(features)>=12:
            matched,valid,forward=cv.calcOpticalFlowPyrLK(previous,img,features,None,winSize=(23,23),maxLevel=3)
            back,valid_back,_=cv.calcOpticalFlowPyrLK(img,previous,matched,None,winSize=(23,23),maxLevel=3)
            ok=(valid[:,0]>0)&(valid_back[:,0]>0)&(np.linalg.norm(back[:,0]-features[:,0],axis=1)<1.0)&(forward[:,0]<24)
            if np.count_nonzero(ok)>=12:
                fit,status=cv.estimateAffinePartial2D(features[ok,0],matched[ok,0],method=cv.RANSAC,
                                                       ransacReprojThreshold=1.25,maxIters=600,refineIters=8)
                if fit is not None and status.mean()>=.4 and abs(np.linalg.det(fit[:,:2])-1)<.12 and np.linalg.norm(fit[:,2])<25:
                    total=np.vstack((fit,[0,0,1]))@total
                    scores.append(round(float(status.mean()),4))
                else:scores.append(None)
            else:scores.append(None)
        else:scores.append(None)
        transforms.append(total.copy())
        previous=img
    out=np.array(transforms)
    ends=cuts[1:]+[len(frames)]
    summaries=[]
    for lo,hi in zip(cuts,ends):
        matrix=gaussian_filter1d(out[lo:hi],1.35,axis=0,mode='nearest')
        matrix=np.einsum('fij,jk->fik',matrix,np.linalg.inv(matrix[0]))
        out[lo:hi]=matrix
        center=np.array([width/2,height/2,1])
        drift=(matrix@center-center)[:,:2]
        zoom=np.linalg.norm(matrix[:,:2,0],axis=1)
        samples=[u for u in scores[lo:hi] if u is not None]
        summaries.append(dict(start=lo,end=hi-1,drift_peak=np.round(np.max(abs(drift),axis=0),2).tolist(),
                              zoom_min=round(float(zoom.min()),4),zoom_max=round(float(zoom.max()),4),
                              accepted_frames=len(samples)))
    record=dict(width=width,height=height,transforms=out.tolist(),inlier_fraction=scores,shot_summaries=summaries)
    (q/'reference_camera.json').write_text(json.dumps(record,ensure_ascii=False))
    print(q.name,summaries,flush=True)
for k in args.keys:process(args.folder/k)
