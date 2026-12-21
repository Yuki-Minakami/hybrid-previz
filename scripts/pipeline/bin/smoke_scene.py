"""Synthetic editable probe, only used for the installation and packaging smoke test."""
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
job=Path(sys.argv[-1])
sys.path.insert(0,str(root/'work/triple'))
import bpy
import core
import numpy as np
from fractions import Fraction
info=json.loads((job/'source.json').read_text())
rate=Fraction(info['fps'])
s=core.init('smoke','合成验机')
s.frame_end=info['num_frames']
s.render.fps=round(rate)
s.render.fps_base=s.render.fps/float(rate)
s.render.resolution_x=info['width']
s.render.resolution_y=info['height']
core.h=core.w*info['height']/info['width']
core.CAMDATA['smoke']=[np.eye(3) for i in range(s.frame_end)]
g=core.stage(0,'合成验机相机',0,s.frame_end-1,303)
core.TARGETS['smoke']={'01':[[210+i*1.2,78,49,8,8,4,153,144,147,170,267,144,275,170] for i in range(s.frame_end)]}
core.animated(g,'合成验机标准人偶','blue',1,'01')
core.box('底板',(0,4,-1.03),(10,10,.10),g['env'],core.mat('地面',(140,131,120)))
core.light('主光',(-1,0,2),(0,2,0),190,2,g['light'])
s.frame_set(1)
s.camera=g['cam']
core.save('合成验机','仅用于测试',job)
