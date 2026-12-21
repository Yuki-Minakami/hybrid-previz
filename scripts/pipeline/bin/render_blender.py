"""Render editable Cycles scenes, resuming from verified frame files."""
import argparse
import json
from pathlib import Path
import sys

import bpy

p=argparse.ArgumentParser()
p.add_argument('output',type=Path)
p.add_argument('first',type=int)
p.add_argument('last',type=int)
p.add_argument('--backend',choices=('OPTIX','CUDA','CPU'),default='OPTIX')
p.add_argument('--preview',action='store_true')
p.add_argument('--describe',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
s=bpy.context.scene
markers=sorted((m.frame,m.camera.name) for m in s.timeline_markers if m.camera)
if not markers and s.camera:
    markers=[(s.frame_start,s.camera.name)]
assert markers and markers[0][0]==1 and s.frame_start==1
assert len({i for i,_ in markers})==len(markers)
assert markers[-1][0]<=s.frame_end
assert s.render.engine=='CYCLES'
assert all(bpy.data.objects[name].data.type=='PERSP' for _,name in markers)
assert any(x.type=='ARMATURE' for x in s.objects),'Missing mannequin'
assert s.cycles.samples>=3 and any(x.packed_file for x in bpy.data.sounds)
if a.describe:
    data={'frames':s.frame_end,'resolution':[s.render.resolution_x,s.render.resolution_y],
          'fps':s.render.fps/s.render.fps_base,'markers':markers,
          'external_images':[x.filepath for x in bpy.data.images if x.source=='FILE' and x.filepath and not x.packed_file],
          'external_sounds':[x.filepath for x in bpy.data.sounds if x.filepath and not x.packed_file],
          'libraries':[x.filepath for x in bpy.data.libraries]}
    print('WHITE_PROJECT '+json.dumps(data,ensure_ascii=True),flush=True)
    sys.exit(0)
if a.backend!='CPU':
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type=a.backend
    prefs.refresh_devices()
    matches=[d for d in prefs.devices if d.type==a.backend]
    assert matches,'Requested Cycles GPU backend has no device'
    for d in prefs.devices:
        d.use=d in matches
    s.cycles.device='GPU'
    if hasattr(s.cycles,'denoising_use_gpu'):
        s.cycles.denoising_use_gpu=True
    print('GPU',[(d.name,d.type) for d in matches],flush=True)
else:
    s.cycles.device='CPU'
s.render.resolution_percentage=100
s.render.use_sequencer=False
s.render.use_persistent_data=True
s.render.image_settings.file_format='PNG'
s.render.image_settings.compression=5
if a.preview:
    s.cycles.samples=1
    s.render.resolution_y=round(216*s.render.resolution_y/s.render.resolution_x)*2
    s.render.resolution_x=432
assert 0<=a.first<=a.last<s.frame_end
for i in range(a.first,a.last+1):
    if (a.output.parent/'STOP').exists() or (a.output.parent.parents[1]/'STOP').exists():raise InterruptedError(a.output)
    j=max(j for j,(f,_) in enumerate(markers) if f<=i+1)
    q=a.output/f'shot{j}'
    q.mkdir(parents=True,exist_ok=True)
    dest=q/f'{i:04}.png'
    if dest.exists() and dest.stat().st_size>128:
        continue
    partial=q/f'{i:04}.part.png'
    s.frame_set(i+1)
    s.camera=bpy.data.objects[markers[j][1]]
    s.render.filepath=str(partial)
    bpy.ops.render.render(write_still=True)
    partial.replace(dest)
