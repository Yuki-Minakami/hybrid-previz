"""Run in Blender after reopening a saved project, never run its embedded scripts."""
import bpy,sys,json,math,itertools
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view
out=Path(sys.argv[-1])
scene=bpy.context.scene
assert scene.frame_start==1 and scene.camera and not bpy.data.libraries
for seq in (bpy.data.images,bpy.data.sounds,bpy.data.fonts,bpy.data.movieclips,bpy.data.volumes):
    for asset in seq:
        if asset.users and asset.filepath and not asset.filepath.startswith('<') and getattr(asset,'source','') not in ('GENERATED','VIEWER'):
            if not getattr(asset,'packed_file',None) and not getattr(asset,'packed_files',None):
                raise ValueError('资源没有内置 '+asset.name)
assert any(x.packed_file for x in bpy.data.sounds)
rigs=[o for o in scene.objects if o.type=='ARMATURE']
assert rigs
if out.name=='reopened.json':
    for n in {1,scene.frame_end,(scene.frame_end+1)//2}:
        scene.frame_set(n)
        assert scene.camera and scene.camera.data.type=='PERSP'
    out.write_text(json.dumps(dict(frames=scene.frame_end,rigs=len(rigs))),encoding='utf8')
    sys.exit(0)
def point(p):
    v=world_to_camera_view(scene,cam,p)
    return [round(v.x,5),round(1-v.y,5)]
def issue(code,key,p):
    ident=code+'|'+key
    hits[ident]=point(p)
    direction=p-cam.matrix_world.translation
    if direction.length>0:
        ok,loc,_,_,obj,_=scene.ray_cast(dg,cam.matrix_world.translation,direction.normalized(),distance=direction.length+.005)
        front[ident]=obj.name if ok else None
def shape(o):
    e=o.evaluated_get(dg)
    m=e.data
    if not m.polygons:return
    vs=[e.matrix_world@v.co for v in m.vertices]
    lo=Vector(tuple(map(min,zip(*vs))));hi=Vector(tuple(map(max,zip(*vs))))
    return (lo,hi,vs,m)
def tree(o):
    if o not in cache:
        _,_,vs,m=shapes[o]
        cache[o]=BVHTree.FromPolygons(vs,[p.vertices[:] for p in m.polygons])
    return cache[o]
def overlaps(a,b):
    return all(a[0][k]<=b[1][k] and b[0][k]<=a[1][k] for k in range(3))
def inside(v,o):
    p,n,_,d=tree(o).find_nearest(v)
    return p is not None and (v-p).dot(n)<-0.002 and all(shapes[o][0][k]<v[k]<shapes[o][1][k] for k in range(3))
owners={}
for r in rigs:
    for o in scene.objects:
        if o.type=='MESH' and (o.parent==r or o.find_armature()==r or any(c in r.users_collection for c in o.users_collection)):
            owners[o]=r
marks=sorted((m.frame,m.camera.name) for m in scene.timeline_markers if m.camera)
assert marks and marks[0][0]==1 and len(set(f for f,_ in marks))==len(marks)
prev={}; rows=[]; total=0
for i in range(scene.frame_end):
    if (out.parent/'STOP').exists() or (out.parents[2]/'STOP').exists():raise InterruptedError()
    scene.frame_set(i+1)
    cam=scene.camera
    assert cam.data.type=='PERSP'
    dg=bpy.context.evaluated_depsgraph_get()
    shapes={};cache={};hits={};front={};actors={};pairs=0
    for o in scene.objects:
        if o.type=='MESH' and not o.hide_render:
            a=shape(o)
            if a:shapes[o]=a
    bodies=[o for o in shapes if o in owners]
    total+=len(bodies)
    for a in bodies:
        for b in shapes:
            if a==b or (b in owners and a.name>b.name):continue
            A,B=shapes[a],shapes[b]
            if not overlaps(A,B):continue
            pairs+=1
            hit=tree(a).overlap(tree(b))
            if hit or inside(A[2][0],b) or inside(B[2][0],a):
                mid=(Vector(tuple(map(max,zip(A[0],B[0]))))+Vector(tuple(map(min,zip(A[1],B[1])))))/2
                code='mesh' if hit else 'inside'
                if b not in owners and (B[1]-B[0]).z<.2 and 'torso' in a.name:code='plane'
                issue(code,a.name+'|'+b.name,mid)
    for r in rigs:
        if not any(owners[o]==r for o in bodies):continue
        rig=r.evaluated_get(dg)
        bones=rig.pose.bones
        def pt(name,end='head'):return rig.matrix_world@getattr(bones[name],end)
        H=max(.001,rig.matrix_world.to_scale().x)
        pts={'head':(pt('head')+pt('head','tail'))/2,'hip':pt('torso')}
        for side in ['.L','.R']:
            for upper,lower,joint,tip,limit in [('upper_arm','forearm','elbow','wrist',155),('thigh','shin','knee','ankle',160)]:
                x,y=upper+side,lower+side
                u,v=pt(x,'tail')-pt(x),pt(y,'tail')-pt(y)
                if math.degrees(u.angle(v,math.pi))>limit:issue('bend',r.name+'|'+y,pt(y))
                pts[joint+side]=pt(y);pts[tip+side]=pt(y,'tail')
                if joint=='elbow':pts['shoulder'+side]=pt(x)
            foot=pts['ankle'+side]
            ok,loc,normal,_,obj,_=scene.ray_cast(dg,foot-Vector((0,0,.06*H)),Vector((0,0,-1)),distance=2*H)
            gap=foot.z-loc.z if ok else None
            if gap is None or gap>.16*H:issue('support',r.name+side,foot)
            elif gap<.09*H and (r.name,side) in prev:
                last,pos=prev[r.name,side]
                if last==i-1 and (foot-pos).length>.035*H:issue('slide',r.name+side,foot)
            prev[r.name,side]=(i,foot.copy())
        for name,p in pts.items():
            key=r.name,name
            if key in prev and prev[key][0]==i-1 and (prev[key][1]-p).length>.25*H:issue('jump',r.name+'|'+name,p)
            prev[key]=(i,p.copy())
        actors[r.name]={name:point(v) for name,v in pts.items()}
    rows.append(dict(frame=i,camera=cam.name,lens=round(cam.data.lens,4),actors=actors,pairs=pairs,hits=hits,front=front))
assert total>0,'未识别人偶网格'
out.write_text(json.dumps(dict(rows=rows,starts=[f-1 for f,_ in marks]),ensure_ascii=False,allow_nan=False),encoding='utf8')
