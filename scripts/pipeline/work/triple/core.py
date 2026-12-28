"""Common camera, geometry and ten-part rig for the three reconstructions."""
from pathlib import Path
import bpy, math, json, re
import numpy as np
from mathutils import Matrix, Quaternion, Vector as V
from math import pi, sin, cos
D=Path(__file__).resolve().parent
MODEL=D.parent/'pack/model/approved-ten-part-mannequin.blend'
CAMDATA={}
TARGETS={}
framerate=24000/1001
PALETTE={'red':(194,70,58),'blue':(65,93,203),'green':(58,142,83),'yellow':(202,154,46),
         'pink':(185,113,149),'stone':(145,145,139),'white':(244,244,244),'brown':(137,100,58),'orange':(208,130,56)}
PALETTE.update({k.lower():tuple(v) for k,v in json.loads((MODEL.parent/'semantic-palette.json').read_text('utf8'))['srgb_0_255'].items()})
s=None
key=None
material_cache={}
w,h,physical=432.,243.,(1920,1080)
ROOT_CAMERA_BASIS=np.array([[1,0,0],[0,0,1],[0,-1,0]],float)
SIGN=np.diag([1,-1,-1])
def init(ident,title):
    global s,key,h,physical
    key=ident
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene;s.name=title
    physical=(1920,1080)
    h=w*physical[1]/physical[0]
    s.frame_start=1;s.frame_end=1
    s.render.fps=24;s.render.fps_base=1.001
    s.render.resolution_x,s.render.resolution_y=physical
    s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=3
    s.cycles.max_bounces=2;s.cycles.diffuse_bounces=1;s.cycles.glossy_bounces=1
    s.cycles.use_denoising=True;s.cycles.denoiser='OPENIMAGEDENOISE'
    s.render.use_persistent_data=True
    s.view_settings.view_transform='AgX'
    s.view_settings.look='AgX - Medium High Contrast'
    s.view_settings.exposure=.12
    s.world=bpy.data.worlds.new('环境反射')
    s.world.use_nodes=True
    bg=s.world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.78,.80,.84,1)
    bg.inputs[1].default_value=.32
    material_cache.clear()
    return s
def mat(name,c,rough=.83,emission=0):
    if isinstance(c,str):c=PALETTE[c]
    if name in material_cache:return material_cache[name]
    v=np.asarray(c)/255.
    lin=np.where(v>.04045,((v+.055)/1.055)**2.4,v/12.92)
    m=bpy.data.materials.new(name)
    m.diffuse_color=(*lin,1);m.use_nodes=True
    b=m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value=m.diffuse_color
    b.inputs['Roughness'].default_value=rough
    b.inputs['Emission Color'].default_value=m.diffuse_color
    b.inputs['Emission Strength'].default_value=emission
    material_cache[name]=m
    return m
def unlit(name,c):
    m=mat(name,c)
    N=m.node_tree;N.nodes.clear()
    em=N.nodes.new('ShaderNodeEmission');em.inputs[0].default_value=m.diffuse_color
    out=N.nodes.new('ShaderNodeOutputMaterial')
    N.links.new(em.outputs[0],out.inputs[0])
    return m
def collect(name,base=None):
    c=bpy.data.collections.new(name);(base or s.collection).children.link(c);return c
def obj(name,data,c):
    o=bpy.data.objects.new(name,data);c.objects.link(o);return o
def mesh(name,v,f,c,m):
    me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update()
    me.materials.append(m);return obj(name,me,c)
def box(name,p,dim,c,m,e=0):
    v=[(a*dim[0]*.5,b*dim[1]*.5,z*dim[2]*.5) for a,b,z in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    o=mesh(name,v,faces,c,m);o.location=p
    if e:
        bevel=o.modifiers.new('圆角','BEVEL');bevel.width=e;bevel.segments=2
        o.modifiers.new('加权法线','WEIGHTED_NORMAL')
    return o
def lathe(name,p,profile,c,m,n=18):
    v=[(r*cos(j*2*pi/n),r*sin(j*2*pi/n),z) for r,z in profile for j in range(n)]
    f=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(len(profile)-1) for j in range(n)]
    o=mesh(name,v,f,c,m);o.location=p
    for poly in o.data.polygons:poly.use_smooth=True
    return o
def cylinder(name,p,r,l,c,m,n=14):
    return lathe(name,p,[(0,-l/2),(r,-l/2),(r,l/2),(0,l/2)],c,m,n)
def rod(name,a,b,r,c,m,n=12):
    a,b=V(a),V(b)
    q=cylinder(name,(a+b)*.5,r,(b-a).length,c,m,n)
    q.rotation_euler=(b-a).to_track_quat('Z','Y').to_euler()
    return q
def ell(name,p,d,c,m,k=1,smooth=True):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=k,radius=1,location=p)
    o=bpy.context.object
    for old in list(o.users_collection):old.objects.unlink(o)
    c.objects.link(o);o.name=name;o.scale=d;o.data.materials.append(m)
    for poly in o.data.polygons:poly.use_smooth=smooth
    return o
def light(name,p,t,power,size,c,color=(1,1,1)):
    q=bpy.data.lights.new(name,'AREA');q.energy=power;q.size=size;q.color=color
    o=obj(name,q,c);o.location=p;o.rotation_euler=(V(t)-o.location).to_track_quat('-Z','Y').to_euler()
    return o
def world(g,x,y,z):return V((x+g['off'],y,z))
def optical(g,i):
    return ROOT_CAMERA_BASIS@np.array(CAMDATA[key][i]).T@SIGN
def focal(g,i):
    return g['focal_curve'][i] if g.get('focal_curve') is not None else g['f']
def ray(g,i,x,y):
    f=focal(g,i);return optical(g,i)@np.array([(x-w/2)/f,(h/2-y)/f,-1.])
def camera_position(g,i):
    return g['location_curve'][i] if g.get('location_curve') is not None else g['cam'].location
def mark(g,i,x,y,d):return V(np.array(camera_position(g,i))+ray(g,i,x,y)*d)
def plane(g,i,x,y,xy=2,value=-1.02):
    d=ray(g,i,x,y);origin=np.array(camera_position(g,i))
    return V(origin+d*(value-origin[xy])/d[xy])
def stage(j,name,lo,hi,f,bars=None,focal_curve=None):
    offset=j*28
    c=collect(f'{j+1:02} · {name}')
    g={'off':offset,'name':name,'f':f,'lo':lo,'hi':hi,'collection':c,'focal_curve':focal_curve}
    for label,k in [('场景','env'),('角色','actor'),('道具','props'),('灯和摄影机','light')]:g[k]=collect(label,c)
    cam=bpy.data.cameras.new(name);cam.lens=f*36/w;cam.sensor_width=36;cam.clip_end=120;cam.clip_start=.04
    o=obj(name,cam,g['light']);o.location=(offset,0,0);o.rotation_mode='QUATERNION';g['cam']=o
    for i in range(lo,hi+1):
        o.rotation_quaternion=Matrix(optical(g,i).tolist()).to_quaternion()
        o.keyframe_insert('rotation_quaternion',frame=i+1)
        if focal_curve is not None:
            cam.lens=focal(g,i)*36/w
            cam.keyframe_insert('lens',frame=i+1)
    m=s.timeline_markers.new(name,frame=lo+1);m.camera=o
    if bars:
        blk=unlit('原片画幅黑边',(0,0,0))
        # Camera-local field masks follow all animated camera positions.
        if bars[0]=='top':
            limit=bars[1]
            for sign in (1,-1):
                z=sign*(h/2+.7-limit*.5)/f*.075
                item=box('原片横黑边',(0,z,-.075),((w+6)/f*.075,(limit+1.4)/f*.075,.00008),g['light'],blk)
                item.parent=o
                item.visible_shadow=False
                item.visible_diffuse=False
                item.visible_glossy=False
        else:
            limit=bars[1]
            for sign in (1,-1):
                x=sign*(w/2+.7-limit*.5)/f*.075
                item=box('原片竖黑边',(x,0,-.075),((limit+1.4)/f*.075,(h+6)/f*.075,.00008),g['light'],blk)
                item.parent=o
                item.visible_shadow=False
                item.visible_diffuse=False
                item.visible_glossy=False
    return g
def rot(y,p=0,r=0):
    return Quaternion((0,0,1),math.radians(y))@Quaternion((1,0,0),math.radians(p))@Quaternion((0,1,0),math.radians(r))
def append(label,g,color,scale):
    with bpy.data.libraries.load(str(MODEL),link=False) as (a,b):
        b.collections=['APPROVED_TEN_PART']
    c=b.collections[0];c.name=label;g['actor'].children.link(c)
    rig=next(o for o in c.objects if o.type=='ARMATURE')
    rig.name=label+' · 骨架';rig.scale=(scale,)*3;rig.rotation_mode='QUATERNION'
    rig.show_in_front=False;rig.data.display_type='STICK'
    m=mat(label.split(' · ')[0]+' · 色标',color,.72)
    for o in c.objects:
        if o.type=='MESH':
            o.data.materials[0]=m
            # Two bounces are sufficient for these diagnostic block mannequins.
    return rig
def nrm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def project(p,C,op,f):
    a=(p-C)@op
    return np.stack((w/2+f*a[...,0]/np.maximum(.10,-a[...,2]),h/2-f*a[...,1]/np.maximum(.10,-a[...,2])),axis=-1)
def capsule_score(a,b,c,d):
    # Minimum centreline distance between middle sections, ignoring joints.
    t=np.linspace(.10,.94,8)
    p=a+(b-a)*t[:,None];q=c+(d-c)*t[:,None]
    return float(np.min(np.linalg.norm(p[:,None]-q[None,:],axis=-1)))
def arm_set(g,i,root,ori,scale,landmarks,prior,contact=None,head_center=None,contact_weight=650):
    C=np.array(camera_position(g,i));O=optical(g,i);f=focal(g,i)
    R=np.array(ori.to_matrix());center=np.array(root)
    uppers=[];lowers=[];hands=[];L=.36*scale
    # The sample sphere is clipped by the screen ray, so a useful depth
    # is recovered without stretching the reference's arm meshes.
    for index,(side,sg) in enumerate((('R',-1),('L',1))):
        ax,ay,hx,hy=landmarks[index]
        sh=center+R@np.array([.325*sg,0,.605])*scale
        # If the 2D wrist is clamped near the bottom frame border on a downward-hanging arm,
        # extend the candidate ray naturally past the frame edge so the arm is cropped cleanly
        # by the camera instead of folding into an unnatural chicken-wing inside the frame.
        sh_2d=project(sh[None,:],C,O,f)[0]
        arm_px_2L=2.*L*f/max(.2,float(np.linalg.norm(sh-C)))
        bottom_cropped=(not(contact and side in contact)
                        and hy>=h*.90 and hy>sh_2d[1]
                        and (hy-sh_2d[1])<.92*arm_px_2L)
        hy_eff=max(hy,sh_2d[1]+.96*arm_px_2L) if bottom_cropped else hy
        v=nrm(ray(g,i,hx,hy_eff))
        dp=np.dot(sh-C,v);r2=np.dot(sh-C,sh-C)-dp*dp
        intersect=4*L*L-r2
        radius=math.sqrt(max(.0001,intersect))
        midpoints=C+np.maximum(.13,np.linspace(dp-radius,dp+radius,19))[:,None]*v
        vec=midpoints-sh;n=nrm(vec);dist=np.minimum(2*L-.002,np.linalg.norm(vec,axis=1))
        midpoints=sh+n*dist[:,None]
        tang=nrm(np.cross(n,np.array([0.,0,1.])))
        w2=nrm(np.cross(n,tang))
        angles=np.linspace(0,2*pi,37,endpoint=False)
        bulge=np.sqrt(np.maximum(1e-6,L*L-(dist/2.)**2))
        e=sh+(n*dist[:,None]*.5)
        elbow=e[:,None]+bulge[:,None,None]*(tang[:,None]*np.cos(angles)[None,:,None]+w2[:,None]*np.sin(angles)[None,:,None])
        wrist=np.broadcast_to(midpoints[:,None],elbow.shape)
        ep,wp=project(elbow,C,O,f),project(wrist,C,O,f)
        if bottom_cropped:
            # Keep horizontal alignment and prevent wrist from lifting above bottom edge,
            # while allowing it to hang naturally below the frame border.
            wy_err=np.maximum(0.,hy-wp[...,1])
            err=np.sum((ep-[ax,ay])**2,axis=-1)*.55+((wp[...,0]-hx)**2+wy_err**2)*2.4+((2*L-dist)[:,None]**2)*180.
        else:
            err=np.sum((ep-[ax,ay])**2,axis=-1)*.65+np.sum((wp-[hx,hy])**2,axis=-1)*3.2
        # Keep the forearm outside the thorax volume even when wrists overlap in the image.
        probe=elbow[:,:,None,:]+(wrist-elbow)[:,:,None,:]*np.array([.12,.31,.50,.69,.88,1.0])[None,None,:,None]
        body=(probe-center)@R
        dx=.245*scale+(.071*scale)-np.abs(body[...,0])
        dy=(.221 if head_center is not None else .182)*scale-np.abs(body[...,1])
        dz=.325*scale+(.061*scale)-np.abs(body[...,2]-.325*scale)
        depth=np.maximum(0,np.minimum(np.minimum(dx,dy),dz))
        err+=np.sum(depth*depth,axis=-1)*(125000 if head_center is not None else 17500)
        if head_center is not None:
            clearance=np.linalg.norm(probe-np.asarray(head_center),axis=-1)
            err+=np.sum(np.maximum(0,.276*scale-clearance)**2,axis=-1)*130000
        reach=(wrist-center)@R
        # Anatomical elbow-hinge guard: natural elbow bends backward (+Y in torso-local frame),
        # never jutting forward (-Y) while forearm folds back; also damp extreme sideways chicken-wing flare.
        sh_loc=np.array([.325*sg,0.,.605])*scale
        el_loc=(elbow-center)@R
        mid_loc=.5*(sh_loc+reach)
        bend_y=el_loc[...,1]-mid_loc[...,1]
        err+=np.maximum(0.,-(bend_y+.035*scale))**2*18000
        below_sh=(reach[...,2]<.50*scale)
        side_flare=np.maximum(0.,el_loc[...,0]*sg-.48*scale)
        err+=np.where(below_sh,side_flare*side_flare*6500,0.)
        prev=prior.get(side)
        if prev is not None:
            err+=(np.sum((elbow-sh-prev[0])**2,axis=-1)*210
                 +np.sum((wrist-sh-prev[1])**2,axis=-1)*95)
        err+=np.maximum(0,reach[...,1]-.07*scale)**2*680
        # Prevent anatomical behind-the-back contortions (wrist behind coronal plane AND tucked behind torso width)
        # while keeping front-of-chest gestures (reach.y<=0) and ipsilateral walk/run backswing (sg*reach.x>=0.20) unaffected.
        err+=np.minimum(np.maximum(0,reach[...,1]-.03*scale),np.maximum(0,.20*scale-sg*reach[...,0]))**2*800000
        if contact and side in contact:
            err+=np.sum((wrist-np.array(contact[side]))**2,axis=-1)*contact_weight
        ranks=np.argpartition(err.ravel(),18)[:18] if intersect>=-.8 else np.argpartition(err.ravel(),12)[:12]
        ei,ej=np.unravel_index(ranks,err.shape)
        uppers.append(elbow[ei,ej]);lowers.append(sh);hands.append(wrist[ei,ej])
        if index==0:rank0=err[ei,ej]
        else:rank1=err[ei,ej]
    best_pair=None;best_num=float('inf')
    for ix in range(len(rank0)):
        for jx in range(len(rank1)):
            val=rank0[ix]+rank1[jx]
            if val>=best_num:continue
            # Keep the two solid forearms apart in depth during crossing gestures.
            a,b=uppers[0][ix],hands[0][ix];c,d=uppers[1][jx],hands[1][jx]
            dist=capsule_score(a,b,c,d)
            val+=max((.167 if head_center is not None else .135)*scale-dist,0)**2*(43000 if head_center is not None else 9200)
            if val<best_num:best_num=val;best_pair=(ix,jx)
    out={};tip={}
    for k,side in enumerate(('R','L')):
        j=best_pair[k];e=uppers[k][j];z=hands[k][j];sh=lowers[k]
        out['upper_arm.'+side]=V(e-sh);out['forearm.'+side]=V(z-e);tip[side]=V(z)
        prior[side]=(e-sh,z-sh)
    return out,tip
def baseline_legs(ori,i,lo,mode='idle',magnitude=1):
    direction=ori@V((0,-1,0))
    side=ori@V((1,0,0))
    out={}
    for sig,n in ((1,'L'),(-1,'R')):
        if mode=='seat':
            base=direction*.355 + side*.075*sig+V((0,0,-.11))
            shin=direction*.05+side*.02*sig+V((0,0,-.50))
        elif mode=='walk':
            cycle=sin((i-lo)*.236+sig*pi*.5)*magnitude
            base=direction*(.205*cycle)+side*.027*sig+V((0,0,-.43))
            shin=direction*(.145*cycle-.035)+side*.012*sig+V((0,0,-.49))
        else:
            base=side*.024*sig+V((0,0,-.43));shin=side*.013*sig+V((0,0,-.50))
        out['thigh.'+n]=base;out['shin.'+n]=shin
    return out
def pose(rig,i,root,ori,head,limbs,last):
    rig.location=root;rig.rotation_quaternion=ori
    rig.keyframe_insert('location',frame=i+1);rig.keyframe_insert('rotation_quaternion',frame=i+1)
    D={'torso':Quaternion(),'head':ori.inverted()@head}
    for name,v in limbs.items():D[name]=V((0,0,-1)).rotation_difference((ori.inverted()@v).normalized())
    for b in rig.pose.bones:
        name=b.name
        rest=b.bone.matrix_local.to_quaternion()
        parent=D[b.parent.name] if b.parent else Quaternion()
        q=rest.inverted()@parent.inverted()@D[name]@rest
        if name in last:q.make_compatible(last[name])
        last[name]=q.copy()
        b.rotation_quaternion=q
        b.keyframe_insert('rotation_quaternion',frame=i+1,group=b.name)
def animated(g,label,color,scale,track,active=None,lean=None,walk=None,seat=None,occluded=None,relax=None,leg_pose=None,arm_pose=None,depth_offset=None,arm_contact=None,grounded_legs=None,avoid_head=True):
    rig=append(label,g,color,scale)
    data=TARGETS[key][track];prior={};last={};handtrace={}
    lo,hi=active if active else (g['lo'],g['hi'])
    for i in range(lo,hi+1):
        row=data[i];x,y,size,body,head,down=row[:6]
        p,r=lean(i) if lean else (3,0)
        look=-optical(g,i)[:,2]
        yaw=math.degrees(math.atan2(look[0],look[1]))
        ori,top=rot(body-yaw,p,r),rot(head-yaw,down,r)
        dep=.43*scale*focal(g,i)/size
        if depth_offset:
            dep+=depth_offset(i)
        headpos=mark(g,i,x,y,dep)
        pelvis=headpos-ori@V((0,0,.65*scale))-top@V((0,0,.215*scale))
        with_seat=seat and seat(i)
        rec,tips=arm_set(g,i,pelvis,ori,scale,[row[6:10],row[10:14]],prior,
                         contact=arm_contact(i) if arm_contact else None,
                         head_center=headpos if avoid_head else None,
                         contact_weight=18000 if arm_contact else 650)
        movement=walk(i) if walk else 0
        weight=relax(i) if relax else 0
        if weight:
            for sg,name in [(-1,'R'),(1,'L')]:
                side=ori@V((sg,0,0))
                fore=ori@V((0,-1,0))
                delta=sin(i*.24+sg*pi*.5)*movement
                u=(side*.073+fore*(delta*.115)+V((0,0,-.350)))
                v=(side*.030+fore*(.053+delta*.095)+V((0,0,-.348)))
                rec['upper_arm.'+name]=rec['upper_arm.'+name].normalized().lerp(u.normalized(),weight).normalized()
                rec['forearm.'+name]=rec['forearm.'+name].normalized().lerp(v.normalized(),weight).normalized()
                origin=pelvis+ori@V((.325*sg*scale,0,.605*scale))
                tips[name]=origin+(rec['upper_arm.'+name]+rec['forearm.'+name])*.36*scale
        if arm_pose:
            rec.update(arm_pose(i,ori))
            for side,sign in (('R',-1),('L',1)):
                shoulder=pelvis+ori@V((.325*sign*scale,0,.605*scale))
                u=rec['upper_arm.'+side].normalized()
                v=rec['forearm.'+side].normalized()
                tips[side]=shoulder+(u+v)*.36*scale
        if grounded_legs:
            rec.update(grounded_legs(i,ori,pelvis,scale))
        elif leg_pose:
            rec.update(leg_pose(i,ori))
        else:
            rec.update(baseline_legs(ori,i,lo,'seat' if with_seat else 'walk' if movement else 'idle',movement))
        pose(rig,i,pelvis,ori,top,rec,last)
        handtrace[i]=(tips,headpos,top,pelvis)
    if (lo,hi)!=(g['lo'],g['hi']) or occluded:
        for i in range(g['lo'],g['hi']+1):
            for child in rig.children:
                if child.type=='MESH':
                    child.hide_render=not(lo<=i<=hi) or bool(occluded and occluded(i))
                    child.keyframe_insert('hide_render',frame=i+1)
    return rig,handtrace
def save(label,details,job):
    job=Path(job).resolve()
    ed=s.sequence_editor_create()
    snd=ed.strips.new_sound(label+' · 原声',str(job/'original.m4a'),1,1)
    snd.sound.pack();snd.sound.filepath='//原声.m4a'
    s.render.use_sequencer=False
    s.render.image_settings.file_format='PNG';s.render.image_settings.compression=12
    s.render.filepath='//';s.frame_set(1)
    doc=bpy.data.texts.new('逐帧对齐与角色说明')
    doc.write(label+'\n源画面帧 0 对应工程帧 1。帧率见工程设置。\n'+details+'\n使用统一十块人偶。近景表演由头部、肩线和前臂末端表示。原声音轨已打包。')
    for a in bpy.context.screen.areas:
        if a.type=='VIEW_3D':
            a.spaces.active.region_3d.view_perspective='CAMERA'
            a.spaces.active.overlay.show_overlays=False
            a.spaces.active.shading.color_type='MATERIAL'
        if a.type=='DOPESHEET_EDITOR':
            region=next((r for r in a.regions if r.type=='WINDOW'),None)
            if region:
                with bpy.context.temp_override(area=a,region=region):
                    if bpy.ops.action.view_all.poll():bpy.ops.action.view_all()
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(job/'工程文件.blend'),compress=True)
    print('STAGE_SAVED',key,flush=True)
