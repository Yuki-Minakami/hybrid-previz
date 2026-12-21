"""Checks for a versioned white-model batch. Only independent reviewers may approve."""
import os,json,zipfile,tempfile,shutil,math,time,re
from pathlib import Path
import white as w
from PIL import Image,ImageDraw
VERSION='2.2'
OFFSET_TRIGGER=0.05
scan=Path(__file__).resolve().parent/'bin/inspect_scene.py'
def enabled(j):
    cfg=j.parents[1]/'control.json'
    if not cfg.exists():return False
    if w.read(cfg).get('version')!=VERSION:raise ValueError('旧批次须沿用原版脚本')
    return True
def assess(j):
    src=w.read(j/'source.json')
    scores=w.read(j/'reference_camera.json').get('inlier_fraction',[])
    poor=sum(float(x or 0)<.5 for x in scores)/max(1,len(scores))
    cuts=len(src.get('starts',[0]))
    w.write(j/'difficulty.json',dict(shots_estimate=cuts,weak_tracking=poor,
        samples=5 if cuts>=5 or poor>.2 or src['num_frames']>900 else 3))
def blender(j,project,out):
    w.command([os.environ['WHITE_BLENDER'],'-b','--factory-startup','--disable-autoexec',project,
        '--python-exit-code','1','-P',scan,'--',out],cwd=j)
def reopen(j,archive):
    with tempfile.TemporaryDirectory(dir=j) as tmp,zipfile.ZipFile(archive) as z:
        member,=[x for x in z.namelist() if x.lower().endswith('.blend')]
        f=Path(tmp)/'check.blend'
        with z.open(member) as src,f.open('wb') as dest:shutil.copyfileobj(src,dest)
        if w.digest(f)!=w.digest(j/w.PROJECT):raise ValueError('包内工程不一致')
        out=f.with_name('reopened.json')
        blender(j,f,out)
        info=w.read(out)
        assert info['frames']==w.read(j/'source.json')['num_frames']
        w.write(j/'reopen.json',dict(**info,archive=w.digest(archive)))
def key(j):
    prompts=Path(__file__).resolve().parent/'prompts'
    return dict(**w.qa_signature(j),source=w.digest(j/'source.json'),checker=w.digest(scan),
                policy=w.digest(Path(__file__)),version=VERSION,
                prompts={p.name:w.digest(p) for p in sorted(prompts.glob('*.md'))})
def focus_image(j,folder,starts,n,frame):
    """A ready-to-use source/render contact sheet centered on a measured target."""
    lo=max(x for x in starts if x<=frame)
    end=next((x for x in starts if x>frame),n)
    first,last=max(lo,frame-1),min(end-1,frame+1)
    for i in range(first,last+1):
        preview=next((j/'preview').glob(f'shot*/{i:04}.png'))
        with Image.open(preview) as model,Image.open(j/'frames'/f'{i:04}.jpg') as original:
            if i==first:
                width,height=model.size
                sheet=Image.new('RGB',(width*(last-first+1),height*2+20))
            x=(i-first)*width
            sheet.paste(original.convert('RGB').resize((width,height)),(x,0))
            sheet.paste(model.convert('RGB'),(x,height))
            ImageDraw.Draw(sheet).text((x+3,height*2+2),str(i),fill='white')
    dest=folder/f'focus-{frame:05}.jpg'
    sheet.save(dest,quality=95)
    return dict(file=dest.relative_to(j).as_posix(),first=first,last=last,sha256=w.digest(dest))

def inspect(j):
    assess(j)
    sig=key(j)
    raw=j/'scan.tmp.json'
    raw.unlink(missing_ok=True)
    blender(j,j/w.PROJECT,raw)
    report=w.read(raw)
    rows=report['rows']
    n=w.read(j/'source.json')['num_frames']
    assert [x['frame'] for x in rows]==list(range(n)) and key(j)==sig
    groups={}
    for row in rows:
        for name,xy in row['hits'].items():
            groups.setdefault(name,[]).append(row['frame'])
    targets=set()
    ends=report['starts'][1:]+[n]
    for lo,end in zip(report['starts'],ends):
        count=w.read(j/'difficulty.json')['samples']
        targets.update(round(lo+(end-lo-1)*k/(count-1)) for k in range(count))
    issues={}
    for k,(name,frames) in enumerate(groups.items(),1):
        spans=[]
        for i in frames:
            if spans and spans[-1][1]+1==i:spans[-1][1]=i
            else:spans.append([i,i])
        issues[str(k)]=dict(name=name,spans=spans)
    folder=j/'audit'/str(time.time_ns())
    folder.mkdir(parents=True)
    raw.replace(folder/'frames.json')
    focus={str(i):focus_image(j,folder,report['starts'],n,i) for i in sorted(targets)}
    w.write(folder/'index.json',dict(issues=issues,targets=sorted(targets),starts=report['starts'],frames=n,focus=focus))
    # Preserve original preview for comparing repaired intervals.
    shutil.copyfile(j/w.PREVIEW,folder/'preview.mp4')
    previous=sorted(p for p in folder.parent.glob('*/preview.mp4') if p.parent<folder)
    show={g['spans'][0][0] for g in issues.values()}|targets
    if previous:
        old=w.read(previous[-1].parent/'index.json')
        show.update(g['spans'][0][0] for g in old['issues'].values())
    for i in sorted(show):
        src=next((j/'preview').glob(f'shot*/{i:04}.png'))
        with Image.open(src) as im:pic=im.convert('RGB')
        d=ImageDraw.Draw(pic)
        for ident,g in issues.items():
            xy=rows[i]['hits'].get(g['name'])
            if xy:
                x,y=xy[0]*pic.width,xy[1]*pic.height
                d.ellipse((x-6,y-6,x+6,y+6),outline='red',width=2)
                d.text((x+6,y),ident,fill='yellow',stroke_width=1,stroke_fill='black')
        pic.save(folder/f'{i:05}.jpg',quality=93)
    if previous:
        import cv2
        cap=cv2.VideoCapture(str(previous[-1]))
        for i in sorted(show):
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,img=cap.read()
            if not ok:raise RuntimeError('返修前预览无法解码')
            before=Image.fromarray(img[img.shape[0]//2:,:,::-1])
            with Image.open(folder/f'{i:05}.jpg') as after:
                pair=Image.new('RGB',(after.width*2,after.height))
                pair.paste(before.resize(after.size));pair.paste(after,(after.width,0))
                pair.save(folder/f'compare-{i:05}.jpg',quality=92)
        cap.release()
    w.write(j/'audit.json',dict(**sig,folder=folder.relative_to(j).as_posix(),
        frames=w.digest(folder/'frames.json'),index=w.digest(folder/'index.json')))
def valid(j):
    if not (j/'audit.json').exists():return False
    a=w.read(j/'audit.json')
    d=j/a['folder']
    return all(a.get(k)==v for k,v in key(j).items()) and all((d/f).is_file() and w.digest(d/f)==a[k] for f,k in [('frames.json','frames'),('index.json','index')])
def covers(data,images,idx,frame):
    """Exceptions require the actual paired image tied to the current audit."""
    focus=idx['focus'][str(frame)]
    return (data.get('playback_ok') is True and focus['first']<=frame<=focus['last']
            and any(all(e.get(k)==v for k,v in focus.items()) for e in images))

def documented(data,field,frame,actor,images,idx):
    notes=data.get(field)
    row=notes.get(str(frame)) if isinstance(notes,dict) else None
    reason=row.get(actor) if isinstance(row,dict) else None
    return isinstance(reason,str) and len(reason.strip())>=8 and covers(data,images,idx,frame)

def review(j,stage,data):
    # A valid negative report remains a rejection. Never convert it into a pass.
    if data.get('passed') is False:return True
    if data.get('passed') is not True or stage not in w.REVIEWERS:return False
    if data.get('playback_ok',True) is not True:return False
    if not w.proof(j,data):return False
    if not valid(j) or data.get('audit_sha256')!=w.digest(j/'audit.json'):return False
    d=j/w.read(j/'audit.json')['folder']
    idx=w.read(d/'index.json')
    images=[e for e in data['evidence'] if Path(e['file']).suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
    if stage=='geometry':
        notes=data.get('resolutions',{})
        if not isinstance(notes,dict) or set(notes)!=set(idx['issues']):return False
        if not any(e.get('sha256')==w.digest(d/'frames.json') and e.get('first')==0 and e.get('last')==idx['frames']-1 for e in data.get('evidence',[])):return False
        for ident,note in notes.items():
            if not isinstance(note,dict) or note.get('kind') not in ('contact','occluded','false_positive','intentional_motion','minor_overlap'):return False
            if not isinstance(note.get('reason'),str) or len(note['reason'].strip())<8:return False
            if note['kind']=='minor_overlap':
                if data.get('playback_ok') is not True:return False
                for first,last in idx['issues'][ident]['spans']:
                    if not any(first<=e['last'] and e['first']<=last and
                               not any(e['first']<cut<=e['last'] for cut in idx['starts']) for e in images):return False
    if stage in ('lead','visual'):
        if any(not any(lo<=e['first']<=e['last']<end for e in images) for lo,end in zip(idx['starts'],idx['starts'][1:]+[idx['frames']])):return False
    if stage=='lead':
        scores=data.get('scores',{})
        if not isinstance(scores,dict) or not isinstance(data.get('anchors'),dict):return False
        min_score=80 if data.get('crowd_shot_waiver') is True else 90
        if not all(type(scores.get(k))==int and min_score<=scores[k]<=100 for k in ('motion','framing','camera','physics')):return False
        rows=w.read(d/'frames.json')['rows']
        for i in idx['targets']:
            points=data.get('anchors',{}).get(str(i))
            actors=rows[i]['actors']
            if not isinstance(points,dict) or set(points)!=set(actors):return False
            for actor,coords in actors.items():
                refs=points[actor]
                visible=sum(0<=x<=1 and 0<=y<=1 for x,y in coords.values())
                if isinstance(refs,str):
                    if not refs.startswith('遮挡或出画：') or len(refs.strip())<12:return False
                    if refs.startswith('遮挡或出画：局部可见'):return False
                    if visible and not covers(data,images,idx,i):return False
                    continue
                if not isinstance(refs,dict) or not refs:return False
                if len(refs)<min(3,visible) and not documented(data,'visibility_notes',i,actor,images,idx):return False
                for name,xy in refs.items():
                    if name not in coords or not isinstance(xy,list) or len(xy)!=2 or not all(type(v) in (float,int) and 0<=v<=1 for v in xy):return False
                    distance=math.dist(xy,coords[name])
                    if not math.isfinite(distance):return False
                    if distance>OFFSET_TRIGGER+1e-12 and not documented(data,'anchor_notes',i,actor,images,idx):return False
    return True


def final_ok(j):
    if not enabled(j):return True
    p=j/'reopen.json'
    return p.is_file() and w.read(p)['archive']==w.digest(j/'candidate.zip') and valid(j)
def aggregate(root,items,out):
    files={Path(w.read(j/'delivered.json')['archive']).name:w.read(j/'delivered.json')['sha256'] for j in items}
    assert len(files)==len(items)
    dest=out/'全部项目总包.zip'
    def verify(file):
        with zipfile.ZipFile(file) as z:
            assert sorted(z.namelist())==sorted(files)
            for name,h in files.items():
                with z.open(name) as src:
                    v=w.sha256()
                    for chunk in iter(lambda:src.read(1024**2),b''):v.update(chunk)
                if v.hexdigest()!=h or w.digest(out/name)!=h:raise ValueError(name)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=out) as td:
            f=Path(td)/dest.name
            with zipfile.ZipFile(f,'w',allowZip64=True) as z:
                for name in files:z.write(out/name,name)
            verify(f)
            if dest.exists():raise FileExistsError(dest)
            f.rename(dest)
    verify(dest)
    return dict(bundle=str(dest),sha256=w.digest(dest),size=dest.stat().st_size)
def stats(root,items,phases):
    from collections import Counter
    lines=[]
    for j in items:
        def get(name):
            p=j/(name+'.json')
            return w.read(p) if p.exists() else {}
        lines.append(dict(id=j.name,phase=phases[j],rounds=get('round').get('number',0),
            scores=get('lead').get('scores'),difficulty=get('difficulty'),seconds=get('elapsed').get('seconds',0),
            reasons=[w.read(x).get('findings') for x in j.glob('revision-history/*/*.json') if x.stem in (*w.REVIEWERS,'final') and w.read(x).get('passed') is False]))
    start=w.read(root/'control.json').get('started',time.time())
    tokens=[]
    for j in items:
        for log in j.glob('*.agent.log'):
            tokens.extend(int(x.replace(',','')) for x in re.findall(r'(?im)^tokens used\s+([0-9,]+)',log.read_text('utf8',errors='replace')))
    return dict(counts=dict(Counter(phases.values())),elapsed_seconds=round(time.time()-start,1),
        cli_reported_tokens=sum(tokens) if tokens else None,quota_percent=None,items=lines)
def cleanup(root,items,confirm):
    done=w.read(root/'complete.json')
    out=Path(done['output'])
    if w.digest(out/'全部项目总包.zip')!=done['sha256']:raise ValueError('总包发生变化')
    for j in items:
        rec=w.read(j/'delivered.json')
        if not w.bound(j) or w.digest(out/Path(rec['archive']).name)!=rec['sha256']:raise ValueError('交付失效')
    files=[]
    for j in items:
        evidence={ (j/e['file']).resolve() for role in (*w.REVIEWERS,'final') for e in w.read(j/(role+'.json'))['evidence'] }
        for p in j.glob('final/shot*/*.png'):
            if not p.resolve().is_relative_to(root.resolve()) or p.resolve()!=p or p.resolve() in evidence:continue
            if re.fullmatch(r'shot[0-9]+',p.parent.name) and p.stem.isdecimal():files.append(p)
    result=dict(files=len(files),bytes=sum(x.stat().st_size for x in files),confirmed=confirm)
    if confirm:
        for f in files:f.unlink()
    return result
