"""Inbox-to-delivery coordinator and Windows render worker."""
import argparse
import quality
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

if not __debug__:raise RuntimeError('Do not disable checks')
os.environ['PYTHONUTF8']='1'
ROOT=Path(__file__).resolve().parent
TOOLS=ROOT/'work'/'next_batch'
sys.path.insert(0,str(TOOLS))
REVIEWERS=('visual','geometry','lead')
INPUT='01_original.mp4'
PROJECT='工程文件.blend'
PREVIEW='preview/完整上下对比_低画质.mp4'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write(path,obj):
    temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)

def digest(path):
    with path.open('rb') as f:
        h=sha256()
        for block in iter(lambda:f.read(1024**2),b''): h.update(block)
        return h.hexdigest()

@contextmanager
def slot(path):
    """Use a kernel lock released by process exit, including a crashed worker."""
    with path.open('a+b') as f:
        if f.tell()==0:
            f.write(b'\0'); f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                yield False
                return
        else:
            import fcntl
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
        yield True

def command(args,**kw):
    return subprocess.run([str(a) for a in args],check=True,**kw)

def local_paths():
    config=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'baimo5090'/'tools-v2.json'
    if not config.is_file():return
    values=read(config)
    for key in ('WHITE_CODEX','WHITE_BLENDER','WHITE_FFMPEG','WHITE_FFPROBE','WHITE_AGENT_PYTHON'):
        if key in os.environ or key not in values:continue
        value=values[key]
        if isinstance(value,str) and Path(value).is_absolute() and Path(value).is_file():
            os.environ[key]=value

def binary(env,default):
    value=os.environ.get(env,default)
    found=shutil.which(value) or (value if Path(value).is_file() else None)
    if found is None and env=='WHITE_BLENDER' and os.name=='nt' and env not in os.environ:
        base=Path(os.environ.get('ProgramFiles',r'C:\Program Files'))/'Blender Foundation'
        found=next(iter(sorted(base.glob('Blender */blender.exe'),reverse=True)),None)
    if not found and os.name=='nt' and env not in os.environ:
        if env=='WHITE_BLENDER':
            found=next(iter(sorted((Path(os.environ['LOCALAPPDATA'])/'Programs/Blender Foundation').glob('Blender */blender.exe'),reverse=True)),None)
    if found is None:raise RuntimeError(f'Missing {env}. Set {env}, configure baimo5090/tools-v2.json or add {default} to PATH.')
    return str(found)

def blender(job,*extra):
    return [binary('WHITE_BLENDER','blender'),'-b','--disable-autoexec',job/PROJECT,'-t','2','--python-exit-code','1',
            '--python',ROOT/'bin/render_blender.py','--',*extra]

def describe(job):
    from fractions import Fraction
    source=read(job/'source.json')
    info=command(blender(job,job/'preview',0,0,'--describe'),capture_output=True,text=True,encoding='utf-8',errors='replace')
    output=next((line.split(' ',1)[1] for line in info.stdout.splitlines() if line.startswith('WHITE_PROJECT ')),None)
    if output is None:raise RuntimeError('Blender did not emit project metadata.')
    result=json.loads(output)
    assert result['frames']==source['num_frames'],result
    assert result['resolution']==[source['width'],source['height']],result
    assert abs(result['fps']-float(Fraction(source['fps'])))<.001,result
    assert not any(result[k] for k in ('external_images','external_sounds','libraries')),result
    spans=[]
    for (first,name),(last,_) in zip(result['markers'],result['markers'][1:]+[[result['frames']+1,'']]):
        spans.append({'start':first-1,'end':last-2,'name':name})
    write(job/'shots.json',spans)
    return spans

def prepare(job):
    src=job/'incoming'/INPUT
    if not (job/'source.json').exists():
        command([sys.executable,TOOLS/'prepare_sources.py','--source-dir',job/'incoming','--work-dir',job/'prepared',
                 '--workers',1,'01'])
        ref=job/'prepared'/'01'
        for path in ref.iterdir():
            if path.name=='source.json':continue
            dest=job/path.name
            if dest.is_dir():
                for frame in path.iterdir(): frame.replace(dest/frame.name)
                path.rmdir()
            else: path.replace(dest)
        ref.joinpath('source.json').replace(job/'source.json')
    meta=read(job/'source.json')
    if meta['source']!=str(src):
        meta['source']=str(src); write(job/'source.json',meta)
    if not (job/'reference_camera.json').exists():
        command([sys.executable,TOOLS/'track_reference_camera.py',job.parent,job.name])

def ingest(root):
    inbox=root/'inbox'
    jobs=root/'jobs'
    inbox.mkdir(exist_ok=True); jobs.mkdir(exist_ok=True)
    with slot(root/'intake.lock') as owned:
        if not owned: return
        sources=[(path,None,None) for path in inbox.glob('*.mp4')]
        for batch in inbox.iterdir():
            if not batch.is_dir() or not (batch/'batch.json').is_file():continue
            expected=read(batch/'batch.json')['expected']
            movies=sorted(batch.glob('*.mp4'))
            if not isinstance(expected,int) or expected<1 or len(movies)!=expected:continue
            sources.extend((path,batch.name,expected) for path in movies)
        for source,group,expected in sorted(sources,key=lambda row:(row[0].stat().st_mtime,row[0].name)):
            stat=source.stat()
            if time.time()-stat.st_mtime<8: continue
            stamp=digest(source)
            after=source.stat()
            if (after.st_size,after.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):continue
            name=(re.sub(r'[^\w.-]+','_',source.stem)[:56].strip(' .') or 'clip')
            key=jobs/f'{name}-{stamp[:10]}'
            if (key/'job.json').exists():continue
            dest=key/'incoming'
            dest.mkdir(parents=True,exist_ok=True)
            staged=dest/'upload.tmp'
            shutil.copyfile(source,staged)
            if digest(staged)!=stamp:continue
            staged.replace(dest/INPUT)
            write(key/'job.json',{'name':name,'sha256':stamp,'original_name':source.name,'group':group,'expected':expected})

def current_files(job,quality):
    return job/quality

def render(job,quality,workers,backend,spans=None,maxframes=None):
    spans=spans or describe(job)
    n=spans[-1]['end']+1
    root=current_files(job,quality)
    root.mkdir(exist_ok=True)
    profile=f'{digest(job/PROJECT)} {backend}' if quality=='final' else digest(job/PROJECT)
    marker=root/'project.txt'
    if (marker.exists() and marker.read_text()!=profile) or (not marker.exists() and any(root.iterdir())):
        root.replace(job/f'{quality}-previous-{time.time_ns()}')
        root.mkdir(exist_ok=True)
    marker.write_text(profile)
    from PIL import Image
    def intact(f):
        if not f.is_file():return False
        try:
            with Image.open(f) as im:
                if im.format!='PNG':raise ValueError('PNG')
                im.verify()
            return True
        except (OSError,ValueError,SyntaxError):
            f.replace(f.with_suffix(f'.bad-{time.time_ns()}'))
            return False
    chunks=[]
    for index,shot in enumerate(spans):
        first,last=shot['start'],shot['end']
        if maxframes is not None: last=min(last,maxframes-1)
        # Small chunks keep multiple devices busy while limiting the cost of a retry.
        for a in range(first,last+1,24):
            b=min(a+23,last)
            q=root/f'shot{index}'
            if not all([intact(q/f'{i:04}.png') for i in range(a,b+1)]):
                chunks.append((a,b))
    def run(chunk):
        if (job/'STOP').exists() or (job.parents[1]/'STOP').exists():raise InterruptedError(job)
        a,b=chunk
        with (root/f'{a:04}-{b:04}.log').open('a',encoding='utf-8') as f:
            command(blender(job,root,a,b,'--backend',backend,*(['--preview'] if quality=='preview' else [])),
                    stdout=f,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run,chunks))
    return n

def qa_signature(job):
    return {'project_sha256':digest(job/PROJECT),'preview_sha256':digest(job/PREVIEW)}

def proof(job,data):
    if not data.get('passed'):return True
    if data.get('needs_evidence') or data.get('playback_ok',True) is not True:return False
    entries=data.get('evidence')
    if not isinstance(entries,list) or not entries:return False
    if not any(isinstance(e,dict) and str(e.get('file','')).lower().endswith(('.jpg','.png','.webp','.jpeg')) for e in entries):return False
    n=read(job/'source.json')['num_frames']
    ranges={}
    for entry in entries:
        if not isinstance(entry,dict) or not isinstance(entry.get('file'),str) or Path(entry['file']).anchor:return False
        f=(job/entry.get('file','')).resolve()
        if not f.is_relative_to(job.resolve()) or not f.is_file() or not f.stat().st_size:return False
        if f.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.mp4','.csv','.json'):return False
        if not all(type(entry.get(k)) is int for k in ('first','last')):return False
        if not 0<=entry.get('first',-1)<=entry.get('last',-1)<n:return False
        interval=(entry['first'],entry['last'])
        if ranges.setdefault(f,interval)!=interval:return False
        if digest(f)!=entry.get('sha256'):return False
        if quality.enabled(job) and f.suffix.lower() in ('.png','.jpg','.webp','.jpeg'):
            from PIL import Image
            try:
                with Image.open(f) as image:
                    if min(image.size)<=1:return False
                    image.load()
            except (ValueError,OSError):return False
    return True

def report(path):
    if not path.is_file():return {}
    try:data=read(path)
    except (ValueError,UnicodeError):return {}
    return data if isinstance(data,dict) else {}

def final_reviewed(job):
    data=report(job/'final.json')
    return (data.get('passed') is True and bool(data.get('findings')) and proof(job,data)
            and (job/'candidate.zip').is_file() and data.get('archive_sha256')==digest(job/'candidate.zip'))

def result(job,stage):
    data=report(job/f'{stage}.json')
    if not data:return None
    if any(data.get(k)!=v for k,v in qa_signature(job).items()): return None
    if (job/'audit.json').exists() and data.get('audit_sha256')!=digest(job/'audit.json'):return None
    if not isinstance(data.get('passed'),bool) or not data.get('findings') or not data.get('evidence'):
        return None
    if quality.enabled(job):
        if not quality.review(job,stage,data):return None
    elif not proof(job,data):return None
    return data

def ask(job,stage):
    recipe=(ROOT/'prompts'/f'{stage}.md').read_text(encoding='utf-8')
    ctx=f'工作目录 {ROOT}\n当前任务目录 {job}\n任务阶段 {stage}\n'
    if (job/PREVIEW).exists() and (job/PROJECT).exists():
        ctx+=json.dumps(qa_signature(job),ensure_ascii=False)+'\n'
    if (job/'candidate.zip').exists():
        ctx+=f'candidate_sha256={digest(job/"candidate.zip")}\n'
    if (job/'audit.json').exists():ctx+=f"审核索引 audit.json 的 audit_sha256={digest(job/'audit.json')}\n"
    instruction=ctx+(ROOT/'prompts/rules.md').read_text('utf8')+'\n'+recipe
    codex=binary('WHITE_CODEX','codex')
    agent_python=os.environ.get('WHITE_AGENT_PYTHON',sys.executable)
    child_env=os.environ.copy()
    if os.environ.get('WHITE_CODEX') and 'WindowsApps' not in codex:
        for key in ('CODEX_WINDOWS_REGISTERED_CORE','CODEX_WINDOWS_SANDBOX_PACKAGE_FAMILY','CODEX_APP_RUNTIME_CLI_PATH','CODEX_APP_TOOLS_PIPE_PATH','CODEX_INTERNAL_ORIGINATOR_OVERRIDE'):
            child_env.pop(key,None)
    instruction+=f'\n脚本根目录 {ROOT}，可用 Python {agent_python}，Blender {os.environ["WHITE_BLENDER"]}，FFmpeg {os.environ["WHITE_FFMPEG"]}，FFprobe {os.environ["WHITE_FFPROBE"]}。通过记录至少附一张 PNG 或 JPEG 实际画面证据。'
    with (job/f'{stage}.agent.log').open('a',encoding='utf-8') as log:
        command([codex,'exec','--skip-git-repo-check','--sandbox','workspace-write',
                 '-'],
                cwd=job,env=child_env,input=instruction,text=True,encoding='utf-8',stdout=log,stderr=subprocess.STDOUT)

def preview(job,args):
    render(job,'preview',args.preview_workers,args.backend)
    env={**os.environ,'BLENDER_SOURCE_DIRECTORY':str(job),'BLENDER_SHOT_OUTPUT':str(job)}
    command([sys.executable,TOOLS/'compose_preview.py','01'],env=env)

def preflight():
    local_paths()
    return {key:binary('WHITE_'+key.upper(),value) for key,value in
            [('blender','blender'),('ffmpeg','ffmpeg'),('ffprobe','ffprobe')]}

def final(job,args):
    assert (job/'preview/project.txt').read_text()==digest(job/PROJECT)
    assert all((result(job,s) or {}).get('passed') is True for s in REVIEWERS)
    blocked=job/'package_blocked.json'
    signature={'project_sha256':digest(job/PROJECT),'encoder_sha256':digest(TOOLS/'package_final.py'),
               'ffmpeg':os.environ['WHITE_FFMPEG']}
    if blocked.exists() and read(blocked).get('signature')==signature:
        return
    render(job,'final',args.workers,args.backend)
    from zipfile import ZipFile
    import package_final
    # The legacy package function takes a short key. Only a private job directory is bound here.
    while True:
        with slot(job.parent/'pack.lock') as acquired:
            if acquired:
                package_final.D=job.parent
                try:
                    package_final.package(job.name,'candidate.zip',member_key='01',original_path=job/'incoming'/INPUT)
                except AssertionError as exc:
                    write(blocked,{'signature':signature,'error':str(exc)})
                    raise
                blocked.unlink(missing_ok=True)
                with ZipFile(job.parent/'delivery/candidate.zip') as z:
                    assert z.testzip() is None and len(z.namelist())==4
                candidate=job.parent/'delivery/candidate.zip'
                assert signature['project_sha256']==digest(job/PROJECT)
                write(job/'binding.json',dict(**qa_signature(job),archive_sha256=digest(candidate)))
                if quality.enabled(job):quality.reopen(job,candidate)
                candidate.replace(job/'candidate.zip')
                return
        time.sleep(2)

def revise(job):
    previous=job/'revision-history'; previous.mkdir(exist_ok=True)
    record=previous/str(time.time_ns()); record.mkdir()
    for stage in REVIEWERS:
        path=job/f'{stage}.json'
        if path.exists():shutil.move(path,record/path.name)
    write(job/'revision_requested.json',{'evidence_directory':str(record)})

def advance(root,job,args):
    if (job/'delivered.json').exists():
        rec=read(job/'delivered.json')
        if not bound(job) or not (job/'final.json').exists() or read(job/'final.json').get('passed') is not True or not proof(job,read(job/'final.json')) or not Path(rec['archive']).is_file() or digest(Path(rec['archive']))!=rec['sha256']:raise RuntimeError('Stale delivery')
        return
    with slot(job/'worker.lock') as acquired:
        if not acquired: return
        state=job/'status.json'
        def status(phase):
            write(state,{'phase':phase,'machine':socket.gethostname(),'time':int(time.time())})
        meta=read(job/'job.json')
        assert digest(job/'incoming'/INPUT)==meta['sha256'],'Staged source hash changed'
        if not args.render_only and (not meta.get('imported') or (job/'revision_requested.json').exists()):
            status('references'); prepare(job)
        if not (job/'source.json').exists(): return
        if (job/'candidate.zip').exists() and not bound(job):
            old=job/'revision-history'/str(time.time_ns());old.mkdir(parents=True)
            for file in ['candidate.zip','binding.json','final.json']:
                if (job/file).exists():(job/file).replace(old/file)
        if (job/'revision_requested.json').exists() or not (job/PROJECT).exists():
            if not args.ai or args.render_only:return
            status('build'); before=digest(job/PROJECT) if (job/PROJECT).exists() else None
            ask(job,'build')
            assert (job/PROJECT).exists() and digest(job/PROJECT)!=before,'Build did not deliver a revised editable project'
            (job/'revision_requested.json').unlink(missing_ok=True)
        if not args.render_only and not (job/'candidate.zip').exists():
            status('preview')
            p=job/'preview'/'project.txt'
            if not (job/PREVIEW).exists() or not p.is_file() or p.read_text()!=digest(job/PROJECT):
                preview(job,args)
            for name in REVIEWERS:
                status(name)
                if result(job,name) is None:
                    if not args.ai:return
                    ask(job,name)
                current=result(job,name)
                assert current is not None,f'Missing valid {name} review'
                if not current['passed']:
                    revise(job)
                    print('REVISION_QUEUED',job.name,name,flush=True)
                    return
        if not (job/PREVIEW).exists() or not all((result(job,s) or {}).get('passed') is True for s in REVIEWERS):
            return
        if not (job/'candidate.zip').exists():
            if args.remote_final: return
            status('render_final'); final(job,args)
        if not args.ai or args.render_only or not (job/'candidate.zip').exists():return
        if not bound(job):raise RuntimeError('Stale candidate; create a new revision')
        status('final_review')
        if (job/'final.json').exists() and not proof(job,read(job/'final.json')):
            (job/'final.json').replace(job/f'expired-final-{time.time_ns()}.json')
        if not (job/'final.json').exists():
            ask(job,'final')
        check=read(job/'final.json')
        if not proof(job,check):raise ValueError('Missing final evidence')
        if (check.get('archive_sha256')!=digest(job/'candidate.zip') or not check.get('evidence')
                or not isinstance(check.get('passed'),bool) or not check.get('findings')):
            raise ValueError('Final review is missing evidence or references a different ZIP')
        if check.get('passed') is not True:
            historic=job/'revision-history'/str(time.time_ns())
            historic.mkdir(parents=True)
            for filename in ('candidate.zip','final.json'):
                (job/filename).replace(historic/filename)
            revise(job)
            write(job/'revision_requested.json',{'evidence_directory':str(historic)})
            return
        status('approved_final')
        publish(root,job,meta)

def bound(item):
    if not (item/'binding.json').is_file() or not (item/'candidate.zip').is_file():return False
    if not (item/PROJECT).is_file() or not (item/PREVIEW).is_file():return False
    if digest(item/'incoming'/INPUT)!=read(item/'job.json')['sha256']:return False
    return quality.final_ok(item) and read(item/'binding.json')==dict(**qa_signature(item),archive_sha256=digest(item/'candidate.zip')) and all((result(item,r) or {}).get('passed') is True for r in REVIEWERS)

def publish(root,job,meta):
    with slot(root/'publication.lock') as held:
        if not held:return
        group=meta.get('group')
        targets=[job]
        if group:
            targets=[record.parent for record in (root/'jobs').glob('*/job.json') if read(record).get('group')==group]
            if len(targets)!=meta['expected']:return
        verified=[]
        for item in targets:
            if not (item/'final.json').is_file() or not (item/'candidate.zip').is_file():return
            if not bound(item):return
            check=read(item/'final.json')
            if not proof(item,check) or not check.get('findings'):return
            if check.get('passed') is not True or not check.get('evidence'):return
            if digest(item/'candidate.zip')!=check.get('archive_sha256'):return
            verified.append((item,check['archive_sha256']))
        out=root/'delivery'
        if group:out=out/group
        out.mkdir(parents=True,exist_ok=True)
        staged=[]
        for item,expected in verified:
            dest=out/(read(item/'job.json')['name']+'_白模.zip')
            partial=dest.with_suffix('.tmp')
            if dest.exists():
                if digest(dest)!=expected:raise RuntimeError(f'Published ZIP mismatch: {dest}')
            else:
                shutil.copyfile(item/'candidate.zip',partial)
                assert digest(partial)==expected
            staged.append((item,expected,dest,partial))
        for item,expected,dest,partial in staged:
            if partial.exists():partial.replace(dest)
            write(item/'delivered.json',{'archive':str(dest),'sha256':expected})
            write(item/'status.json',{'phase':'delivered','machine':socket.gethostname(),'time':int(time.time())})
            print('DELIVERED',dest,flush=True)

def benchmark(job,args):
    if not quality.enabled(job):raise ValueError('只对当前版本的已登记任务测速')
    if (job/'STOP').exists() or (job.parents[1]/'STOP').exists():raise InterruptedError('STOP')
    spans=describe(job)
    lo,hi=args.first,args.last
    assert 0<=lo<=hi<=spans[-1]['end']
    from PIL import Image, ImageChops, ImageStat
    results=[]
    baseline=None
    for n in args.levels:
        assert n>=1
        stamp=time.time_ns()
        out=job/'benchmark'/f'{stamp}-{n}'; out.mkdir(parents=True)
        pieces=[(a,min(a+1,hi)) for a in range(lo,hi+1,2)]
        def run(pair):
            a,b=pair
            with (out/f'{a}.log').open('w',encoding='utf-8') as log:
                command(blender(job,out,a,b,'--backend',args.backend),stdout=log,stderr=subprocess.STDOUT)
        start=time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=n) as pool:list(pool.map(run,pieces))
            elapsed=time.monotonic()-start
            count=len(list(out.glob('shot*/*.png')))
            if count!=hi-lo+1:raise RuntimeError('Frame count mismatch')
            frames={f.relative_to(out).as_posix():f for f in out.glob('shot*/*.png')}
            for f in frames.values():
                with Image.open(f) as im: im.verify()
            if baseline is None:
                baseline=frames
            else:
                for name in frames:
                    with Image.open(baseline[name]) as old, Image.open(frames[name]) as trial:
                        delta=ImageChops.difference(old.convert('RGB'),trial.convert('RGB'))
                        if max(ImageStat.Stat(delta).mean)>2.5:
                            raise RuntimeError(f'Frame differs from baseline: {name}')
            row={'workers':n,'frames':count,'seconds':round(elapsed,3),
                 'frames_per_minute':round(60*count/elapsed,2),'frames_path':str(out)}
        except (RuntimeError,subprocess.CalledProcessError) as exc:
            row={'workers':n,'failed':str(exc),'frames_path':str(out)}
        results.append(row)
        print(json.dumps(row),flush=True)
    valid=[row for row in results if 'frames_per_minute' in row]
    fastest=max(valid,key=lambda row:row['frames_per_minute']) if valid else None
    write(job/'benchmark.json',{'backend':args.backend,'results':results,'fastest':fastest})
    if args.apply:
        if not fastest: raise SystemExit('No benchmark level passed')
        write(ROOT/'machine.json',{'backend':args.backend,'workers':fastest['workers']})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'运行区')
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('doctor')
    speed=sub.add_parser('benchmark')
    speed.add_argument('job',type=Path)
    speed.add_argument('--first',type=int,default=0)
    speed.add_argument('--last',type=int,default=23)
    speed.add_argument('--levels',type=int,nargs='+',default=[1,2,4,6,8,10])
    speed.add_argument('--apply',action='store_true')
    speed.add_argument('--backend',choices=('OPTIX','CUDA','CPU'),default='OPTIX')
    a=p.parse_args()
    for name,value in preflight().items():
        os.environ['WHITE_'+name.upper()]=value
    if a.action=='doctor':
        for name,value in preflight().items():
            command([value,'--version' if name=='blender' else '-version'],stdout=subprocess.DEVNULL)
            print(name,value)
        import PIL,cv2,scipy,numpy
        print('Python dependencies OK')
        cli=binary('WHITE_CODEX','codex')
        command([cli,'--version'])
        print('Codex CLI found. Login, quota and OptiX have not been tested.')
        return
    if a.action=='benchmark':
        benchmark(a.job.resolve(),a);return
if __name__=='__main__':
    main()


