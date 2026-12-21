"""v2. Desktop thread bridge + bounded, resumable local batch controller."""
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import argparse,sys,os,json,time,shutil,subprocess,re,uuid,traceback,datetime,ctypes
import white as w
import run,quality
POOL=Path(os.getenv('LOCALAPPDATA',str(Path.home())))/'baimo5090'/'scheduler-v2'
LIMIT={'make':2,'build':2,'preview':2,'final':1,'review':1,'prepare':2,'gpu':2}
REVIEWS=(*w.REVIEWERS,'final_review')
def get(p):
    return w.read(p) if p.exists() else {}
def emit(x):
    print(json.dumps(x,ensure_ascii=False),flush=True)
def save(p,**data):
    w.write(p,data)
def stamp(j):
    f=j/w.PROJECT
    return w.digest(f) if f.is_file() else ''
def setup():
    for k,b in w.preflight().items():os.environ['WHITE_'+k.upper()]=b
def memory():
    ram=gpu=None
    if os.name=='nt':
        a=(ctypes.c_ulonglong*8)();a[0]=64
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a)):ram=a[2]//1048576
    try:
        gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()[0])
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):pass
    return ram,gpu
@contextmanager
def resource(kind):
    POOL.mkdir(parents=True,exist_ok=True)
    n=LIMIT[kind]
    if kind=='gpu':
        ram,gpu=memory()
        if (ram is not None and ram<4096) or (gpu is not None and gpu<3072):n=0
        elif ram is None or gpu is None or ram<8192 or gpu<10240:n=1
    for i in range(n):
        with w.slot(POOL/f'{kind}{i}.lock') as ok:
            if ok and not (kind=='make' and lease(i).exists()):
                yield True
                return
    yield False
def jobs(root):
    rows=sorted((root/'jobs').glob('*/job.json'),key=lambda p:int(p.parent.name))
    if not rows or len(rows)!=w.read(root/'control.json')['count']:raise ValueError('批次清单不完整')
    return [p.parent for p in rows]
def init(src,work,mode):
    work.mkdir(parents=True,exist_ok=True)
    with w.slot(work/'intake.lock') as ok:
        if not ok:raise RuntimeError('登记中')
        root,items,out=run.stage(src,work)
        config=root/'control.json'
        if config.exists():
            if w.read(config).get('version')!=quality.VERSION:raise ValueError('旧版批次使用原版续跑或另设工作目录')
            if w.read(config)['mode']!=mode:raise ValueError('不能在已登记批次上切换模式')
        else:
            if any((j/w.PROJECT).exists() or (j/'status.json').exists() for j in items):
                raise ValueError('旧生产批次需独立工作路径，禁止混用未验证工程')
            save(config,version=quality.VERSION,started=time.time(),source=str(src.resolve()),output=str(out),count=len(items),mode=mode)
        return root
def parked(j):
    return (j/'STOP').exists() or (j.parents[1]/'STOP').exists()
def phase(j):
    if parked(j):return 'paused'
    if (j/'blocked.json').exists():return 'blocked'
    if (j/'delivered.json').exists():
        rec=get(j/'delivered.json')
        if not w.bound(j) or not w.final_reviewed(j) or not Path(rec['archive']).is_file() or w.digest(Path(rec['archive']))!=rec['sha256'] or rec['sha256']!=w.digest(j/'candidate.zip'):return 'stale'
        return 'delivered'
    if (j/'ticket.json').exists():return 'assigned'
    if not (j/'reference_camera.json').exists() or not (j/'source.json').exists():return 'prepare'
    if (j/'revision_requested.json').exists() or not (j/w.PROJECT).exists() or not (j/'built.json').exists():return 'make'
    sig=stamp(j)
    if get(j/'built.json').get('project')!=sig or not (j/'build.py').is_file() or get(j/'built.json').get('script')!=w.digest(j/'build.py'):return 'make'
    p=j/'preview/project.txt'
    if not (j/w.PREVIEW).exists() or not p.exists() or p.read_text()!=sig:return 'preview'
    if not quality.valid(j):return 'preview'
    for stage in w.REVIEWERS:
        rec=w.result(j,stage)
        if not rec or not rec['passed']:return stage
    if not w.bound(j):return 'final'
    if not w.final_reviewed(j):return 'final_review'
    return 'approved'
def stash(j,names):
    dest=j/'revision-history'/str(time.time_ns());dest.mkdir(parents=True)
    for name in names:
        p=j/name
        if p.exists():p.replace(dest/name)
    return dest
def reject(j,reason):
    hist=stash(j,[f'{s}.json' for s in (*w.REVIEWERS,'final')]+['candidate.zip','binding.json','package_blocked.json','built.json'])
    n=get(j/'round.json').get('number',0)+1
    save(j/'round.json',number=n)
    save(j/'revision_requested.json',evidence_directory=str(hist),reason=reason,round=n)
    if n%4==0:save(j/'blocked.json',error='连续四次返修，先诊断具体原因',stage='make')
def done_build(j,old):
    sig=stamp(j)
    if not sig or sig==old:raise ValueError('未生成新工程')
    if not (j/'build.py').is_file():raise ValueError('缺少可重建脚本')
    w.describe(j)
    save(j/'built.json',project=sig,script=w.digest(j/'build.py'))
    (j/'revision_requested.json').unlink(missing_ok=True)
def retry_deadline(text):
    if not re.search(r'usage limit|rate.limit|quota exceeded|too many requests|额度耗尽',text,re.I):return None
    now=datetime.datetime.now()
    match=re.search(r'try again at (\d{1,2}:\d\d [AP]M)',text,re.I)
    if match:
        d=datetime.datetime.strptime(match[1].upper(),'%I:%M %p')
        t=now.replace(hour=d.hour,minute=d.minute,second=0,microsecond=0)
        if t<=now:t+=datetime.timedelta(days=1)
        return t.timestamp()+60
    return time.time()+1800
def waiting():
    return get(POOL/'quota.json').get('retry_at',0)>time.time()
def ask(j,stage):
    log=j/f'{stage}.agent.log'
    n=log.stat().st_size if log.exists() else 0
    failure=None
    try:w.ask(j,stage)
    except subprocess.CalledProcessError as e:failure=e
    if failure or not (j/(w.PROJECT if stage=='build' else stage+'.json')).exists():
        tail=''
        if log.exists():
            with log.open('rb') as f:
                f.seek(max(n,log.stat().st_size-6144));tail=f.read().decode('utf8','replace')
        when=retry_deadline(tail)
        if when:
            save(POOL/'quota.json',retry_at=when)
            return False
        if failure:raise failure
    return True
def step(j,k):
    opts=SimpleNamespace(workers=1,preview_workers=1,backend='OPTIX')
    if w.digest(j/'incoming'/w.INPUT)!=w.read(j/'job.json')['sha256']:raise ValueError('原片变更')
    if k=='prepare':w.prepare(j);quality.assess(j)
    elif k=='make':
        before=stamp(j)
        if ask(j,'build'):done_build(j,before)
    elif k=='preview':w.preview(j,opts);quality.inspect(j)
    elif k=='final':
        if (j/'candidate.zip').exists():stash(j,['binding.json','candidate.zip','final.json'])
        w.final(j,opts)
        if not w.bound(j):raise RuntimeError('封装未通过，检查 package_blocked.json')
    elif k in REVIEWS:
        stage='final' if k=='final_review' else k
        p=j/f'{stage}.json'
        if p.exists():
            rec=w.result(j,k) if k!='final_review' else w.report(p)
            if rec and rec.get('passed') is False and not rec.get('needs_evidence') and (k!='final_review' or rec.get('archive_sha256')==w.digest(j/'candidate.zip')):
                reject(j,k);return
            stash(j,[p.name])
        before=w.qa_signature(j)
        if not ask(j,stage):return
        if before!=w.qa_signature(j):raise RuntimeError('审核中工程或预览发生变化')
        r=w.report(p) if stage=='final' else w.result(j,k)
        if not r or type(r.get('passed')) is not bool or not r.get('findings') or not r.get('evidence') or (stage=='final' and not w.proof(j,r)):
            raise RuntimeError(f'{stage} 审核记录无效，检查版本、分数、说明和证据后重审该阶段')
        if stage=='final' and (not w.bound(j) or r.get('archive_sha256')!=w.digest(j/'candidate.zip')):raise RuntimeError('正式包已变化')
        if r.get('needs_evidence'):
            raise RuntimeError(f'{stage} 缺证据，排除读取或取证问题后 retry 重审该阶段')
        if not r['passed']:reject(j,k)
def worker(j,expected):
    with w.slot(j/'worker.lock') as ok:
        if not ok:return
        try:
            if phase(j)!=expected:return
            if expected=='make' and w.read(j.parents[1]/'control.json')['mode']!='cli':return
            if expected in REVIEWS or expected=='make':
                if waiting():return
            from contextlib import ExitStack
            with ExitStack() as stack:
                kinds=['review'] if expected in REVIEWS else [expected]
                if expected=='make':kinds.append('build')
                if expected in ('make','preview','final','geometry'):kinds.append('gpu')
                if not all(stack.enter_context(resource(k)) for k in kinds):return
                setup()
                save(j/'status.json',phase=expected,pid=os.getpid(),started=time.time())
                begin=time.monotonic()
                try:step(j,expected)
                finally:save(j/'elapsed.json',seconds=round(get(j/'elapsed.json').get('seconds',0)+time.monotonic()-begin,2))
                save(j/'status.json',phase=phase(j),time=time.time())
        except Exception as e:
            traceback.print_exc()
            if not parked(j):save(j/'blocked.json',stage=expected,error=str(e)[-500:])

def lease(i):
    return POOL/f'artist{i}.json'
def reserve(j):
    POOL.mkdir(exist_ok=True,parents=True)
    with w.slot(POOL/'assign.lock') as ok:
        if not ok or waiting():return
        with w.slot(j/'worker.lock') as owned:
            if not owned or phase(j)!='make':return
            for i in range(LIMIT['make']):
                if lease(i).exists():continue
                with w.slot(POOL/f'make{i}.lock') as free:
                    if not free:continue
                    token=uuid.uuid4().hex
                    entry=dict(id=j.name,slot=i,ticket=token,job=str(j),before=stamp(j),created=time.time())
                    w.write(j/'ticket.json',entry)
                    w.write(lease(i),entry)
                    save(j/'status.json',phase='assigned',time=time.time())
                    return entry
def ticket(j,token):
    t=w.read(j/'ticket.json')
    if not token or t['ticket']!=token or t!=get(lease(t['slot'])):raise RuntimeError('派工编号不匹配')
    return t
def bridge(j,cmd,a):
    with w.slot(j/'worker.lock') as ok:
        if not ok:raise RuntimeError('当前片正在运行')
        if cmd=='repair':
            if (j/'delivered.json').exists() or (j/'ticket.json').exists():raise RuntimeError('已发布或在制，请使用独立版本或向原制作对话补充说明')
            if not a.reason:raise ValueError('缺少返修意见')
            reject(j,a.reason)
            return
        if cmd=='retry':
            if (j/'blocked.json').exists():stash(j,['blocked.json','package_blocked.json'])
            return
        if cmd=='archived':
            if not get(j.parents[1]/'complete.json') or not a.thread or get(j/'thread.json').get('thread')!=a.thread:raise ValueError('未交付或对话不符')
            save(j/'thread.json',thread=a.thread,archived=True);return
        t=ticket(j,a.ticket)
        ref=get(j/'thread.json')
        if cmd=='bind':
            if not a.thread or (ref and ref['thread']!=a.thread):raise ValueError('不可替换已绑定的制作对话')
            if any(get(x/'thread.json').get('thread')==a.thread for x in jobs(j.parents[1]) if x!=j):raise ValueError('对话已用于其他片')
            save(j/'thread.json',thread=a.thread,archived=False);return
        if cmd in ('build','submit'):
            if parked(j):raise InterruptedError(j)
            setup()
            if not (j/'build.py').is_file():raise FileNotFoundError('build.py')
            if cmd=='build':
                with resource('build') as b,resource('gpu') as g:
                    if not b or not g:raise RuntimeError('BUSY: 资源繁忙，请稍后重试')
                    w.command([os.environ['WHITE_BLENDER'],'-b','--factory-startup','--disable-autoexec','--python-exit-code','1','-P',j/'build.py','--',j],cwd=j)
                    if not stamp(j) or stamp(j)==t['before']:raise ValueError('未重建工程')
                    save(j/'receipt.json',ticket=a.ticket,project=stamp(j),script=w.digest(j/'build.py'))
                    return
            if not ref or ref['thread']!=a.thread:raise ValueError('制作对话未绑定')
            if get(j/'receipt.json')!=dict(ticket=a.ticket,project=stamp(j),script=w.digest(j/'build.py')):raise ValueError('请先通过 build 生成对应工程')
            done_build(j,t['before'])
        elif cmd=='release':
            save(j/'blocked.json',stage='make',error=a.reason or '派工中断，先核实原对话')
        else:raise ValueError(cmd)
        with w.slot(POOL/'assign.lock') as held:
            if not held:raise RuntimeError('派工繁忙，重试')
            ticket(j,a.ticket)
            (j/'ticket.json').unlink()
            lease(t['slot']).unlink()
        save(j/'status.json',phase=phase(j),time=time.time())

def safe_phase(j):
    try:return phase(j)
    except Exception as e:
        save(j/'blocked.json',stage='inspect',error=str(e)[-400:])
        return 'blocked'
def summary(root):
    result=[]
    for j in jobs(root):
        st=get(j/'status.json')
        with w.slot(j/'worker.lock') as free:
            try:k=phase(j) if free else st.get('phase','running')
            except Exception as e:k='invalid: '+str(e)[:100]
        result.append(dict(id=j.name,name=w.read(j/'job.json')['original_name'],phase=k,round=get(j/'round.json').get('number',0),
          thread=get(j/'thread.json'),ticket=get(j/'ticket.json').get('ticket'),error=get(j/'blocked.json').get('error'),
          preview=sum(1 for _ in j.glob('preview/shot*/[0-9]*[0-9].png')),final=sum(1 for _ in j.glob('final/shot*/[0-9]*[0-9].png')),
          total=get(j/'source.json').get('num_frames')))
    return dict(jobs=result,statistics=get(root/'statistics.json'),quota_retry_at=get(POOL/'quota.json').get('retry_at') if waiting() else None,complete=get(root/'complete.json'))
def finish(root,items):
    out=Path(w.read(root/'control.json')['output'])
    with w.slot(POOL/'export.lock') as held:
        if not held:return False
        for j in items:
            if parked(j) or not w.bound(j):raise RuntimeError('终检失效')
            r=w.read(j/'final.json')
            if r['passed'] is not True or not w.proof(j,r) or r['archive_sha256']!=w.digest(j/'candidate.zip'):raise ValueError('终检不符')
        w.publish(root,items[0],w.read(items[0]/'job.json'))
        run.export(items,out)
        bundle=quality.aggregate(root,items,out)
        w.write(root/'statistics.json',quality.stats(root,items,{j:'delivered' for j in items}))
        save(root/'complete.json',output=str(out),count=len(items),time=time.time(),**bundle)
        return True
def eligible(items,phases):
    if phases[items[0]] not in ('approved','delivered'):
        return items[:1]
    return sorted(items,key=lambda j:(not (j/'revision_requested.json').exists(),j.name))
def claim(root):
    if w.read(root/'control.json')['mode']!='desktop':raise ValueError('非桌面模式')
    items=jobs(root)
    phases={}
    for x in items:
        with w.slot(x/'worker.lock') as free:
            phases[x]=safe_phase(x) if free else 'running'
    for j in eligible(items,phases):
        if phases[j]!='make':continue
        t=reserve(j)
        if t:
            ref=get(j/'thread.json')
            token=t['ticket']
            script=Path(__file__).resolve()
            text=(f'仅制作白模 {root.name}/{j.name}，派工号 {token}。工作目录 {j}。你的角色仅为制作，禁止调用总控、其他代理、审核或发布。'
                  f'读取 {w.ROOT}/prompts/rules.md 和 {w.ROOT}/prompts/build.md，脚本根目录 {w.ROOT}。阅读本片 revision_requested.json（如有）指向的拒绝证据。'
                  f'仅写本片 build.py 和局部检查文件。统一由以下命令运行建模脚本并保存工程，不直接运行 Blender。\\n'
                  f'& "{sys.executable}" "{script}" build "{root}" --id {j.name} --ticket {token}\\n'
                  '资源忙时等待重试。成功后汇报派工号、片号、已修帧段、推测项及结果，然后停止，由总控提交。').replace('\\n','\n')
            return dict(**t,thread=ref.get('thread'),title=f'白模 {root.name[:6]} · {j.name}',prompt=text)
    return {}
def launch(j,k):
    with (j/'controller.log').open('ab') as log:
        return subprocess.Popen([sys.executable,'-u',__file__,'worker',str(j.parents[1]),'--id',j.name,'--stage',k],stdout=log,stderr=subprocess.STDOUT)
def pump(root,once):
    items=jobs(root);desktop=w.read(root/'control.json')['mode']=='desktop'
    active={}
    with w.slot(root/'batch.lock') as held:
        if not held:raise RuntimeError('批次已有总控')
        while True:
            for j,p in list(active.items()):
                code=p.poll()
                if code is None:continue
                if code and not parked(j):save(j/'blocked.json',stage='worker',error=f'进程退出 {code}')
                del active[j]
            phases={}
            for j in items:
                with w.slot(j/'worker.lock') as free:
                    phases[j]=safe_phase(j) if free and j not in active else 'running'
            stats=quality.stats(root,items,phases)
            w.write(root/'statistics.json',stats)
            for i in range(0,len(items),5):
                group=items[i:i+5]
                if all(phases[j] in ('approved','delivered') for j in group):
                    w.write(root/f'qa-{i+1:03}-{i+len(group):03}.json',stats['items'][i:i+5])
            if all(k in ('approved','delivered') for k in phases.values()):
                if finish(root,items):return
            counts={}
            for j in eligible(items,phases):
                k=phases[j]
                if k not in ('prepare','make','preview','final',*REVIEWS):continue
                if k=='make' and desktop:continue
                if (k in REVIEWS or k=='make') and waiting():continue
                kind='review' if k in REVIEWS else k
                if counts.get(kind,0)>=LIMIT[kind] or len(active)>=5:continue
                counts[kind]=counts.get(kind,0)+1
                active[j]=launch(j,k)
            if once:
                for p in active.values():p.wait()
                return
            if not active:
                if waiting() and any(phases[x] in REVIEWS or (phases[x]=='make' and not desktop) for x in eligible(items,phases)):
                    time.sleep(30);continue
                return
            time.sleep(8)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices='init status pump claim bind build submit release retry repair archived worker cleanup'.split())
    p.add_argument('path',type=Path)
    p.add_argument('--work',type=Path,default=Path.cwd()/'白模工作_v22')
    p.add_argument('--mode',choices=('desktop','cli'),default='desktop')
    for key in ['id','thread','stage','reason','ticket']:p.add_argument('--'+key)
    p.add_argument('--confirm-cleanup',action='store_true')
    p.add_argument('--once',action='store_true')
    a=p.parse_args();cmd=a.command;root=a.path.resolve()
    POOL.mkdir(parents=True,exist_ok=True)
    if cmd=='init':emit(str(init(root,a.work,a.mode)));return
    items={j.name:j for j in jobs(root)}
    if get(root/'control.json').get('version')!=quality.VERSION:raise ValueError('请用对应版本续跑或查询')
    if cmd=='cleanup':
        with w.slot(root/'batch.lock') as held:
            if not held:raise RuntimeError('批次运行中')
            emit(quality.cleanup(root,list(items.values()),a.confirm_cleanup))
    elif cmd=='status':emit(summary(root))
    elif cmd=='pump':pump(root,a.once)
    elif cmd=='claim':emit(claim(root))
    else:
        j=items[a.id]
        if cmd=='worker':worker(j,a.stage)
        else:bridge(j,cmd,a)
if __name__=='__main__':main()

