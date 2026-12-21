"""One bounded batch. No directory watcher or scheduled task."""
import argparse,os,sys,re,shutil,json,time
from pathlib import Path
from types import SimpleNamespace
import white as w
import quality

def stage(source,work):
    src=source.resolve(strict=True)
    folder=src if src.is_dir() else src.parent
    name=src.name if src.is_dir() else src.stem
    files=[src] if src.is_file() else sorted((p for p in src.iterdir() if p.is_file() and p.suffix.lower()=='.mp4' and not re.search('_(白模|对比|上下对比|原片)$',p.stem)),key=lambda f:[(0,int(x)) if x.isdecimal() else (1,x) for x in re.split(r'(\d+)',f.name.casefold())])
    if not files or any(p.suffix.lower()!='.mp4' for p in files):raise ValueError('需要本地 MP4')
    manifest=[(p.name,w.digest(p)) for p in files]
    if len(set(x[1] for x in manifest))!=len(files):raise ValueError('有重复源文件，先核对文件清单')
    stamp=w.sha256(json.dumps([str(src),manifest],ensure_ascii=False).encode()).hexdigest()[:16]
    root=work.resolve()/stamp
    # Do not even rewrite job.json when someone points a new installation at old work.
    config=root/'control.json'
    if config.exists() and w.read(config).get('version')!=quality.VERSION:
        raise ValueError('请用对应版本续跑或另设工作目录')
    if (root/'jobs').exists() and not config.exists():
        raise ValueError('存在未登记的旧作业，请核对后另设工作目录')
    out=folder.with_name(name+'-交付') if src.is_dir() else folder/(name+'-交付')
    jobs=[]
    for i,(file,(title,sha)) in enumerate(zip(files,manifest),1):
        job=root/'jobs'/f'{i:03}'
        jobs.append(job)
        dest=job/'incoming'/w.INPUT
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            tmp=dest.with_suffix('.part');shutil.copyfile(file,tmp)
            assert w.digest(tmp)==sha
            tmp.replace(dest)
        assert w.digest(dest)==sha
        w.write(job/'job.json',dict(name=f'{i:03}_'+file.stem[:60],original_name=title,sha256=sha,group='batch',expected=len(files)))
    return root,jobs,out

def export(jobs,out):
    verified=[]
    for j in jobs:
        if not w.bound(j):raise RuntimeError('审核或版本失效')
        rec=w.read(j/'delivered.json');check=w.read(j/'final.json')
        f=Path(rec['archive'])
        assert check.get('passed') is True and check.get('findings') and w.proof(j,check)
        assert w.digest(f)==rec['sha256']==check['archive_sha256']==w.digest(j/'candidate.zip')
        verified.append((f,rec['sha256']))
    out.mkdir(exist_ok=True)
    for f,h in verified:
        if (out/f.name).exists() and w.digest(out/f.name)!=h:raise FileExistsError(out/f.name)
    for f,h in verified:
        dest=out/f.name
        if not dest.exists():
            t=dest.with_suffix('.zip.partial');shutil.copyfile(f,t);assert w.digest(t)==h;t.replace(dest)
        assert w.digest(dest)==h
        print('VERIFIED',dest,h,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--work',type=Path,default=Path.cwd()/'白模工作_v22')
    p.add_argument('--stage-only',action='store_true')
    a=p.parse_args()
    import control
    root=control.init(a.source,a.work,'cli')
    print('BATCH',root,flush=True)
    if not a.stage_only:
        control.pump(root,False)
        if not (root/'complete.json').exists():raise RuntimeError('待处理，查看 control.py status')
if __name__=='__main__':main()

