"""Exercise desktop handoff with a synthetic scene and simulated thread id, without AI."""
from pathlib import Path
import control as c,white as w,os,tempfile,sys
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image
with tempfile.TemporaryDirectory(prefix='白模桥接测试') as tmp:
    d=Path(tmp); c.POOL=d/'pool'; c.POOL.mkdir()
    c.setup()
    src=d/'1';src.mkdir()
    w.command([os.environ['WHITE_FFMPEG'],'-v','error','-f','lavfi','-i','testsrc2=size=960x540:rate=4','-f','lavfi','-i','sine=sample_rate=48000','-t','1','-c:v','libx264','-c:a','aac','-ac','2',src/'测试.mp4'])
    root=c.init(src,d/'测试 工作','desktop')
    j=c.jobs(root)[0]
    c.pump(root,True)
    claim=c.claim(root)
    assert claim and c.phase(j)=='assigned'
    args=SimpleNamespace(ticket=claim['ticket'],thread='fixture-001')
    c.bridge(j,'bind',args)
    script=(w.ROOT/'bin/smoke_scene.py').read_text('utf8').replace('root=Path(__file__).resolve().parents[1]','root=Path('+repr(str(w.ROOT))+')')
    script=script.replace("s.camera=g['cam']",'''s.camera=g['cam']
rig=next(o for o in s.objects if o.type=="ARMATURE")
torso=rig.pose.bones["torso"]
center=rig.matrix_world@((torso.head+torso.tail)*.5)
core.box("testPlane",center,(10,10,.02),g['env'],core.mat("testMat",(140,131,120)))''')
    (j/'build.py').write_text(script,'utf8')
    c.bridge(j,'build',args)
    c.bridge(j,'submit',args)
    assert c.phase(j)=='preview'
    c.pump(root,True)
    assert c.phase(j)=='visual',c.summary(root)
    frame=j/'preview/shot0/0000.png'
    saved=frame.stat().st_mtime_ns
    bad=frame.with_name('0001.png');bad.write_bytes(b'incomplete')
    (j/w.PREVIEW).unlink()
    c.pump(root,True)
    with Image.open(bad) as im:im.verify()
    assert c.phase(j)=='visual' and frame.stat().st_mtime_ns==saved
    assert not (j/'final').exists() and not (d/'1-交付').exists()
    import quality as q
    audit=w.read(j/'audit.json')
    base=j/audit['folder']
    idx=w.read(base/'index.json')
    assert any(x['name'].startswith('plane|') and 'testPlane' in x['name'] for x in idx['issues'].values()),idx
    assert list(base.glob('compare-*.jpg'))
    report=base/'frames.json'
    orig=report.read_bytes()
    assert len(w.read(report)['rows'])==4 and q.valid(j)
    report.write_bytes(b'{}')
    assert not q.valid(j) and c.phase(j)=='preview'
    report.write_bytes(orig)
    record=dict(passed=True,audit_sha256=w.digest(j/'audit.json'),evidence=[
        dict(file=report.relative_to(j).as_posix(),sha256=w.digest(report),first=0,last=3),
        dict(file=frame.relative_to(j).as_posix(),sha256=w.digest(frame),first=0,last=0)])
    assert not q.review(j,'geometry',record)
    record['resolutions']={key:dict(kind='false_positive',reason='synthetic schema test only') for key in idx['issues']}
    assert q.review(j,'geometry',record)
    assert not q.review(j,'lead',record)
    rows=w.read(report)['rows']
    record.update(scores=dict(motion=95,camera=95,physics=95,framing=95),anchors={str(i):{k:{n:xy for n,xy in a.items() if all(0<=v<=1 for v in xy)} for k,a in rows[i]['actors'].items()} for i in idx['targets']})
    assert q.review(j,'lead',record)
    record['anchors']['0'][next(iter(record['anchors']['0']))]['head']=[0,0]
    assert not q.review(j,'lead',record)
    record['anchors']['0']={k:{n:xy for n,xy in a.items() if all(0<=v<=1 for v in xy)} for k,a in rows[0]['actors'].items()}
    assert q.review(j,'lead',record)
    record['scores']['motion']=89
    assert not q.review(j,'lead',record)
    print('PLANE_DETECTED, EVIDENCE_GATES_OK, BRIDGE_OK')

