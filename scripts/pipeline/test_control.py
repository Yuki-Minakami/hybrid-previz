"""Temporary fixtures. No live chats or production approvals."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace as Args
import control as c,white as w,sys,shutil,time,subprocess,os,json
def raises(fn):
    try:fn()
    except (ValueError,RuntimeError,AssertionError,FileNotFoundError,InterruptedError):return
    raise AssertionError('expected a refusal')
with TemporaryDirectory(prefix='白模总控测试') as tmp:
    base=Path(tmp);c.POOL=base/'pool';c.POOL.mkdir()
    source=base/'1';source.mkdir()
    for i in range(10,0,-1):(source/f'片{i}.mp4').write_bytes(bytes([i]))
    root=c.init(source,base/'work','desktop')
    items=c.jobs(root)
    assert len(items)==10 and w.read(items[1]/'job.json')['original_name']=='片2.mp4'
    for j in items:
        c.save(j/'source.json',num_frames=2)
        c.save(j/'reference_camera.json',transforms=[])
    a=items[0];t=c.claim(root);assert t['id']=='001' and not c.claim(root)
    req=Args(thread='one',ticket=t['ticket'],reason='test')
    c.bridge(a,'bind',req)
    raises(lambda:c.bridge(a,'submit',req))
    assert c.init(source,base/'work','desktop')==root and not c.claim(root)
    c.bridge(a,'release',req)
    assert c.phase(a)=='blocked'
    assert not c.claim(root)
    with patch.object(c,'eligible',return_value=items[1:]):x=c.claim(root);y=c.claim(root)
    assert x['id']=='002' and y['id']=='003' and not c.claim(root)
    with c.resource('make') as free:assert not free
    for t in [x,y]:
        req.ticket=t['ticket']
        j=Path(t['job']);raises(lambda:c.bridge(j,'bind',req))
        c.bridge(j,'release',req)
    req.thread='one'
    c.bridge(a,'retry',req)
    t=c.claim(root);assert t['thread']=='one' and t['ticket']!=req.ticket
    raises(lambda:c.bridge(a,'submit',req))
    req.ticket=t['ticket']
    (a/'build.py').write_text('test');(a/w.PROJECT).write_bytes(b'blend')
    c.save(a/'receipt.json',ticket=req.ticket,project=c.stamp(a),script=w.digest(a/'build.py'))
    with patch.object(w,'describe'),patch.object(c,'setup'):c.bridge(a,'submit',req)
    assert c.phase(a)=='preview'
    (a/'preview').mkdir();(a/'preview/project.txt').write_text(c.stamp(a));(a/w.PREVIEW).write_bytes(b'preview')
    assert c.phase(a)=='preview'
    valid=patch.object(c.quality,'valid',return_value=True);valid.start()
    assert c.phase(a)=='visual'
    (a/'STOP').touch();assert c.phase(a)=='paused';(a/'STOP').unlink()
    with patch.object(w,'ask',side_effect=lambda *args:None):
        raises(lambda:c.step(a,'visual'))
    w.write(a/'visual.json',dict(**w.qa_signature(a),passed=False,findings='test',evidence=['test']))
    c.step(a,'visual')
    assert c.phase(a)=='make' and (a/'revision_requested.json').exists()
    assert c.claim(root)['thread']=='one'
    with c.resource('review') as ok,c.resource('review') as other:assert ok and not other
    with c.resource('final') as ok,c.resource('final') as other:assert ok and not other
    with patch.object(c,'memory',return_value=(12000,23000)),c.resource('gpu') as a1,c.resource('gpu') as a2,c.resource('gpu') as a3:assert a1 and a2 and not a3
    with patch.object(c,'memory',return_value=(3000,23000)),c.resource('gpu') as ok:assert not ok
    assert c.retry_deadline('hit your usage limit. try again at 4:12 PM')>time.time()
    c.save(c.POOL/'quota.json',retry_at=time.time()+1000);assert c.waiting() and not c.claim(root)
    c.save(c.POOL/'quota.json',retry_at=time.time()-1);assert not c.waiting()
    assert not (base/'1-交付').exists()
    print('CONTROL_OK')


