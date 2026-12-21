"""Local synthetic fixtures only. Does not run AI or publish user content."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import run,white as w
with TemporaryDirectory() as d:
    root=Path(d);src=root/'1';src.mkdir()
    for k in [1,10,2]:(src/f'测试-{k}.mp4').write_bytes(bytes([k]))
    r,jobs,out=run.stage(src,root/'work')
    assert [w.read(j/'job.json')['original_name'] for j in jobs]==['测试-1.mp4','测试-2.mp4','测试-10.mp4']
    assert out==root/'1-交付'
    def record(j,k):
        evidence=j/'shot.png';evidence.write_bytes(b'test')
        data=dict(passed=True,findings='synthetic test',evidence=[dict(file='shot.png',first=0,last=1,sha256=w.digest(evidence))])
        if k=='final':data['archive_sha256']=w.digest(j/'candidate.zip')
        else:data.update(w.qa_signature(j))
        w.write(j/(k+'.json'),data)
    for j in jobs:
        (j/w.PROJECT).write_bytes(b'synthetic')
        (j/'preview').mkdir()
        (j/w.PREVIEW).write_bytes(b'preview')
        (j/'preview/project.txt').write_text(w.digest(j/w.PROJECT))
        w.write(j/'source.json',dict(num_frames=2))
        for role in w.REVIEWERS:
            with patch.object(w,'render') as render:
                try:w.final(j,SimpleNamespace())
                except AssertionError:pass
                else:raise RuntimeError('Missing review accepted')
                render.assert_not_called()
            record(j,role)
        (j/'candidate.zip').write_bytes(b'test-fixture')
        w.write(j/'binding.json',dict(**w.qa_signature(j),archive_sha256=w.digest(j/'candidate.zip')))
        record(j,'final')
        assert w.bound(j)
        for f in [w.PROJECT,w.PREVIEW,'candidate.zip','shot.png']:
            p=j/f;old=p.read_bytes();p.write_bytes(b'changed');assert not w.bound(j);p.write_bytes(old)
        for role in [*w.REVIEWERS,'final']:
            p=j/(role+'.json');ok=w.read(p);w.write(p,dict(ok,passed=False))
            w.publish(r,j,w.read(j/'job.json'))
            assert not (r/'delivery').exists()
            w.write(p,ok)
    w.publish(r,j,w.read(j/'job.json'));run.export(jobs,out)
    assert len(list(out.glob('*.zip')))==3
    import quality
    bundle=quality.aggregate(r,jobs,out)
    assert quality.aggregate(r,jobs,out)==bundle
    w.write(r/'complete.json',dict(output=str(out),**bundle))
    scratch=jobs[0]/'final/shot0/0001.png'
    scratch.parent.mkdir(parents=True)
    scratch.write_bytes(b'test')
    assert quality.cleanup(r,jobs,False)['files']==1 and scratch.exists()
    assert quality.cleanup(r,jobs,True)['files']==1 and not scratch.exists()
    assert (jobs[0]/w.PROJECT).exists()
    print('GATES_OK BUNDLE_OK CLEANUP_OK')

