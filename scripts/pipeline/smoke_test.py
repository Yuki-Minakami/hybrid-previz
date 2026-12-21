"""Exercise frame extraction, GPU scene rendering, compare and four-file ZIP locally."""
import argparse
from pathlib import Path
import os
import sys
import tempfile
from zipfile import ZipFile

import white,quality,control
control.setup()

p=argparse.ArgumentParser()
p.add_argument('--backend',choices=('OPTIX','CUDA','CPU'),default='OPTIX')
p.add_argument('--workers',type=int,default=1)
p.add_argument('--fps',type=int,choices=[4,24],default=24)
a=p.parse_args()
for name,value in white.preflight().items():
    os.environ['WHITE_'+name.upper()]=value
with tempfile.TemporaryDirectory(prefix='白模验机-') as folder:
    out=Path(folder)
    job=out/'01_probe'
    (job/'incoming').mkdir(parents=True)
    src=job/'incoming'/white.INPUT
    white.command([os.environ['WHITE_FFMPEG'],'-v','error','-y',
         '-f','lavfi','-i',f'testsrc2=size=1920x1080:rate={a.fps}',
         '-f','lavfi','-i','sine=frequency=420:sample_rate=48000',
         '-t','1','-c:v','libx264','-preset','ultrafast','-threads','2','-c:a','aac','-ac','2',src])
    white.prepare(job)
    white.command([os.environ['WHITE_BLENDER'],'-b','-t','2','--python-exit-code','1',
                   '--python',white.ROOT/'bin/smoke_scene.py','--',job])
    white.render(job,'preview',a.workers,a.backend)
    env={**os.environ,'BLENDER_SOURCE_DIRECTORY':str(job),'BLENDER_SHOT_OUTPUT':str(job)}
    white.command([sys.executable,white.TOOLS/'compose_preview.py','01'],env=env)
    quality.inspect(job)
    assert quality.valid(job)
    white.render(job,'final',a.workers,a.backend)
    import package_final
    package_final.D=out
    package_final.package(job.name,'smoke.zip',member_key='01')
    archive=out/'delivery/smoke.zip'
    quality.reopen(job,archive)
    white.write(job/'delivered.json',dict(archive=str(archive),sha256=white.digest(archive)))
    info=quality.aggregate(out,[job],archive.parent)
    assert quality.aggregate(out,[job],archive.parent)==info
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==4
    print('SMOKE_OK',a.backend,f'{a.fps} frames, complete preview and validated 1080p four-file ZIP')
