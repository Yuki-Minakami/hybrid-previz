"""Offline regression checks. No personal material, real reviewers, GPU or network."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
from PIL import Image
import control as c
import quality as q
import white as w

ACTOR='甲 · 骨架'
MODEL={'head':[.25,.2],'hip':[.25,.6],'elbow.L':[.42,.4]}

class PlaybackTests(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(prefix='白模离线自检 ')
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.src=self.base/'合成.mp4'
        self.src.write_bytes(b'fixture')
        self.root=c.init(self.src,self.base/'work','cli')
        j=self.j=c.jobs(self.root)[0]
        (j/w.PROJECT).write_bytes(b'test project')
        (j/'build.py').write_text('# mock')
        c.save(j/'built.json',project=c.stamp(j),script=w.digest(j/'build.py'))
        (j/'frames').mkdir()
        rows=[]
        for i in range(6):
            shot=j/'preview'/f'shot{i//3}'
            shot.mkdir(exist_ok=True,parents=True)
            Image.new('RGB',(64,36),(i*30,120,0)).save(j/'frames'/f'{i:04}.jpg')
            Image.new('RGB',(64,36),(0,120,i*30)).save(shot/f'{i:04}.png')
            rows.append(dict(frame=i,actors={ACTOR:MODEL},hits={'contact-test':[.2,.3]} if i in (1,4) else {}))
        (j/w.PREVIEW).write_bytes(b'test preview')
        (j/'preview/project.txt').write_text(c.stamp(j))
        c.save(j/'reference_camera.json',inlier_fraction=[1])
        c.save(j/'source.json',num_frames=6,starts=[0,3])
        with patch.object(q,'blender',side_effect=lambda job,project,out:w.write(out,dict(starts=[0,3],rows=rows))):
            q.inspect(j)
        self.audit=j/w.read(j/'audit.json')['folder']
        idx=w.read(self.audit/'index.json')
        self.focus=idx['focus']
        evidence=[self.focus['1'],self.focus['4']]
        self.visual=dict(**w.qa_signature(j),passed=True,findings='synthetic test only',
                         evidence=evidence,audit_sha256=w.digest(j/'audit.json'))
        self.lead=dict(self.visual,scores=dict(motion=90,camera=90,physics=90,framing=90),
                       anchors={str(i):{ACTOR:deepcopy(MODEL)} for i in idx['targets']})
        report=self.audit/'frames.json'
        scan=dict(file=report.relative_to(j).as_posix(),first=0,last=5,sha256=w.digest(report))
        self.geo=dict(self.visual,evidence=[scan,*evidence],
                      resolutions={'1':dict(kind='contact',reason='fixture only, deliberate contact')})

    def accepted(self,data,role='lead'):
        w.write(self.j/(role+'.json'),data)
        return (w.result(self.j,role) or {}).get('passed') is True

    def departure(self):
        self.lead['anchors']['1'][ACTOR]['head']=[.321,.2]
        return dict(self.lead,playback_ok=True,anchor_notes={'1':{ACTOR:'头心偏右，手腕持续接触，连看无遮挡和跳变'}})

    def test_boundary_and_documented_offset(self):
        self.assertTrue(q.enabled(self.j))
        self.assertEqual(c.get(self.root/'control.json')['version'],'2.2')
        self.lead['anchors']['1'][ACTOR]['head']=[.30,.2]
        self.assertTrue(self.accepted(self.lead))
        data=self.departure()
        self.assertFalse(self.accepted(self.lead))
        self.assertTrue(self.accepted(data))
        for note in (None,{'1':{ACTOR:' '}},{'2':data['anchor_notes']['1']},{'1':{'乙':'unrelated actor'}}):
            self.assertFalse(self.accepted(dict(data,anchor_notes=note)))
        self.assertFalse(self.accepted(dict(data,playback_ok=False)))
        self.assertFalse(self.accepted(dict(data,needs_evidence=True)))

    def test_same_frame_and_version(self):
        data=self.departure()
        self.assertEqual(self.focus['2']['last'],2)
        self.assertEqual(self.focus['3']['first'],3)
        self.assertFalse(self.accepted(dict(data,evidence=[self.focus['0'],self.focus['4']])))
        self.assertFalse(self.accepted(dict(data,audit_sha256='old')))
        self.assertFalse(self.accepted(dict(data,project_sha256='old')))
        self.assertFalse(self.accepted(dict(data,preview_sha256='old')))
        self.assertFalse(self.accepted(dict(data,evidence=[self.focus['1'],dict(self.focus['1'],first=3,last=5)])))
        p=self.j/self.focus['1']['file']
        p.write_bytes(b'changed')
        self.assertFalse(self.accepted(data))

    def test_only_visible_points(self):
        data=self.departure()
        data['anchors']['1'][ACTOR]={'head':[.321,.2]}
        self.assertFalse(self.accepted(data))
        data['visibility_notes']={'1':{ACTOR:'画框仅保留头部，肘部和髋部均在画外'}}
        self.assertTrue(self.accepted(data))
        self.assertFalse(self.accepted(dict(data,anchor_notes={})))
        data['anchors']['1'][ACTOR]={}
        self.assertFalse(self.accepted(data))
        data['anchors']['1'][ACTOR]='遮挡或出画：演员全身暂时被车厢挡住'
        self.assertTrue(self.accepted(data))
        self.assertFalse(self.accepted(dict(data,evidence=[self.focus['0'],self.focus['4']])))

    def test_scores_and_negative_verdict(self):
        data=self.departure()
        for k in data['scores']:
            self.assertFalse(self.accepted(dict(data,scores={**data['scores'],k:89})))
        self.assertFalse(self.accepted(dict(data,passed=False,findings='主角明显穿过座椅')))
        c.step(self.j,'lead')
        self.assertTrue((self.j/'revision_requested.json').is_file())
        self.assertEqual(c.phase(self.j),'make')

    def test_technical_spans_and_shots(self):
        self.assertTrue(self.accepted(self.geo,'geometry'))
        self.assertFalse(self.accepted(dict(self.geo,resolutions={}),'geometry'))
        self.assertFalse(self.accepted(dict(self.visual,evidence=[self.focus['1']]),'visual'))
        self.geo['resolutions']['1']['kind']='minor_overlap'
        self.assertFalse(self.accepted(self.geo,'geometry'))
        self.geo['playback_ok']=True
        self.assertTrue(self.accepted(self.geo,'geometry'))
        self.assertFalse(self.accepted(dict(self.geo,evidence=self.geo['evidence'][:-1]),'geometry'))
        self.assertFalse(self.accepted(dict(self.geo,evidence=self.geo['evidence'][1:]),'geometry'))

    def test_evidence_failure_does_not_rebuild(self):
        j=self.j
        for data in (dict(self.visual,evidence=[]),dict(self.visual,passed=False,needs_evidence=True)):
            with patch.object(c,'ask',side_effect=lambda *_:w.write(j/'visual.json',data) or True):
                with self.assertRaises(RuntimeError):c.step(j,'visual')
            self.assertEqual(c.phase(j),'visual')
            self.assertFalse((j/'revision_requested.json').exists())
        (j/'visual.json').write_bytes(b'{')
        self.assertEqual(c.phase(j),'visual')
        with patch.object(c,'ask',side_effect=lambda *_:w.write(j/'visual.json',self.visual) or True):
            c.step(j,'visual')
        self.assertEqual(c.phase(j),'geometry')

    def test_final_review_and_delivery(self):
        j=self.j
        for role,data in [('visual',self.visual),('geometry',self.geo),('lead',self.departure())]:
            self.assertTrue(self.accepted(data,role))
        self.assertEqual(c.phase(j),'final')
        zipfile=j/'candidate.zip'
        zipfile.write_bytes(b'fixture')
        sha=w.digest(zipfile)
        c.save(j/'binding.json',**w.qa_signature(j),archive_sha256=sha)
        c.save(j/'reopen.json',archive=sha)
        self.assertEqual(c.phase(j),'final_review')
        c.save(j/'final.json',passed=True,archive_sha256=sha,findings='mock',evidence=self.visual['evidence'])
        self.assertEqual(c.phase(j),'approved')
        c.save(j/'delivered.json',archive=str(zipfile),sha256=sha)
        self.assertEqual(c.phase(j),'delivered')
        (j/'final.json').unlink()
        self.assertEqual(c.phase(j),'stale')

    def test_old_job_and_pause(self):
        j=self.j
        (self.root/'STOP').touch()
        self.assertEqual(c.phase(j),'paused')
        with self.assertRaises(InterruptedError):w.benchmark(j,None)
        c.save(self.root/'control.json',version='2.1')
        (j/'job.json').write_bytes(b'old job metadata')
        with self.assertRaises(ValueError):c.init(self.src,self.base/'work','cli')
        with self.assertRaises(ValueError):w.benchmark(j,None)
        self.assertEqual((j/'job.json').read_bytes(),b'old job metadata')

if __name__=='__main__':main()
