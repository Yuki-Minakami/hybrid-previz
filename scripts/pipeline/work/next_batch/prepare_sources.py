"""Extract exact-time references for manually checking the shot and pose tracks."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw

folder=Path(__file__).resolve().parent
root=folder.parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--source-dir',type=Path,required=True)
parser.add_argument('--work-dir',type=Path,required=True)
parser.add_argument('--workers',type=int,choices=[1,2,3],default=3)
parser.add_argument('keys',nargs='+')
args=parser.parse_args()
raw=args.source_dir
workspace=args.work_dir.resolve()
workspace.mkdir(parents=True,exist_ok=True)
ffmpeg=os.environ.get('WHITE_FFMPEG','ffmpeg')
ffprobe=os.environ.get('WHITE_FFPROBE','ffprobe')

def run(args):
    return subprocess.run([str(p) for p in args],capture_output=True,check=True).stdout

def prepare(key):
    out=workspace/key
    out.mkdir(exist_ok=True)
    source,=raw.glob(f'{key}_*.mp4')
    probe=json.loads(run([ffprobe,'-v','error','-show_streams','-of','json',source]))
    v=next(s for s in probe['streams'] if s['codec_type']=='video')
    w,h=int(v['width']),int(v['height'])
    assert len([x for x in probe['streams'] if x['codec_type']=='video'])==1
    assert len([x for x in probe['streams'] if x['codec_type']=='audio'])==1,'专项适配：非单音轨'
    assert v.get('color_transfer') not in ('smpte2084','arib-std-b67') and not any(d.get('rotation',0) for d in v.get('side_data_list',[]))
    assert w%2==h%2==0 and v.get('sample_aspect_ratio','1:1') in ('N/A','1:1')
    fps=Fraction(v['r_frame_rate'])
    pts=sorted(int(x) for x in run([ffprobe,'-v','error','-select_streams','v:0','-show_entries','packet=pts','-of','csv=p=0',source]).splitlines())
    assert len(pts)==int(v['nb_frames']) and all((x-pts[0])*Fraction(v['time_base'])*fps==i for i,x in enumerate(pts)),'专项适配：VFR'
    refs=out/'frames'
    refs.mkdir(exist_ok=True)
    if len(list(refs.glob('*.jpg')))!=int(v['nb_frames']):
        for prior in refs.glob('*.jpg'):
            prior.unlink()
        run([ffmpeg,'-v','error','-y','-i',source,'-an','-vf','scale=432:-2','-fps_mode','passthrough',
             '-q:v','4','-start_number','0',refs/'%04d.jpg'])
    names=sorted(refs.glob('*.jpg'))
    assert len(names)==int(v['nb_frames']),(key,len(names),v['nb_frames'])
    cuts_raw=subprocess.run([str(ffmpeg),'-hide_banner','-i',str(source),'-an','-vf',
                            "setpts=PTS-STARTPTS,scale=288:-2,select='gt(scene,0.22)',showinfo",'-f','null','-'],
                            capture_output=True,check=True,text=True,encoding='utf8',errors='replace').stderr
    import re
    starts=sorted({0, *(round(float(t)*float(fps)) for t in re.findall(r'pts_time:([0-9.]+)',cuts_raw))})
    starts=[i for i in starts if 0<=i<len(names)]
    check_frames=sorted({*range(0,len(names),12),len(names)-1,
                        *(i for n in starts for i in range(max(0,n-2),min(len(names),n+3)))})
    run([ffmpeg,'-v','error','-y','-i',source,'-map','0:a:0','-c','copy',out/'original.m4a'])
    metadata=dict(source=str(source),width=w,height=h,num_frames=len(names),fps=str(fps),starts=starts,
                  time_base=v['time_base'],first_pts=int(v['start_pts']))
    (out/'source.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    for first in range(0,len(check_frames),12):
        selection=check_frames[first:first+12]
        tw=288
        th=round(tw*h/w)
        board=Image.new('RGB',(tw*4,(th+19)*((len(selection)+3)//4)),'#252929')
        draw=ImageDraw.Draw(board)
        for j,i in enumerate(selection):
            x,y=(j%4)*tw,(j//4)*(th+19)
            with Image.open(names[i]) as f:
                board.paste(f.resize((tw,th),Image.Resampling.LANCZOS),(x,y))
            draw.text((x+5,y+th+1),str(i)+('  cut?' if i in starts[1:] else ''),fill='white')
        board.save(out/f'reference_{first//12+1:02}.jpg',quality=90)
    print(key,len(names),starts,flush=True)

with ThreadPoolExecutor(max_workers=args.workers) as pool:
    for _ in pool.map(prepare,args.keys):
        pass
