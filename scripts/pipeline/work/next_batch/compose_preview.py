from fractions import Fraction
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

from PIL import Image,ImageDraw

D=Path(__file__).resolve().parent
R=D.parents[1]
ff=os.environ.get('WHITE_FFMPEG','ffmpeg')

def render_directory(q):
    return Path(os.environ.get('BLENDER_SHOT_OUTPUT',q))

def frame_order(key,quality,source_directory=None):
    q=Path(source_directory or os.environ.get('BLENDER_SOURCE_DIRECTORY',D/key))
    info=json.loads((q/'source.json').read_text())
    rendered=render_directory(q)
    shots=json.loads((rendered/'shots.json').read_text())
    want=rendered/quality
    done=want/'ordered'
    done.mkdir(exist_ok=True)
    n=info['num_frames']
    for i in range(n):
        available=[want/f'shot{j}'/f'{i:04d}.png' for j,shot in enumerate(shots) if shot['start']<=i<=shot['end']]
        f=done/f'{i:04}.png'
        assert all(path.exists() for path in available),available
        if len(available)==1:
            if not f.exists():
                try: os.link(available[0],f)
                except OSError: shutil.copyfile(available[0],f)
            elif not os.path.samefile(f,available[0]):
                f.unlink()
                try: os.link(available[0],f)
                except OSError: shutil.copyfile(available[0],f)
        else:
            assert key=='04'
            with Image.open(available[0]) as a,Image.open(available[1]) as b:
                weight=(i-28)/(63-28)
                Image.blend(a.convert('RGBA'),b.convert('RGBA'),weight).save(f,compress_level=2)
    return done

def run(key,quality):
    q=Path(os.environ.get('BLENDER_SOURCE_DIRECTORY',D/key))
    info=json.loads((q/'source.json').read_text())
    rendered=render_directory(q)
    want=rendered/quality
    n=info['num_frames']
    done=frame_order(key,quality)
    with Image.open(done/'0000.png') as im:width,height=im.size
    dest=want/'完整上下对比_低画质.mp4'
    tmp=want/'preview_encoding.mp4'
    base=Fraction(info['time_base'])
    fps=Fraction(info['fps'])
    step=1/fps/base
    assert step.denominator==1
    frame_base=1/fps
    t=f'settb={frame_base},setpts=N'
    cmd=[ff,'-v','error','-y','-i',info['source'],'-framerate',info['fps'],'-i',done/'%04d.png',
         '-filter_complex',f'[0:v]scale={width}:{height}:flags=lanczos,setsar=1,{t}[top];[1:v]setsar=1,{t}[below];[top][below]vstack=inputs=2,trim=end_frame={n}[v]',
         '-map','[v]','-map','0:a:0','-c:v','libx264','-pix_fmt','yuv420p','-threads','2','-preset','veryfast','-crf','24',
         '-r',info['fps'],'-fps_mode','cfr','-video_track_timescale',str(base.denominator),
         '-c:a','copy','-movflags','+faststart',tmp]
    subprocess.run(cmd,check=True)
    ffprobe=os.environ.get('WHITE_FFPROBE','ffprobe')
    records=subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-show_packets','-show_entries','packet=pts',
                                     '-of','csv=p=0',tmp]).decode().splitlines()
    pts=sorted(map(int,records))
    assert pts==list(range(0,n*step.numerator,step.numerator)),(key,len(pts),pts[-4:])
    decoded=subprocess.check_output([ffprobe,'-v','error','-select_streams','v:0','-count_frames',
                                     '-show_entries','stream=nb_read_frames','-of','csv=p=0',tmp])
    assert int(decoded)==n,(key,'Decoded frames',int(decoded),n)
    tmp.replace(dest)
    review=rendered/'preview_review'
    review.mkdir(exist_ok=True)
    frames=list(range(0,n,6))
    h=round(240*height/width)
    for start in range(0,len(frames),16):
        ids=frames[start:start+16]
        board=Image.new('RGB',(960,(h*2+17)*((len(ids)+3)//4)),'#222628')
        draw=ImageDraw.Draw(board)
        for j,i in enumerate(ids):
            x,y=(j%4)*240,(j//4)*(h*2+17)
            with Image.open(q/'frames'/f'{i:04}.jpg') as original:
                board.paste(original.resize((240,h),Image.Resampling.LANCZOS),(x,y))
            with Image.open(done/f'{i:04}.png') as model:
                board.paste(model.resize((240,h),Image.Resampling.LANCZOS),(x,y+h))
            draw.text((x+5,y+h*2+1),str(i),fill='white')
        board.save(review/f'对比_{start//16+1:02}.jpg',quality=90)
    print('PREVIEW_READY',key,dest,flush=True)

if __name__=='__main__':
    for key in sys.argv[1:]:run(key,'preview')
