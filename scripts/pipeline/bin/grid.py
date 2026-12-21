"""Create original / model evidence grids for a selected inclusive frame window."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
p=argparse.ArgumentParser()
p.add_argument('job',type=Path)
p.add_argument('shot',type=int)
p.add_argument('first',type=int)
p.add_argument('last',type=int)
p.add_argument('--quality',choices=('preview','final'),default='preview')
a=p.parse_args()
w=300
out=a.job/'evidence'
out.mkdir(exist_ok=True)
for begin in range(a.first,a.last+1,6):
    indices=range(begin,min(a.last+1,begin+6))
    canvas=None
    for j,i in enumerate(indices):
        names=[a.job/'frames'/f'{i:04}.jpg',a.job/a.quality/f'shot{a.shot}'/f'{i:04}.png']
        for pane,f in enumerate(names):
            with Image.open(f) as im:
                h=round(w*im.height/im.width)
                im=im.convert('RGB').resize((w,h))
            if canvas is None:canvas=Image.new('RGB',(w*3,(2*h+18)*2),'#252525')
            x=j%3*w; y=j//3*(h*2+18)
            line=ImageDraw.Draw(im)
            for c in range(1,12):
                line.line((w*c//12,0,w*c//12,h),fill='#897d60')
            for r in range(1,8):
                line.line((0,h*r//8,w,h*r//8),fill='#897d60')
            canvas.paste(im,(x,y+pane*h))
            ImageDraw.Draw(canvas).text((x+4,y+h*2+2),str(i),fill='white')
    if canvas:canvas.save(out/f'{a.quality}-shot{a.shot}-{begin:04}.jpg',quality=91)
