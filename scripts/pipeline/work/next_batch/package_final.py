"""Encode a job at its original resolution and time base."""
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import hashlib
import json
import os
import shutil
import subprocess
import sys

from compose_preview import frame_order
from batch_paths import WORKSPACE

D=WORKSPACE
sys.path.insert(0,str(D.parent/'triple'))
from aac_cbr import encode_cbr
ff=os.environ.get('WHITE_FFMPEG','ffmpeg')
probe=os.environ.get('WHITE_FFPROBE','ffprobe')

def run(args):
    return subprocess.check_output([str(x) for x in args])

def encode(args):
    subprocess.run([str(ff),'-v','error','-y',*map(str,args)],check=True)

def audio_hash(file):
    return run([ff,'-v','error','-xerror','-i',file,'-map','0:a:0','-c:a','pcm_s16le','-f','hash','-hash','sha256','-'])

def streams(file):
    return json.loads(run([probe,'-v','error','-show_streams','-of','json',file]))['streams']

def packets(file,stream,entries):
    return run([probe,'-v','error','-select_streams',stream,'-show_entries','packet='+entries,'-of','csv=p=0',file]).decode().splitlines()

def hexdigest(p):
    h=hashlib.sha256()
    for block in iter(lambda:p.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def prepare_audio(source,folder):
    out=folder/'交付音频.m4a'
    if out.exists():return out
    first=folder/'original.m4a'
    base=folder/'audio_codec_source.m4a'
    for b in (None,'312k','296k','280k','264k','248k'):
        if b is None:
            valid=first
        else:
            encode(['-i',source,'-map','0:a:0','-c:a','aac','-b:a',b,'-ar','48000','-ac','2',base])
            valid=base
        audio=next(s for s in streams(valid) if s['codec_type']=='audio')
        if audio['codec_name']!='aac' or int(audio['sample_rate'])!=48000 or audio['channels']!=2:continue
        candidate=out.with_name('audio_cbr_candidate.m4a')
        try:encode_cbr(valid,candidate)
        except AssertionError:continue
        assert audio_hash(valid)==audio_hash(candidate),(source,'audio content changed')
        candidate.replace(out)
        return out
    raise RuntimeError(f'Unable to match AAC CBR target for {source}')

import re
def hrd(p):
    msg=subprocess.run([ff,'-nostdin','-hide_banner','-i',p,'-map','0:v:0','-frames:v','1','-c','copy','-bsf:v','trace_headers','-f','null','-'],stderr=subprocess.PIPE,check=True).stderr.decode('utf8','replace')
    def val(k):return int(re.search(r'\b'+re.escape(k)+r'\s+[01]+ = (\d+)',msg)[1])
    rate=(val('bit_rate_value_minus1[0]')+1)<<(6+val('bit_rate_scale'))
    buf=(val('cpb_size_value_minus1[0]')+1)<<(4+val('cpb_size_scale'))
    assert (val('nal_hrd_parameters_present_flag'),val('cbr_flag[0]'),rate,buf)==(1,1,22000000,11000000)
    return dict(cbr=True,bps=rate,buffer_bits=buf)

def package(key,archive_name,member_key,original_path=None):
    q=D/key
    info=json.loads((q/'source.json').read_text(encoding='utf-8-sig'))
    original=Path(original_path or info['source'])
    fps=Fraction(info['fps'])
    pts0=info['first_pts']
    time_base=Fraction(info['time_base'])
    rate=f'{fps.numerator}/{fps.denominator}'
    scale=time_base.denominator
    count=info['num_frames']
    width,height=info['width'],info['height']
    files=q/'pack'
    files.mkdir(exist_ok=True)
    raw=files/f'{member_key}_原片.mp4'
    model=files/f'{member_key}_白模.mp4'
    compare=files/f'{member_key}_对比.mp4'
    blend=files/f'{member_key}_工程文件.blend'
    shutil.copyfile(original,raw)
    shutil.copyfile(q/'工程文件.blend',blend)
    ordered=frame_order(key,'final',source_directory=q)/'%04d.png'
    audio=prepare_audio(original,q)
    cadence=['-r',rate,'-fps_mode','cfr'] if pts0==0 else [
        '-enc_time_base',f'1:{scale}','-fps_mode','passthrough']
    video=['-c:v','libx264','-threads','3','-preset','veryfast','-pix_fmt','yuv420p',
           '-b:v','22M','-minrate','22M','-maxrate','22M','-bufsize','11M',
           '-x264-params',f'nal-hrd=cbr:force-cfr=1:fps={rate}',
           '-colorspace','bt709','-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
           *cadence,'-c:a','copy','-map_metadata','-1','-map_chapters','-1',
           '-video_track_timescale',str(scale),'-movflags','+faststart']
    timing=(f'settb={1/fps},setpts=N' if pts0==0 else
            f'settb=1/{scale},setpts=PTS-STARTPTS+{pts0}')
    convert='scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1'
    for f,is_comp in [(model,False),(compare,True)]:
        interim=q/'encode_work.mp4'
        if is_comp:
            fc=f'[0:v]format=yuv420p,setsar=1,setpts=PTS-STARTPTS[o];[1:v]{convert},setpts=PTS-STARTPTS[m];[o][m]vstack=inputs=2,trim=end_frame={count},{timing}[v]'
            encode(['-filter_complex_threads','2','-i',original,'-framerate',rate,'-i',ordered,'-i',audio,
                    '-filter_complex',fc,'-map','[v]','-map','2:a:0',*video,interim])
        else:
            encode(['-filter_threads','2','-framerate',rate,'-i',ordered,'-i',audio,'-map','0:v:0','-map','1:a:0',
                    '-vf',f'{convert},{timing}',*video,interim])
        interim.replace(f)
    source_pts=sorted(int(p) for p in packets(raw,'v:0','pts'))
    assert len(source_pts)==count and source_pts[0]==pts0
    for f,H in [(model,height),(compare,height*2)]:
        hrd(f)
        rows=streams(f)
        v=next(x for x in rows if x['codec_type']=='video')
        a=next(x for x in rows if x['codec_type']=='audio')
        assert (v['width'],v['height'],int(v['nb_frames']))==(width,H,count)
        decoded=run([probe,'-v','error','-select_streams','v:0','-count_frames',
                     '-show_entries','stream=nb_read_frames','-of','csv=p=0',f])
        assert int(decoded)==count,(f,'Decoded frames',int(decoded),count)
        assert Fraction(v['time_base'])==time_base and Fraction(v['r_frame_rate'])==fps
        assert sorted(int(p) for p in packets(f,'v:0','pts'))==source_pts
        assert sum(int(p) for p in packets(f,'v:0','size'))*8*fps/count>=18_000_000
        assert a['codec_name']=='aac' and int(a['sample_rate'])==48000 and a['channels']==2
        audio_packets=[int(size) for size in packets(f,'a:0','size') if size.isdecimal()]
        assert audio_packets and abs(sum(audio_packets)*8*48000/(len(audio_packets)*1024)-320000)<=500
        # FFprobe's duration-based average can differ by one AAC priming or end-padding packet.
        reporting_tolerance=max(500,round(320000*2/len(audio_packets)))
        assert abs(int(a['bit_rate'])-320000)<=reporting_tolerance
        run([ff,'-v','error','-xerror','-threads','2','-i',f,'-map','0:v','-map','0:a','-f','null','-'])
    stage=D/'delivery'
    stage.mkdir(exist_ok=True)
    dest=stage/archive_name
    tmp=q/'package_verified.zip'
    names=(raw,compare,model,blend)
    with ZipFile(tmp,'w',compression=ZIP_STORED) as z:
        for f in names:z.write(f,f.name)
    with ZipFile(tmp,'r') as z:
        assert z.namelist()==[f.name for f in names] and z.testzip() is None
        for f in names:
            with f.open('rb') as local,z.open(f.name) as zipped:
                assert hexdigest(local)==hexdigest(zipped)
    tmp.replace(dest)
    print('VERIFIED_FINAL',key,dest,flush=True)

