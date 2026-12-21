"""Remux an AAC elementary stream with explicit AAC fill elements for a CBR target.

The payload and timing are retained. The caller checks decoded PCM equality.
"""
from pathlib import Path
from struct import pack,unpack_from
import sys

def set_u32(buffer,pos,n):
    buffer[pos:pos+4]=pack('>I',n)

def u32(buffer,pos):
    return unpack_from('>I',buffer,pos)[0]

def boxes(buffer,start,end):
    while start<end:
        size=u32(buffer,start)
        assert size>=8 and start+size<=end
        yield buffer[start+4:start+8],start,size
        start+=size
    assert start==end

def child(buffer,parent,t):
    _,start,size=parent
    matches=[x for x in boxes(buffer,start+8,start+size) if x[0]==t]
    assert len(matches)==1,(t,matches)
    return matches[0]

def with_fill(payload,target):
    if target==len(payload):return payload
    bits=f'{int.from_bytes(payload,"big"):0{8*len(payload)}b}'
    end=len(bits.rstrip('0'))-3
    assert 0<=len(bits)-end-3<=7 and bits[end:end+3]=='111',payload[-4:].hex()
    used=end+3
    margin=target*8-used
    chunks=[]
    while margin>0:
        count=min(269,(margin-15)//8) if margin>=135 else min(14,max(0,(margin-7)//8))
        if count>=15:
            hdr=f'1101111{count-14:08b}'
        elif margin>=7:
            hdr=f'110{count:04b}'
        else:
            break
        chunks += [hdr,'0'*(count*8)]
        margin-=len(hdr)+count*8
    filled=bits[:end]+''.join(chunks)+'111'+'0'*margin
    assert len(filled)==8*target
    return int(filled,2).to_bytes(target,'big')

def encode_cbr(source,out):
    data=source.read_bytes()
    tops=list(boxes(data,0,len(data)))
    root=lambda t:next(x for x in tops if x[0]==t)
    _,mdat,mdat_size=root(b'mdat')
    _,movie,movie_size=root(b'moov')
    assert mdat+mdat_size<=movie, 'Expected audio-only FFmpeg MP4 with mdat before moov.'
    moov=bytearray(data[movie:movie+movie_size])
    parent=(b'moov',0,len(moov))
    for t in (b'trak',b'mdia',b'minf',b'stbl'):
        parent=child(moov,parent,t)
    _,sz,_=child(moov,parent,b'stsz')
    _,co,_=child(moov,parent,b'stco')
    count=u32(moov,sz+16)
    assert u32(moov,sz+12)==0 and u32(moov,co+12)==1
    assert u32(moov,co+16)==mdat+8
    sizes=[u32(moov,sz+20+4*i) for i in range(count)]
    assert sum(sizes)==mdat_size-8
    target=lambda frames:round(frames*(320000*1024/(48000*8)))
    new_sizes=sizes.copy()
    for i in range(0,count,24):
        end=min(i+24,count)
        target_size=target(end)-target(i)
        assert sum(sizes[i:end])<=target_size,(i,sum(sizes[i:end]),target_size)
        left,right=0, max(sizes[i:end])+target_size
        while left+1<right:
            middle=(left+right)//2
            if sum(max(n,middle) for n in sizes[i:end])<=target_size:left=middle
            else:right=middle
        new_sizes[i:end]=[max(n,left) for n in sizes[i:end]]
        remainder=target_size-sum(new_sizes[i:end])
        for j in (j for j in range(i,end) if new_sizes[j]==left):
            if remainder==0:break
            new_sizes[j]+=1
            remainder-=1
        assert remainder==0
    pos=mdat+8
    result=bytearray()
    for i,(before,after) in enumerate(zip(sizes,new_sizes)):
        result.extend(with_fill(data[pos:pos+before],after))
        set_u32(moov,sz+20+4*i,after)
        pos+=before
    output=data[:mdat]+pack('>I4s',len(result)+8,b'mdat')+result+data[mdat+mdat_size:movie]+moov+data[movie+movie_size:]
    out.write_bytes(output)
    print(out.name,'bytes',len(result),'AAC packets',count,'rate',round(len(result)*8*48000/(count*1024)))

if __name__=='__main__':
    encode_cbr(*map(Path,sys.argv[1:]))
