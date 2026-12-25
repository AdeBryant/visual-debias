"""Read ten specified DIV2K validation images from the original ZIP by byte range.

No download of full archive if server ignores ranges; no extraction of other
members. Dataset assets are local research inputs, never bundled in this repo.
"""
import argparse,hashlib,io,zipfile,struct,zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from PIL import Image

URL="https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
SIZE=448993893
IDS=tuple(f"{i:04d}" for i in range(801,892,10))

class RangeReader(io.RawIOBase):
    def __init__(self):
        self.pos=0;self.session=requests.Session();self.cache_start=-1;self.cache=b''
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        new=offset if whence==0 else self.pos+offset if whence==1 else SIZE+offset
        if new<0:raise OSError("Negative seek")
        self.pos=new;return new
    def read(self,n=-1):
        if n<0:n=SIZE-self.pos
        n=min(n,SIZE-self.pos)
        if n<=0:return b""
        if n>25_000_000:raise ValueError("Unexpected large range; stop rather than download archive")
        start=self.pos;end=start+n-1
        if self.cache_start<=start and end<self.cache_start+len(self.cache):
            self.pos+=n;return self.cache[start-self.cache_start:end-self.cache_start+1]
        original_end=end
        if n<65536:end=min(SIZE-1,start+65535)
        with self.session.get(URL,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(10,60)) as r:
            if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                raise OSError(f"Range not honored: status {r.status_code} range {r.headers.get('Content-Range')}")
            data=r.content
        if len(data)!=end-start+1:raise OSError("Truncated remote ZIP range")
        self.cache_start=start;self.cache=data
        self.pos+=n;return data[:n]
    def close(self):
        self.session.close();super().close()

def main(args):
    ids=tuple(getattr(args, "ids", None) or IDS)
    if len(set(ids))!=len(ids) or any(len(i)!=4 or not i.isascii() or not i.isdigit() or not 801<=int(i)<=900 for i in ids):
        raise ValueError("Use unique DIV2K validation IDs 0801..0900")
    out=Path(args.output);out.mkdir(exist_ok=True)
    with RangeReader() as f,zipfile.ZipFile(f) as z:
        items=[(id,z.getinfo(f"DIV2K_valid_HR/{id}.png")) for id in ids]
    def fetch(item):
        id,info=item
        assert not info.is_dir() and 0<info.file_size<=20_000_000 and not (info.flag_bits&1)
        dest=out/(id+".png")
        if dest.exists():
            data=dest.read_bytes()
            if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:raise ValueError("Existing file differs from source")
        else:
            # Parse local header; read only this member's compressed range.
            with RangeReader() as f:
                f.seek(info.header_offset);header=f.read(30)
                fields=struct.unpack("<4s5H3L2H",header)
                assert fields[0]==bytes.fromhex("504b0304")
                namelen,extralen=fields[-2:]
                rawname=f.read(namelen)
                assert rawname.decode("utf-8" if info.flag_bits&0x800 else "cp437")==info.filename
                f.seek(info.header_offset+30+namelen+extralen)
                packed=f.read(info.compress_size)
            if info.compress_type==zipfile.ZIP_STORED:data=packed
            elif info.compress_type==zipfile.ZIP_DEFLATED:data=zlib.decompress(packed,-15)
            else:raise ValueError("Unexpected compression type")
            if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:raise ValueError("CRC mismatch")
            with dest.open("xb") as p:p.write(data)
        print(id,len(data),hashlib.sha256(data).hexdigest(),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,items))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True);p.add_argument("--ids",nargs="+",help="Explicit unique validation member IDs; default retains original locked subset");main(p.parse_args())
