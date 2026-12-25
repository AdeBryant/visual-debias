"""Read ten specified DIV2K validation images from the original ZIP by byte range.

No download of full archive if server ignores ranges; no extraction of other
members. Dataset assets are local research inputs, never bundled in this repo.
"""
import argparse,hashlib,io,zipfile
from pathlib import Path
import requests
from PIL import Image

URL="https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
SIZE=448993893
IDS=tuple(f"{i:04d}" for i in range(801,892,10))

class RangeReader(io.RawIOBase):
    def __init__(self):
        self.pos=0;self.session=requests.Session()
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
        with self.session.get(URL,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(10,60)) as r:
            if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                raise OSError(f"Range not honored: status {r.status_code} range {r.headers.get('Content-Range')}")
            data=r.content
        if len(data)!=n:raise OSError("Truncated remote ZIP range")
        self.pos+=n;return data
    def close(self):
        self.session.close();super().close()

def main(args):
    out=Path(args.output);out.mkdir(exist_ok=False)
    with RangeReader() as f,zipfile.ZipFile(f) as z:
        for id in IDS:
            name=f"DIV2K_valid_HR/{id}.png";info=z.getinfo(name)
            assert not info.is_dir() and 0<info.file_size<=20_000_000
            with z.open(info) as member:data=member.read()
            assert len(data)==info.file_size
            with (out/(id+".png")).open("xb") as p:p.write(data)
            print(id,len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True);main(p.parse_args())
