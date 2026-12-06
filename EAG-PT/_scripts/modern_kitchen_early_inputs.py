"""Publish exactly the shared geometry inputs from the verified prefix of the frozen A/B archive."""
import argparse
import errno
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tarfile
import tempfile

SIZE = 285019652
SHA = "3c2b00afdc5bcc64415e89f045bc3c7aa8838656e1f10c43513dcd5681d3f99d"
PREFIX_METADATA_SHA = "1d01667c2f21a372f7d98da1bd72900bff513a551f1708752159947c8426f16f"
BLOCK = 512 * 1024
N_BLOCKS = 278
BASE = "loaders/A_train/"
POSES = BASE + "transforms.json"
POINTS = BASE + "points3d.ply"
HEADER_HASHES = {
    POSES: "7b5a35f4e54d919aeb3372dd338a729fd5a5a2e89a94760c8493e73683c2735c",
    "splits.json": "ca46f5e6b1bdb2bc0944348b37c8558a815c6f43abe5cafd589bcf91b317aa1a",
    "ab-inputs.json": "f7152635e38123ed0cc17bc6c42966bab247e508ec247b5c32453c4b68c9ea58",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def expected_files(meta):
    if (meta["archive_sha256"],meta["archive_bytes"],meta["block_size"],meta["first_block"])!=(SHA,SIZE,BLOCK,0):
        raise ValueError("Metadata identifies a different archive")
    blocks=meta["block_sha256"]
    if len(blocks)!=N_BLOCKS or not all(re.fullmatch("[a-f0-9]{64}",s) for s in blocks):
        raise ValueError("Invalid compressed-prefix manifest")
    originals=meta["original_utf8"]
    if set(originals)!=set(HEADER_HASHES):
        raise ValueError("Missing or unexpected source metadata")
    for name,sha in HEADER_HASHES.items():
        if digest(originals[name].encode())!=sha:
            raise ValueError("Canonical metadata mismatch: "+name)
    splits=json.loads(originals["splits.json"])
    train=splits["train"]
    if (len(set(train))!=32 or len(train)!=32 or not all(re.fullmatch(r"[0-9]{4}-0184",n) for n in train)
        or [f["file_name"] for f in json.loads(originals[POSES])["frames"]]!=train):
        raise ValueError("Invalid training camera identities")
    original=json.loads(originals["ab-inputs.json"])
    if original["splits"]!=splits:
        raise ValueError("Split receipts disagree")
    allowed={BASE+field+"/"+n+".exr" for n in train for field in ("Image","Depth","Normal","Emit")}
    allowed.add(POINTS)
    canonical={k:v for k,v in original["files"].items() if k.startswith(BASE)}
    if set(canonical)!=allowed:
        raise ValueError("Canonical A_train field set disagrees with geometry-only inputs")
    return {**canonical,POSES:HEADER_HASHES[POSES]}


def make_metadata(archive, output):
    h=hashlib.sha256()
    blocks=[]
    with archive.open("rb") as f:
        for data in iter(lambda:f.read(BLOCK),b""):
            h.update(data)
            blocks.append(digest(data))
    if archive.stat().st_size!=SIZE or h.hexdigest()!=SHA:
        raise ValueError("The full local tarball is not the frozen A/B release")
    originals={}
    prefix_end=0
    with archive.open("rb") as f, tarfile.open(fileobj=f,mode="r|gz") as tar:
        for member in tar:
            if member.name in HEADER_HASHES:
                originals[member.name]=tar.extractfile(member).read().decode("utf-8")
            if member.name==POINTS:
                # Drain the last geometry payload so tell() includes its compressed bytes.
                if member.isfile():
                    with tar.extractfile(member) as payload:
                        while payload.read(BLOCK):
                            pass
                prefix_end=f.tell()
    count=(prefix_end+BLOCK-1)//BLOCK
    meta=dict(archive_sha256=SHA,archive_bytes=SIZE,block_size=BLOCK,first_block=0,
              block_sha256=blocks[:count],original_utf8=originals)
    expected_files(meta)
    payload=gzip.compress(json.dumps(meta,separators=(",",":")).encode(),mtime=0)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
        temporary=Path(f.name)
        f.write(payload)
    os.replace(temporary,output)
    print(json.dumps(dict(metadata=str(output),sha256=digest(payload),metadata_bytes=len(payload),
                          first_block=0,last_block=count-1,read_to_compressed_byte=prefix_end)))


class VerifiedPrefix:
    """Expose only the announced compressed blocks, checking the exact bytes before use."""
    def __init__(self,parts,hashes):
        self.blocks=iter(enumerate(hashes))
        self.buffer=memoryview(b"")
        self.parts=parts

    def read(self,size):
        if size<0:
            raise ValueError("Unbounded compressed read")
        pieces=[]
        while size:
            if not self.buffer:
                entry=next(self.blocks,None)
                if entry is None:
                    break
                i,expected=entry
                self.buffer=memoryview(verified_block(self.parts,i,expected))
            take=min(size,len(self.buffer))
            pieces.append(self.buffer[:take])
            self.buffer=self.buffer[take:]
            size-=take
        return b"".join(pieces)


def verified_block(parts,i,expected):
    path=parts/f"{i:05d}.ok"
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("SSH block is not a regular file: "+path.name)
    flags=os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_BINARY",0)
    with os.fdopen(os.open(path,flags),"rb") as file:
        data=file.read(BLOCK+1)
    if len(data)!=BLOCK or digest(data)!=expected:
        raise ValueError("Corrupt verified SSH block: "+path.name)
    return data


def unpack_geometry(stream, target, expected, shared=()):
    seen=set()
    links={}
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            name=member.name
            if name not in expected or name in seen:
                raise ValueError("Unexpected archive member before end of requested inputs: "+name)
            seen.add(name)
            if name in shared:
                continue  # Its SHA-verified payload is already linked from the geometry view.
            path=target/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if member.islnk():
                if member.linkname not in expected or expected[member.linkname]!=expected[name]:
                    raise ValueError("Unsafe or inconsistent hard link: "+name)
                links[name]=member.linkname
            elif member.isfile():
                with tar.extractfile(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src,dst,BLOCK)
                if file_hash(path)!=expected[name]:
                    raise ValueError("Wrong extracted bytes: "+name)
            else:
                raise ValueError("Unexpected tar member type: "+name)
            if len(seen)==len(expected):
                break  # The rest of the gzip stream, including its trailer, is unnecessary.
    if seen!=set(expected):
        raise ValueError("Compressed prefix did not cover the full A_train partition")
    while links:
        ready=[(name,src) for name,src in links.items() if (target/src).is_file()]
        if not ready:
            raise ValueError("Unresolved geometry hard links")
        for name,src in ready:
            try:
                os.link(target/src,target/name)
            except OSError:
                shutil.copyfile(target/src,target/name)
            del links[name]
    while stream.read(BLOCK):
        pass  # Authenticate every promised block, including compressed read-ahead.


def verify_output(target,expected,shared=None):
    inventory={**expected,"splits.json":HEADER_HASHES["splits.json"],"ab-inputs.json":HEADER_HASHES["ab-inputs.json"]}
    paths={p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file() or p.is_symlink()}
    if paths!=set(inventory):
        raise ValueError("Early input directory must contain only whitelisted inputs and original receipts")
    for name,sha in inventory.items():
        if (target/name).is_symlink() or file_hash(target/name)!=sha:
            raise ValueError("Published input digest mismatch: "+name)
        if shared and name in shared and not (target/name).samefile(shared[name]):
            raise ValueError("Published geometry file is not shared with the original: "+name)


def extract(metadata,sha256,parts,output,geometry=None):
    payload=metadata.read_bytes()
    if digest(payload)!=sha256:
        raise ValueError("Early metadata transport SHA mismatch")
    meta=json.loads(gzip.decompress(payload))
    expected=expected_files(meta)
    shared={}
    if geometry is not None:
        if not geometry.exists():
            print("Waiting for published geometry input directory",geometry,flush=True)
            return 75
        verify_output(geometry,expected)
        shared={name:geometry/name for name in (*expected,"splits.json","ab-inputs.json")}
        source_files=json.loads(meta["original_utf8"]["ab-inputs.json"])["files"]
        gate_paths=[f"diagnostics/A_train/{field}/{camera}-0184.exr"
                    for camera in ("0000","0016") for field in ("Metallic","Valid")]
        expected.update({name:source_files[name] for name in gate_paths})
    if output.exists():
        verify_output(output,expected,shared)
        print("Verified existing input directory",output)
        return 0
    hashes=meta["block_sha256"]
    missing=[i for i in range(len(hashes)) if not os.path.lexists(parts/f"{i:05d}.ok")]
    if missing:
        # A bad published block is an error even if another block has not arrived yet.
        absent=set(missing)
        for i,expected_hash in enumerate(hashes):
            if i not in absent:
                verified_block(parts,i,expected_hash)
        print(f"Waiting for {len(missing)} of {len(hashes)} prefix blocks; first missing {missing[0]:05d}.ok",flush=True)
        return 75
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=output.name+".staging-",dir=output.parent))
    try:
        for name,original in shared.items():
            path=stage/name
            path.parent.mkdir(parents=True,exist_ok=True)
            os.link(original,path)
        unpack_geometry(VerifiedPrefix(parts,hashes),stage,expected,shared)
        if not shared:
            for name in ("ab-inputs.json","splits.json"):
                (stage/name).write_bytes(meta["original_utf8"][name].encode())
        verify_output(stage,expected,shared)
        try:
            stage.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST,errno.ENOTEMPTY) or not output.is_dir():
                raise
            verify_output(output,expected,shared)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Published {len(expected)} A_train inputs and both original receipts at {output}")
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    make=sub.add_parser("metadata")
    make.add_argument("--archive",type=Path,required=True)
    make.add_argument("--output",type=Path,required=True)
    run=sub.add_parser("extract")
    run.add_argument("--metadata",type=Path,required=True)
    run.add_argument("--metadata-sha256",required=True)
    run.add_argument("--parts",type=Path,required=True)
    run.add_argument("--output",type=Path,required=True)
    gate=sub.add_parser("gate",help="Share verified geometry and publish the four native gate diagnostics")
    gate.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    if a.op=="metadata":
        make_metadata(a.archive,a.output)
        return 0
    if a.op=="gate":
        return extract(a.run/"a-train-prefix-v1.json.gz",PREFIX_METADATA_SHA,a.run/"ssh-parts",
                       a.run/"gate-inputs-early",geometry=a.run/"inputs-A-train-early")
    return extract(a.metadata,a.metadata_sha256,a.parts,a.output)


if __name__=="__main__":
    sys.exit(main())
