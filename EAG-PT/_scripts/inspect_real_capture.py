"""Check real archive camera identity, measured normal alignment and linear RGB metadata."""
import argparse
import hashlib
from pathlib import Path
import numpy as np

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.real_scene_transfer import dataset, read, SPLITS


def image(path, scalar=False):
    import OpenImageIO as oiio
    f=oiio.ImageInput.open(str(path))
    if not f:
        raise ValueError(f"{path}: {oiio.geterror()}")
    try:
        spec=f.spec()
        a=np.asarray(f.read_image(format=oiio.BASETYPE.FLOAT),dtype=np.float32)
        header={"width":spec.width,"height":spec.height,"channels":list(spec.channelnames),
                "precision":str(spec.format),"exposureTime":spec.getattribute("ExposureTime"),
                "orientation":spec.getattribute("Orientation")}
    finally:
        f.close()
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite input in {path}")
    return (a[...,0] if scalar else a[...,:3]),header


def photo_alignment(original, edited):
    """Measure registered log-luma edge agreement, without shifting pixels for scoring."""
    def gradient(a):
        lum=np.maximum(a@np.asarray([.2126,.7152,.0722],np.float32),0)
        dy,dx=np.gradient(np.log(.003+lum))
        return np.stack((dx,dy),axis=-1)
    ref=gradient(original)[4:-4,4:-4]
    new=gradient(edited)
    # Use visible edges of the reference, before searching offsets in the new light.
    norm=np.linalg.norm(ref,axis=-1)
    mask=norm>max(.03,float(np.quantile(norm,.85)))
    if not mask.any():
        raise ValueError("No usable structural edges in source capture")
    ref=ref[mask]
    reference_norm=np.maximum(np.linalg.norm(ref,axis=-1),1e-6)
    scores=[]
    for dy in range(-3,4):
        for dx in range(-3,4):
            shifted=new[4+dy:new.shape[0]-4+dy,4+dx:new.shape[1]-4+dx][mask]
            dot=(ref*shifted).sum(-1)/np.maximum(reference_norm*np.linalg.norm(shifted,axis=-1),1e-6)
            scores.append((float(dot.mean(dtype=np.float64)),dy,dx))
    best=max(scores)
    return dict(edges=int(mask.sum()), zero_cosine=scores[24][0],best_cosine=best[0],best_shift_yx=[best[1],best[2]])


def verify(root, scene):
    config=read(SPLITS/(scene+".json"))
    groups=config["splits"]
    if len(set().union(*[set(v) for v in groups.values()]))!=sum(map(len,groups.values())):
        raise ValueError("Real splits overlap")
    source=dataset(root,scene)
    source_cams=read(source/"transforms.json")
    poses={f["file_name"]:np.asarray(f["transform_matrix"]) for f in source_cams["frames"]}
    if set(poses)!=set().union(*(set(g) for g in groups.values())):
        raise ValueError("Declared camera identities differ")
    split_path=SPLITS/(scene+".json")
    record={"cameras":{k:len(v) for k,v in groups.items()},"points_sha256":sha256(source/"points3d.ply"),
            "archive_sha256":config["archive_sha256"],
            "split_sha256_lf":hashlib.sha256(split_path.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
            "native_material_gt":False,"relight":scene=="lectureroom","lights":{}}
    for lamp in (("A","B","C") if scene=="lectureroom" else ("A",)):
        data=dataset(root,scene,lamp)
        cams=read(data/"transforms.json")
        ref=config["lights"][data.relative_to(root).as_posix()]
        if sha256(data/"transforms.json")!=ref["transforms_sha256"]:
            raise ValueError(f"Camera metadata changed for {data}")
        for key in ("fx","fy","cx","cy"):
            np.testing.assert_allclose(cams[key],source_cams[key],rtol=0,atol=1e-9)
        for f in cams["frames"]:
            np.testing.assert_allclose(poses[f["file_name"]],f["transform_matrix"],rtol=0,atol=1e-8)
        normal_checks,photo_checks=[],[]
        headers={}
        for name in groups["dev"]:
            # Use only native geometry in the C holdout until formal scoring.
            normal,header=image(data/"Normal-exr"/(name+".exr"))
            headers["normal"]=header
            if lamp!="A":
                orig,_=image(source/"Normal-exr"/(name+".exr"))
                b=orig[2:-2,2:-2]
                distances={}
                for dy,dx in ((0,0),(-2,0),(2,0),(0,-2),(0,2)):
                    shifted=normal[2+dy:normal.shape[0]-2+dy,2+dx:normal.shape[1]-2+dx]
                    distances[f"{dy},{dx}"]=float(np.abs(shifted-b).mean(dtype=np.float64))
                normal_checks.append({"frame":name,"aligned_mae":distances["0,0"],"offset_mae":distances,
                                      "aligned_lowest":distances["0,0"]<=min(distances.values())+1e-8})
            if lamp!="C":
                radiance,meta=image(data/"Radiance-exr"/(name+".exr"))
                emitter,_=image(data/"Emissive-exr"/(name+".exr"),True)
                if radiance.shape!=normal.shape or emitter.shape!=normal.shape[:2]:
                    raise ValueError(f"Unregistered image dimensions {data}/{name}")
                headers["radiance"]=meta
                if lamp=="B":
                    orig_rgb,_=image(source/"Radiance-exr"/(name+".exr"))
                    photo_checks.append({"frame":name,**photo_alignment(orig_rgb,radiance)})
        record["lights"][lamp]={"camera_sha256":sha256(data/"transforms.json"),"headers":headers,
            "normal_geometry":normal_checks,"aligned_best_count":sum(x["aligned_lowest"] for x in normal_checks),
            "photo_edges":photo_checks,"photo_zero_best_count":sum(x["best_shift_yx"]==[0,0] for x in photo_checks),
            "normal_mae_mean":float(np.mean([x["aligned_mae"] for x in normal_checks])) if normal_checks else None}
    record["exposure"]="native linear units, no per-image/condition normalization; absent exposure metadata remains unknown"
    record["edits"]="official 301/302 spatial lamp switches" if scene=="lectureroom" else None
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    save(args.output,{s:verify(args.root,s) for s in ("classroom","conference","lectureroom")})
