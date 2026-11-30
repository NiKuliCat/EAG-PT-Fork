"""Decode Metal Studio EXRs; verify development ground truth and release the fixed dataset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import OpenImageIO as oiio


FIELDS = ("Image", "BaseColor", "Roughness", "Metallic", "Emit", "Depth", "Normal", "Valid", "DiffCol")
CHANNELS = dict(Depth="V", Roughness="V", Metallic="V", Valid="V", Normal="XYZ")


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def exr(root, state, field, name, hashes, native=False):
    path = (root/"native" if native else root)/state/field/(name+".exr")
    inp = oiio.ImageInput.open(str(path))
    if not inp:
        raise OSError(f"{path}: {oiio.geterror()}")
    try:
        spec = inp.spec()
        if (spec.width, spec.height) != (540, 360) or spec.format != oiio.TypeDesc("float"):
            raise ValueError(f"{path} has unsupported dimensions or precision")
        if "".join(spec.channelnames) != CHANNELS.get(field, "RGB"):
            raise ValueError(f"{path}: {spec.channelnames}")
        data = np.asarray(inp.read_image(format=oiio.BASETYPE.FLOAT), dtype=np.float32)
    finally:
        inp.close()
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite values {path}")
    hashes[path.relative_to(root).as_posix()] = digest(path)
    return data[..., 0] if data.shape[-1] == 1 else data


def geometry_audit(name, rays, a):
    x, y = rays[:,0].astype(int), rays[:,1].astype(int)
    depth_good = np.abs(a["Depth"][y,x] - rays[:,2]) < .015
    interior = rays[:,13] == 0
    valid = rays[:,6].astype(bool)
    dot = np.sum(a["Normal"][y,x] * rays[:,3:6], axis=-1)
    agrees = ((np.abs(a["Valid"][y,x]-rays[:,6]) < 1e-4) &
              (np.abs(a["Roughness"][y,x]-rays[:,10]) < 1e-4) &
              (np.abs(a["Metallic"][y,x]-rays[:,11]) < 1e-4) &
              (np.max(np.abs(a["BaseColor"][y,x]-rays[:,7:10]), axis=-1) < 1e-4) &
              (np.abs(a["Emit"][y,x,0]-rays[:,12]) < 1e-4))
    checks = {}
    for key, portion in {"interior":interior, "metal":rays[:,11] > .5,
                         "polished_dielectric":valid & (rays[:,11]<.5) & (rays[:,10]<.1),
                         "occlusion_edge":~interior, "emission":~valid}.items():
        checks[key] = {"n": int(portion.sum()), "depth_matches": int((portion & depth_good).sum()),
                       "slot_matches": int((portion & agrees).sum()), "normal_cosine_gt_0.98": int((portion & (dot>.98)).sum())}
    c = checks["interior"]
    if min(c[k]/c["n"] for k in ("depth_matches", "slot_matches", "normal_cosine_gt_0.98")) < .995:
        raise ValueError(f"First-hit geometry/material mismatch {name}: {checks}")
    return checks


def add_points(a, matrix, name):
    # Select uniformly from observed L0 training RGBD, without labels or held-out views.
    rng = np.random.default_rng(92813 + int(name[:4]))
    h, w = a["Depth"].shape
    y, x = np.unravel_index(rng.choice(h*w, 625, replace=False), (h,w))
    z = a["Depth"][y,x]
    cam = np.stack(((x+.5-270)/330*z, (180-y-.5)/330*z, -z), axis=-1)
    xyz = (cam @ matrix[:3,:3].T + matrix[:3,3]).astype("f4")
    rgb = np.clip(a["Image"][y,x], 0, 1)
    rgb = np.where(rgb<=.0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
    result = np.empty(len(x), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    result["xyz"], result["rgb"] = xyz, np.rint(rgb*255).astype("u1")
    return result


def preview(a):
    rgb = a["Image"][::4, ::4]
    mapped = np.clip((rgb/(1+rgb))**(1/2.2), 0., 1.)
    mask = np.stack((a["Metallic"], a["Roughness"], a["Valid"]*.35), -1)[::4,::4]
    return np.clip(np.rint(np.concatenate((mapped, mask), axis=1)*255), 0, 255).astype("uint8")


def audit(root, full):
    started = time.monotonic()
    manifest = root/"cameras-and-lights.json"
    config = json.loads(manifest.read_text(encoding="utf-8"))
    splits = config["splits"]
    owner = {n:k for k, group in splits.items() for n in group}
    if [len(splits[k]) for k in ("train","dev","test")] != [320,30,50] or len(owner) != 400:
        raise ValueError("Invalid split")
    dev = config["smoke_dev"]
    if len(dev)!=10 or not set(dev) <= set(splits["dev"]):
        raise ValueError("Invalid development sample")
    trans = root/"L0"/"transforms.json"
    cams = json.loads(trans.read_text(encoding="utf-8"))
    for state in ("L1","L2"):
        if digest(root/state/"transforms.json") != digest(trans):
            raise ValueError(f"Camera registration differs {state}")
    poses = {entry["file_name"]: np.asarray(entry["transform_matrix"]) for entry in cams["frames"]}
    if set(poses) != set(owner) or len({mat.tobytes() for mat in poses.values()}) != 400:
        raise ValueError("Camera identities or poses are ambiguous")
    if full:
        smoke = json.loads((root/"smoke-audit.json").read_text())
        if smoke["status"] != "passed" or smoke["source_sha256"] != digest(root/"source.blend"):
            raise ValueError("Smoke acceptance does not match source")
    probes = np.load(root/"development-source-rays.npz", allow_pickle=False)
    names = sorted(owner) if full else dev
    hashes, frame_counts, checks, native, thumbs = {}, {}, {}, {}, []
    points = []
    group_max, total_bytes = 0., 0
    for i, name in enumerate(names):
        a = {f:exr(root, "L0", f, name, hashes) for f in FIELDS}
        edits = {s:exr(root, s, "Image", name, hashes) for s in ("L1","L2")}
        delta = float(np.abs(a["Image"]-.25*edits["L1"]-.5*edits["L2"]).max())
        group_max = max(delta, group_max)
        if delta > 2e-4 or a["Depth"].min()<=0 or a["Depth"].max()>20:
            raise ValueError(f"Light decomposition or room depth invalid in {name}: {delta}")
        if any(v.min() < -1e-5 or v.max()>1.00001 for v in [a[k] for k in ("BaseColor","Metallic","Roughness","Valid")]):
            raise ValueError(f"Out-of-range material value {name}")
        ok = a["Valid"]>.5
        em = a["Emit"].max(-1)>.1
        pos = ok & ~em & (a["Metallic"]>.5)
        neg = ok & ~em & (a["Metallic"]<.5)
        frame_counts[name] = dict(metal=int(pos.sum()), dielectric=int(neg.sum()),
            smooth_dielectric=int((neg & (a["Roughness"]<.1)).sum()), emitter=int(em.sum()),
            unsupported_nonemitter=int((~ok & ~em).sum()))
        if not pos.any() or not neg.any():
            raise ValueError(f"Empty material class in {name}")
        if name in dev:
            checks[name] = geometry_audit(name, probes[name], a)
            thumbs.append(preview(a))
        if name in (dev[0],dev[-1]):
            native[name] = {}
            for state, value in edits.items():
                reference = exr(root, state, "Image", name, hashes, native=True)
                offset = np.abs((value-reference).mean((0,1), dtype=np.float64))
                avg = reference.mean((0,1), dtype=np.float64)
                relative = float(np.max(offset / np.maximum(avg, 1e-8)))
                if relative > .035:
                    raise ValueError(f"Independent native light rerender mean mismatch {state}/{name}: {relative}")
                native[name][state] = dict(max_channel_mean_fraction=relative,
                    linear_mae=float(np.abs(value-reference).mean(dtype=np.float64)))
        if full and owner[name]=="train":
            points.append(add_points(a, poses[name], name))
        if (i+1)%25==0:
            print("STUDIO_AUDIT", i+1, "/", len(names), flush=True)
    for key in ("metal","polished_dielectric","occlusion_edge","emission"):
        n = sum(row[key]["n"] for row in checks.values())
        m = sum(row[key]["slot_matches"] for row in checks.values())
        if n<10 or m/n<.92:
            raise ValueError(f"Insufficient first-hit agreement {key}: {m}/{n}")
    thumb = np.concatenate([np.concatenate(thumbs[i:i+2], axis=1) for i in range(0,len(thumbs),2)], axis=0)
    thumb_path = root/"development-contact.png"
    out = oiio.ImageOutput.create(str(thumb_path))
    out.open(str(thumb_path), oiio.ImageSpec(thumb.shape[1],thumb.shape[0],3,oiio.UINT8))
    if not out.write_image(thumb):
        raise OSError(out.geterror())
    out.close()
    prefix = "full" if full else "smoke"
    hashes_path = root/(prefix+"-sha256.json")
    save(hashes_path, hashes)
    total_bytes = sum((root/p).stat().st_size for p in hashes)
    totals = {s:dict(sum((Counter(v) for n,v in frame_counts.items() if owner[n]==s), Counter())) for s in splits}
    report = dict(status="passed", release=prefix, source_sha256=digest(root/"source.blend"),
        manifest_sha256=digest(manifest), transforms_sha256=digest(trans), source_rays_sha256=digest(root/"development-source-rays.npz"),
        files=dict(count=len(hashes), bytes=total_bytes, manifest=hashes_path.name, sha256=digest(hashes_path)),
        semantics=dict(Normal="XYZ world space",Depth="positive camera-Z in metres", RGB="linear float32 scene radiance",
            Valid="native first-hit Principled coverage",Emit="emissive radiance", BaseColor="Principled Base Color input",
            Metallic="Principled Metallic input",Roughness="Principled Roughness input",DiffCol="Cycles diffuse color pass"),
        frame_counts=frame_counts, split_counts=totals, source_rays=checks, group_reconstruction_max_abs=group_max,
        native_light_checks=native, seconds=time.monotonic()-started)
    if full:
        data = np.concatenate(points)
        if len(data)!=200000:
            raise ValueError("Unexpected point cloud count")
        path = root/"L0"/"points3d.ply"
        header = ("ply\nformat binary_little_endian 1.0\nelement vertex 200000\nproperty float x\n"
                  "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        with path.with_suffix(".tmp").open("wb") as stream:
            stream.write(header.encode("ascii"))
            data.tofile(stream)
        path.with_suffix(".tmp").replace(path)
        report["point_cloud"] = dict(sha256=digest(path), count=len(data), source="625 RGBD samples per L0 train image")
    save(root/("aov-audit.json" if full else "smoke-audit.json"), report)
    print("STUDIO_RELEASE", prefix, report["files"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--release", choices=("smoke","full"), required=True)
    args = p.parse_args()
    audit(args.output.resolve(), args.release=="full")
