"""Preregister a new intermediate camera and confirm a promoted A8 GGX candidate at that pose."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _scripts.kitchen_render_comparison import save,sha256


def prepare(args):
    data=json.loads(args.cameras.read_text())
    reg=json.loads(args.protocol.read_text())
    if sha256(args.cameras)!=reg["manifest_sha256"]:
        raise ValueError("Source camera manifest differs from preregistration")
    poses=np.array([f["transform_matrix"] for f in data["frames"]],dtype=float)
    a,b=poses[264],poses[265]
    # The orthogonal factor of R0+R1 is the shortest-arc midpoint on SO(3) for rotations below 180 degrees.
    u,s,vt=np.linalg.svd(a[:3,:3]+b[:3,:3])
    r=u@vt
    if min(s)<1e-5 or np.linalg.det(r)<0:
        raise ValueError("Ambiguous rotation midpoint")
    pose=np.eye(4)
    pose[:3,:3]=r
    pose[:3,3]=(a[:3,3]+b[:3,3])/2
    distance=np.linalg.norm(poses-pose,axis=(1,2))
    if float(distance.min())<1e-5:
        raise ValueError("The confirmation pose already exists")
    args.output.mkdir(parents=True,exist_ok=False)
    data["frames"]=[{"file_name":"mid0264-0265","transform_matrix":pose.tolist()}]
    manifest=args.output/"transforms.json"
    save(manifest,data)
    reg.update(manifest_sha256=sha256(manifest),frames={"confirmation":0},frame_names={"0":"mid0264-0265"},
               high_spp_frames=[],source_ids=[264,265],min_frobenius_distance_to_source=float(distance.min()))
    save(args.output/"protocol.json",reg)


def evaluate(args):
    import torch
    from _scripts.hdr_render import MODELS,BALL,EmissionAwareGaussians,TracerConfig,setup_torch_and_random
    from _scripts.diagnose_kitchen_relighting import Inputs,render
    from _scripts.score_window_edit import psnr,srgb
    from libraries.classes import EAGCamera
    from libraries.kitchen_relighting import relight_kitchen
    if not json.loads((args.run/"candidate-score.json").read_text())["confirmation_required"]:
        raise ValueError("Candidate did not pass the development screen")
    setup_torch_and_random()
    conf=TracerConfig(argparse.ArgumentParser())
    conf.PBR_ENABLED=True
    conf.PBR_PT_USE_RUSSIAN_ROULETTE=False
    conf.PBR_PT_SHADOW_TMIN=.01
    os.environ["EAG_PT_PATH_SEED"]="19"
    data=json.loads(args.cameras.read_text())
    entry,=data["frames"]
    if entry["file_name"]!="mid0264-0265":
        raise ValueError("Wrong confirmation camera")
    pose=torch.tensor(entry["transform_matrix"],dtype=torch.float32)
    gl=pose.clone()
    gl[:3,1:3]*=-1
    cam=EAGCamera(540,360,data["fx"],data["cx"],data["fy"],data["cy"],pose[:3,:3],pose[:3,3],
                  torch.linalg.inv(gl),entry["file_name"])
    values={}
    for state in (0,100):
        refpath=args.references/f"f0-s{state}-b7.npz"
        meta=json.loads(refpath.with_suffix(".json").read_text())
        if meta["compact_sha256"]!=sha256(refpath) or meta["camera_sha256"]!=sha256(args.cameras):
            raise ValueError("Unregistered confirmation reference")
        with np.load(refpath) as d:
            gt=d["combined"]
        cam.gt_image_radiance_rgb_linear_premultiplied=torch.from_numpy(gt.transpose(2,0,1).copy())
        results={}
        for tag,exact in (("arm","0"),("candidate","1")):
            os.environ["EAG_PT_EXACT_GGX"]=exact
            model=EmissionAwareGaussians.LoadPly(MODELS["arm"][0])
            if state:
                model=relight_kitchen(model,EmissionAwareGaussians.LoadPly(BALL),conf.PBR_KITCHEN_LIGHTBALL_CENTER)
            folder=args.run/"confirmation"/f"{tag}-s{state}"
            folder.mkdir(parents=True,exist_ok=False)
            model.savePathTracingResultsOnCameras(conf,[cam],1024,7,folder)
            pred=render(Inputs(),folder,cam.name,1024)
            mask=np.ones(gt.shape[:2],bool)
            results[tag]={"denoised_mae":float(np.abs(pred["denoised"]-gt).mean(dtype=np.float64)),
                          "noisy_mae":float(np.abs(pred["noisy"]-gt).mean(dtype=np.float64)),
                          "psnr":psnr((srgb(pred["denoised"])-srgb(gt))**2,mask)}
        values[str(state)]=results
    gates={f"s{s}_psnr":values[str(s)]["candidate"]["psnr"]-values[str(s)]["arm"]["psnr"]>=-.2 for s in (0,100)}
    gates["s0_mae"]=values["0"]["candidate"]["denoised_mae"]<values["0"]["arm"]["denoised_mae"]
    save(args.run/"confirmation-score.json",dict(values=values,gates=gates,passed=all(gates.values()),seed=19,
         spp=1024,camera_sha256=sha256(args.cameras),candidate_gate=sha256(args.run/"candidate-score.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    prep=sub.add_parser("prepare")
    for arg in ("protocol","cameras","output"):
        prep.add_argument(arg,type=Path)
    test=sub.add_parser("evaluate")
    for arg in ("cameras","references","run"):
        test.add_argument(arg,type=Path)
    args=p.parse_args()
    (prepare if args.mode=="prepare" else evaluate)(args)
