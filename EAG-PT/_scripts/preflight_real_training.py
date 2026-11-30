"""One real training image, native Gaussian material gradients and the two official lamp edits."""
import argparse
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from _scripts.inspect_real_capture import image
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.real_scene_transfer import SPLITS, dataset, light_model, read, real_loss, source_rows


def visible_lamp_points(points, data, names):
    cams=read(data/"transforms.json")
    frames={k["file_name"]:np.asarray(k["transform_matrix"]) for k in cams["frames"]}
    seen=np.zeros(len(points),np.uint16)
    votes=np.zeros_like(seen)
    hashes={}
    for name in names:
        path=data/"Emissive-exr"/(name+".exr")
        emitter,_=image(path,scalar=True)
        hashes[name]=sha256(path)
        h,w=emitter.shape
        pose=frames[name]
        q=(points-pose[:3,3])@pose[:3,:3]
        z=-q[:,2]
        visible=z>.001
        good=np.flatnonzero(visible)
        x=np.rint(cams["fx"]*q[good,0]/z[good]+cams["cx"]-.5).astype(int)
        y=np.rint(-cams["fy"]*q[good,1]/z[good]+cams["cy"]-.5).astype(int)
        inside=(x>=0)&(y>=0)&(x<w)&(y<h)
        idx=good[inside]
        pid=y[inside]*w+x[inside]
        front=np.full(h*w,np.inf)
        np.minimum.at(front,pid,z[idx])
        near=(z[idx] - front[pid])<.10
        idx,pid=idx[near],pid[near]
        seen[idx]+=1
        votes[idx]+=(emitter.reshape(-1)[pid]>.5).astype(np.uint16)
    return (votes>=2)&(2*votes>seen),hashes


def main():
    import torch
    from libraries.classes import EmissionAwareGaussians, EAGNvsDataset
    from libraries.utilities import setup_torch_and_random, UTILITIES_COLOUR
    from _scripts.metal_studio_fit import make_renderer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    setup_torch_and_random()
    data=dataset(args.root,"lectureroom")
    split=read(SPLITS/"lectureroom.json")["splits"]
    name=split["train"][0]
    cfg=SimpleNamespace(NVS_DATASET_PATH=data,PBR_ENABLED=False,DATASET_IS_SYNTHETIC=False,DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    cam,=EAGNvsDataset.LoadBlenderTransformsJson(cfg,data/"transforms.json",frame_names=[name])
    if cam.name!=name or cam.gt_image_depth is not None:
        raise ValueError("Unexpected real camera identity or depth supervision")
    checks={}
    for folder, attr in (("Normal-exr","gt_image_normal"),("Emissive-exr","gt_image_emissive"),
                         ("Radiance-exr","gt_image_radiance_rgb_linear_premultiplied")):
        raw,header=image(data/folder/(name+".exr"),scalar=folder=="Emissive-exr")
        raw=raw[...,None] if raw.ndim==2 else raw
        value=getattr(cam,attr).cpu().numpy().transpose(1,2,0)
        np.testing.assert_allclose(value,raw,rtol=0,atol=1e-6)
        checks[folder]=dict(header=header,loader_shape=list(value.shape),minimum=float(value.min()),maximum=float(value.max()),
                            sha256=sha256(data/folder/(name+".exr")))
    model=EmissionAwareGaussians.InitializeGaussiansFromPointCloudFile(data/"points3d.ply")
    model.radiances=UTILITIES_COLOUR.SrgbToLinear(model.radiances)
    model.albedos.fill_(.2)
    # A one-update Stage 0 has no reliable lamp identities. For this disposable path check,
    # select raw points by measured emitter-mask votes from registered A training images.
    observed,hashes=visible_lamp_points(model.positions.cpu().numpy(),data,split["train"])
    model.emissives=torch.from_numpy(observed.astype(np.float32)[:,None]).to(model.positions.device)
    rows=source_rows(model)
    row_counts=[int(r.sum()) for r in rows]
    edits={}
    for l in ("A","B","C"):
        view=light_model(model,l)
        removed=(view.opacities[:,0]==0)&(model.opacities[:,0]>0)
        wanted=(rows[2]|rows[3] if l=="B" else rows[0]|rows[1] if l=="C" else torch.zeros_like(removed))
        if not torch.equal(removed,wanted):
            raise ValueError(f"Incorrect official lamp switch {l}")
        edits[l]=int(removed.sum())
    renderer=make_renderer(model)
    active=[model.albedos,model.roughnesses,model.metallics]
    for x in active:
        x.requires_grad_()
    optimizer=torch.optim.Adam(active,lr=.01)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.monotonic()
    pq,linear=real_loss(cam,model,renderer,16)
    loss=pq.mean()
    optimizer.zero_grad()
    loss.backward()
    norms=[float(x.grad.norm()) for x in active]
    if not np.isfinite(norms).all() or min(norms)<=0:
        raise ValueError(f"Invalid real material gradients: {norms}")
    optimizer.step()
    torch.cuda.synchronize()
    save(args.output/"receipt.json",dict(scene="lectureroom",train_frame=name,channel_checks=checks,source_lights=edits,
        source_rows=row_counts,qualifying_lamp_points=int(observed.sum()),source_provenance="A train camera masks only; disposable service check",
        lamp_mask_sha256=hashes,input_points=sha256(data/"points3d.ply"),points=model.count,depth=None,
        alpha_range=[float(cam.gt_image_alpha.min()),float(cam.gt_image_alpha.max())],
        valid_pixels=int(pq.shape[-1]),pq_l1=float(loss.detach()),rgb_mae=float(linear.detach().mean()),
        gradient_l2={"BaseColor":norms[0],"Roughness":norms[1],"Metallic":norms[2]},
        elapsed_seconds=time.monotonic()-start,peak_torch_bytes=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(),spp=16,adam_updates=1,used_C_images=False,used_test_images=False))


if __name__=="__main__":
    main()
