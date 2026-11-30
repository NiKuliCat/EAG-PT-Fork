"""Condense a completed Kitchen HDR experiment into a portable receipt for Git and reporting."""
import argparse
import ast
from pathlib import Path
import numpy as np

from _scripts.kitchen_render_comparison import save,sha256
from _scripts.hdr_freeze import read


def runtime(group):
    data={}
    for r in sorted(group.glob("*/hdr-render.json")):
        x=read(r)
        records=ast.parse((r.parent/"_records.py").read_text())
        values={node.targets[0].id:ast.literal_eval(node.value) for node in records.body
                if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
                and node.targets[0].id in ("durations","frame_ids")}
        data[r.parent.name]={**{k:x[k] for k in ("seconds","torch_peak_allocated","gpu","code","model_sha256","ball_sha256")},
                             "kernel_seconds_per_frame":dict(zip(values["frame_ids"],values["durations"])),
                             "render_receipt_sha256":sha256(r)}
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    r=args.run
    full=read(r/"hdr-attribution.json")
    frozen=read(r/"freeze.json")
    rows=[]
    for s in full["frames"]:
        frame={k:s[k] for k in ("frame","state","spp","seed","reference_bounces","cycles_closure_mae","pixels")}
        frame["denoised_psnr"]={m:s[m]["denoised_psnr"] for m in ("ar","arm")}
        frame["noisy_component_delta_full"]=s["raw_delta_attribution"]["full"]
        frame["zones"]={}
        for z,n in s["pixels"].items():
            if not n:
                continue
            frame["zones"][z]={"denoised_mae":[s[m]["denoised"][z]["mae"] for m in ("ar","arm")],
                               "noisy_mae":[s[m]["noisy"][z]["mae"] for m in ("ar","arm")],
                               "raw_signed_luma":[s[m]["noisy"][z]["signed_luma"] for m in ("ar","arm")],
                               "delta_by_pass":s["raw_delta_attribution"][z]}
        rows.append(frame)
    cycles={}
    for meta in sorted(r.glob("cycles*/*.json")):
        if "confirmation" in str(meta):
            continue
        x=read(meta)
        cycles[str(meta.relative_to(r))]={k:x[k] for k in ("source_sha256","camera_sha256","bounces","samples","seed",
              "seconds","backend","blender","compact_sha256","exr_sha256","closure_mae","closure_max")}
    candidate,confirmation=r/"candidate-score.json",r/"confirmation-score.json"
    memfile=r/"partial-native-memory.csv"
    memory=None
    if memfile.exists():
        v=np.loadtxt(memfile,delimiter=",",skiprows=1,ndmin=2)
        if len(v):
            memory=dict(samples=len(v),max_process_mib=int(v[:,2].max()),first_epoch=int(v[0,0]),last_epoch=int(v[-1,0]),
                        scope="Partial high-SPP interval only; every render cell separately logs its PyTorch allocation peak.")
    summary=dict(run=str(r.resolve()),method="Channel order in per-zone pairs is AR then ARM. S0 and S100 have separate registered references; native S100 filenames may include original-light online metrics. All reported scores below use the registered offline reference.",
        freeze=frozen,diag=full["diagnosis"],archived=full["archived"],paired=full["summary"],per_frame=rows,
        supplemental_cycles_repeat=full.get("supplemental_cycles_repeat",[]),
        candidate=read(candidate) if candidate.exists() else None,confirmation=read(confirmation) if confirmation.exists() else None,
        native_runtime=runtime(r/"renders"),candidate_runtime=runtime(r/"candidate"),cycles=cycles,process_memory=memory,
        checksums={f:sha256(r/f) for f in ("hdr-attribution.json","hdr-archive.json","freeze.json","seed-test/seed-test.json","exact-default-off.json")},
        figures=[str(f.relative_to(r)) for f in sorted((r/"figures").glob("f*-hdr.png"))])
    save(args.output,summary)


if __name__=="__main__":
    main()
