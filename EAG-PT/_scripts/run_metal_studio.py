"""Run or resume the four-stage roadmap's independent synthetic material validation."""
import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import PROTOCOL, read, release


def execute(run, target, required, build):
    """Publish each successful run as a symlink; retain the output and logs of every failed attempt."""
    if target.exists():
        if not all((target / p).is_file() for p in required):
            raise ValueError(f"Incomplete previously published output {target}")
        return
    tag = str(target.relative_to(run)).replace("/", "_")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    attempt = run / "attempts" / (tag+"-"+stamp)
    attempt.mkdir(parents=True)
    output = attempt / "output"
    cmd = [str(x) for x in build(output)]
    start = time.perf_counter()
    save(attempt / "launch.json", {"command":cmd, "commit":subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(), "protocol":sha256(PROTOCOL)})
    print(f"START {tag} {attempt}",flush=True)
    memory_mib = []
    with (attempt/"console.log").open("w") as log:
        process = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            sample = subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                                     "--format=csv,noheader,nounits"],capture_output=True,text=True)
            for row in sample.stdout.splitlines():
                parts = [p.strip() for p in row.split(",")]
                if len(parts)==2 and parts[0]==str(process.pid) and parts[1].isdigit():
                    memory_mib.append(int(parts[1]))
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    save(attempt/"exit.json", {"code":process.returncode,"seconds":time.perf_counter()-start,
         "peak_process_gpu_memory_mib_sampled":max(memory_mib) if memory_mib else None,
         "gpu_memory_samples":len(memory_mib)})
    if process.returncode or not all((output / p).is_file() for p in required):
        raise RuntimeError(f"{tag} failed; preserved attempt {attempt}")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.symlink_to(output.relative_to(target.parent) if output.is_relative_to(target.parent)
                      else os.path.relpath(output,target.parent),target_is_directory=True)
    print(f"DONE {tag} ({time.perf_counter()-start:.1f}s)",flush=True)


def frozen_transport(run, receipt):
    if receipt is None:
        receipt = Path(read(run/"transport-decision.json")["file"])
    receipt = receipt.resolve()
    decision = read(receipt)
    exact = decision["selected_exact_ggx"]
    if type(exact) is not bool:
        raise ValueError("Kitchen freeze receipt must declare selected_exact_ggx")
    native_dir = receipt.parent/"exact-tracer" if exact else receipt.parent.parent/"tracer-matched"
    native, = native_dir.glob("eag_pt_tracer_optix*.so")
    native_hash = sha256(native)
    if exact and native_hash != decision["path_tracer_sha256"]:
        raise ValueError("Selected GGX candidate binary differs from Kitchen confirmation")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(native_dir),os.environ.get("PYTHONPATH","")])
    os.environ["EAG_PT_EXACT_GGX"] = str(int(exact))
    # The default renderer uses the follow-up build with the same production BRDF and tested Lambert derivatives.
    record = {"file":str(receipt),"sha256":sha256(receipt),"selected_exact_ggx":exact,
              "registered_native_sha256":decision["path_tracer_sha256"],
              "matched_native":str(native),"matched_native_sha256":native_hash}
    marker = run/"transport-decision.json"
    if marker.exists():
        if read(marker)!=record:
            raise ValueError("The selected transport changed since fit. Use a new run for this candidate.")
    else:
        save(marker,record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset","run","bundle"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--phase",choices=("preflight","fit","lock","render64","render1024","cache","all"),required=True)
    p.add_argument("--transport-receipt",type=Path,help="Kitchen HDR decision or results used to freeze the transport")
    args = p.parse_args()
    if args.phase in ("fit","all") and not args.transport_receipt:
        p.error("Stage 2 training requires the recorded Kitchen transport decision")
    root, run, bundle = (x.resolve() for x in (args.dataset,args.run,args.bundle))
    run.mkdir(parents=True,exist_ok=True)
    splits = release(root)
    protocol = read(PROTOCOL)
    setup = {"release_sha256":sha256(root/"aov-audit.json"),"protocol_sha256":sha256(PROTOCOL),
             "dataset":str(root),"bundle":str(bundle),"bundle_commit":(bundle/"source-commit.txt").read_text().strip()}
    ident = run/"identity.json"
    if ident.exists() and read(ident) != setup:
        raise ValueError(f"Existing run uses different inputs: {run}")
    if not ident.exists():
        save(ident,setup)
    if args.phase != "preflight":
        frozen_transport(run,args.transport_receipt)
    env_seed = os.environ.get("EAG_PT_PATH_SEED", "0")
    if env_seed != "0":
        raise ValueError("The release specifies paired native seed zero")
    evalcmd = [sys.executable,"-m","_scripts.metal_studio_eval","--dataset",root,"--run",run]
    fitcmd = [sys.executable,"-m","_scripts.metal_studio_fit","--dataset",root]
    official = [sys.executable,"_scripts/official_diffuse_reference.py","--bundle",bundle,
                "--dataset",run/"legacy","--split",root/"cameras-and-lights.json","--synthetic"]
    s0ply = "iter30000-plys/optimized-2d-gaussians.ply"
    if args.phase in ("preflight","fit","all"):
        execute(run,run/"legacy",["receipt.json"],lambda out:evalcmd+["--mode","legacy","--output",out])
        legacy_receipt=read(run/"legacy/receipt.json")
        if legacy_receipt.get("adapter_version")!="verified-hwc-1" or legacy_receipt["verified_masks"]!=350:
            raise ValueError("Legacy input adapter requires 350 exactly verified binary emitter masks")
        def stage0(out, data, split, iteration):
            return [sys.executable,"0-radiant-scene-reconstruction.py","--NVS_DATASET_PATH",data,
                    "--NVS_CAMERA_SPLIT",split,"--NVS_EVAL_SPLIT","dev",
                    "--DATASET_IS_SYNTHETIC","true","--ITERATION",iteration,"--SAVE_ITER0_RENDERS","false",
                    "--RECORD_TRAINING_TRACE","true",
                    "--LOSS_NORMAL_SUPERVISION",.5,"--LOSS_NORMAL_CONSISTENCY",.05,
                    "--OUTPUT_FOLDER_SUFFIX",os.path.relpath(out,Path("_output").resolve())]
        def preflight(out):
            small = {k:names[:4 if k=="train" else 1] for k,names in splits.items()}
            subset = {name for group in small.values() for name in group}
            data = out.parent/"data"
            data.mkdir()
            for child in (run/"legacy").iterdir():
                if child.is_dir() or child.name=="points3d.ply":
                    (data/child.name).symlink_to(child.resolve(),target_is_directory=child.is_dir())
            manifest = read(root/"L0/transforms.json")
            manifest["frames"] = [f for f in manifest["frames"] if f["file_name"] in subset]
            save(data/"transforms.json",manifest)
            save(data/"split.json",{"splits":small})
            # The archived reconstruction loops inclusively. ITERATION=0 executes one real Adam update.
            return stage0(out,data,data/"split.json",0)
        execute(run,run/"preflight",["iter0-plys/optimized-2d-gaussians.ply","main-duration.py"],preflight)
    if args.phase in ("fit","all"):
        execute(run,run/"stage0",[s0ply,"main-duration.py","training-trace.json"],lambda out:
                stage0(out,run/"legacy",root/"cameras-and-lights.json",30000))
        s0path = run/"stage0"/s0ply
        execute(run,run/"geometry-dev",["geometry.json"],lambda out:
                [sys.executable,"-m","_scripts.metal_studio_geometry","--dataset",root,
                 "--checkpoint",s0path,"--output",out])
        for mode in ("ar","metal30","metal400","lambert"):
            checkpoint = s0path if mode in ("ar","lambert") else run/"ar/model.ply"
            if mode=="metal400" and not read(run/"metal30/receipt.json")["passed"]:
                print("30-step Metallic screen failed. The 400-step candidate will not be trained.",flush=True)
                continue
            screen = ["--screen",run/"metal30/receipt.json"] if mode=="metal400" else []
            execute(run,run/mode,["model.ply","receipt.json"],lambda out:
                    fitcmd+["--checkpoint",checkpoint,"--mode",mode,"--output",out,*screen])
        execute(run,run/"official-fit",["receipt.json","iter400-plys/optimized-2d-gaussians_iter400.ply"],lambda out:
                official+["--checkpoint",s0path,"--mode","fit","--eval","dev","--output",out])
        for variant in ("rgb_arm","rgb_lambert"):
            execute(run,run/variant,["receipt.json","model.ply","phase1.ply"],lambda out:
                    [sys.executable,"-m","_scripts.metal_studio_rgbfit","--dataset",root,"--legacy",run/"legacy",
                     "--checkpoint",s0path,"--output",out,"--variant",variant])
    if args.phase in ("lock","all"):
        execute(run,run/"frozen",["lock.json"],lambda out:evalcmd+["--mode","lock","--output",out])
        execute(run,run/"test-material",["results.json"],lambda out:evalcmd+["--mode","material","--output",out])
    for spp in (64,1024):
        if args.phase not in ("all",f"render{spp}"):
            continue
        frozen = read(run/"frozen/lock.json")
        for variant in frozen["models"]:
            for light in protocol["render"]["lights"]:
                target=run/f"spp{spp}"/variant/light
                if variant=="b0":
                    # The original integrator only needs cameras and its edited PLY. Re-score against the true
                    # corresponding lighting EXR below for every variant, including B0.
                    execute(run,target,["receipt.json"],lambda out:
                            official+["--mode","render","--spp",spp,"--eval","test","--output",out,
                                      "--checkpoint",run/"frozen"/variant/(light+".ply"),
                                      "--frames",*(frozen["test"] if spp==64 else frozen["representatives"])])
                else:
                    execute(run,target,["receipt.json","_records.py"],lambda out:evalcmd+["--mode","render",
                            "--variant",variant,"--light",light,"--spp",spp,"--output",out])
        execute(run,run/f"score{spp}",["summary.json"],lambda out:[sys.executable,"-m","_scripts.metal_studio_score",
                "--run",run,"--dataset",root,"--spp",spp,"--output",out])
    if args.phase in ("cache","all"):
        execute(run,run/"l0-cache",["summary.json","fit.json","frames.json"],lambda out:
                [sys.executable,"-m","_scripts.metal_studio_cache","--run",run,"--dataset",root,"--output",out])


if __name__ == "__main__":
    main()
