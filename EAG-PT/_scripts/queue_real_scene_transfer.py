"""Wait for the verified real archives and Metal Studio decision, then process each real scene."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from _scripts.inspect_real_capture import verify
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.real_scene_transfer import SPLITS, read


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roadmap",type=Path,required=True)
    p.add_argument("--stage2-run",type=Path,required=True)
    args=p.parse_args()
    run=args.roadmap.resolve()
    root=run/"real-data"
    decision=args.stage2_run.absolute()/"score64/summary.json"
    destination=run/"real-source-audit"
    destination.mkdir(exist_ok=True)
    lock=(destination/"queue.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=read(SPLITS/"source-audit.json")
    scenes=("lectureroom","classroom","conference")
    pending=set(scenes)
    ready,failed,finished=set(),[],set()
    active,worker=None,None
    while len(finished)<len(scenes):
        for scene in scenes:
            pack="SelfCaptured" if scene=="lectureroom" else "FR"
            if scene not in pending or not (root/pack).is_dir():
                continue
            where=destination/(scene+".json")
            if where.exists():
                data=read(where)
            else:
                data=verify(root,scene)
                save(where,data)
            gold=sources[scene]
            for key in ("archive_sha256","split_sha256_lf","points_sha256","cameras"):
                if data[key]!=gold[key]:
                    raise ValueError(f"Linux source differs from Windows {scene}/{key}")
            for lamp,v in data["lights"].items():
                ref=gold["lights"][lamp]
                if any(v[k]!=ref[k] for k in ("camera_sha256","aligned_best_count","photo_zero_best_count")):
                    raise ValueError(f"Cross-platform camera check failed {scene}/{lamp}")
            pending.remove(scene)
            ready.add(scene)
            print("SOURCE_ACCEPTED",scene,sha256(where),flush=True)
        if worker is not None and worker.poll() is not None:
            if worker.returncode:
                failed.append(active)
                print("FAILED_SCENE",active,worker.returncode,flush=True)
            else:
                print("COMPLETED_SCENE",active,flush=True)
            finished.add(active)
            active,worker=None,None
        if worker is None and ready and decision.is_file():
            active=next(s for s in scenes if s in ready)
            ready.remove(active)
            args3=[sys.executable,"-m","_scripts.run_real_scene_transfer","--root",str(root),
                   "--run",str(run/("benchmark-"+active)),"--bundle",str(run/"official-b0"),
                   "--stage2_decision",str(decision),"--scene",active,"--phase","all"]
            print("START_SCENE",active,"STAGE2_DECISION",sha256(decision),flush=True)
            worker=subprocess.Popen(args3,pass_fds=(lock.fileno(),))
        if len(finished)<len(scenes):
            time.sleep(30)
    if failed:
        raise RuntimeError(f"Real scene attempts failed: {failed}")


if __name__=="__main__":
    main()
