"""Compare two registered Blender exports without moving the full RGB archive."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from package_bake_holdout import rgb
from render_kitchen_source_pair import sha256, write_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poses",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    args = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    names = [f["file_name"] for f in json.loads(args.poses.read_text())["frames"]]
    if len(set(names))!=50 or len(names)!=50:
        raise ValueError("Expected the 50 pre-registered cameras")
    centers,means = [],[]
    for name in names:
        image = rgb(args.images/(name+".exr"))
        tiles = image.reshape(8,45,12,45,3)
        means.append(tiles.mean(axis=(1,3),dtype=np.float64))
        centers.append(tiles[:,22,:,22,:])
    fingerprint = sha256(args.poses)
    if args.reference is None:
        np.savez_compressed(args.output,poses=fingerprint,names=names,centers=centers,tile_means=means)
        return
    with np.load(args.reference,allow_pickle=False) as ref:
        if str(ref["poses"])!=fingerprint or ref["names"].tolist()!=names:
            raise ValueError("Reference pose fingerprint or frame order changed")
        results = {}
        for label,values in (("tile_means",means),("centers",centers)):
            errors = np.abs(ref[label]-np.stack(values))
            per_view = errors.mean(axis=(1,2,3),dtype=np.float64)
            results[label] = dict(mean_abs=float(per_view.mean()),worst_view_mean_abs=float(per_view.max()),
                                  worst_name=names[per_view.argmax()],max_abs=float(errors.max()))
    write_config(args.output,dict(poses=fingerprint,windows_reference=sha256(args.reference),
        cameras=50,tiles_per_frame=96,results=results))


if __name__=="__main__":
    main()
