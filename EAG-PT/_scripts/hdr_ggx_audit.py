"""Integrate the implemented GGX half-vector PDF and unit white-furnace single-scatter specular lobe."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(roughness, n):
    # Equal-probability midpoint quadrature under the analytical GGX half-vector sampler.
    u = (np.arange(n,dtype=np.float64)+.5)/n
    alpha2 = roughness**4
    tan2 = alpha2*u/(1-u)
    cos2 = 1/(1+tan2)
    sin2 = tan2/(1+tan2)
    true_d = alpha2/(np.pi*(sin2+alpha2*cos2)**2)
    c = np.sqrt(cos2).astype(np.float32)
    a2 = np.float32(alpha2)
    old_denom = c*c*(a2-np.float32(1))+np.float32(1)
    old_d = a2/np.maximum(np.float32(np.pi)*old_denom**2,np.float32(1e-7))
    # For N=(0,0,1), |cross(N,H)| is the stored tangent component of H.
    s = np.sqrt(sin2).astype(np.float32)
    stable_denom = s*s+a2*c*c
    stable_d = a2/(np.float32(np.pi)*stable_denom**2)
    # V=N, H sampled above: reflection W has N.W=2(N.H)^2-1. Set below-horizon samples to zero.
    nol = 2*cos2-1
    k = .5*roughness**2
    smith = np.maximum(0,nol)/(np.maximum(0,nol)*(1-k)+k)
    f0 = .9
    fresnel = f0+(1-f0)*(1-np.sqrt(cos2))**5
    weights = fresnel*smith
    values = {}
    for name,d in (("existing_float32",old_d),("stable_float32",stable_d),("analytic",true_d)):
        values[name] = dict(density_mass=float(np.mean(d/true_d)),white_furnace=float(np.mean(weights*d/true_d)))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    n = 1<<20
    values = {}
    for r in (.02,.04,.08,.12,.2,.5,1.):
        full,half = audit(r,n),audit(r,n//2)
        for m,metrics in full.items():
            metrics["midpoint_convergence"] = {k:abs(v-half[m][k]) for k,v in metrics.items()}
        values[str(r)] = full
    if not all(abs(v["analytic"]["density_mass"]-1)<1.e-12 for v in values.values()):
        raise ValueError("GGX quadrature failed")
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(dict(view="normal incidence",metallic=1,basecolor=.9,quadrature_nodes=n,
            illumination="unit uniform hemisphere", values=values,
            density="Integral of D(H) N.H over upper H, using the sampler's analytical GGX inverse CDF. The float32 rows round normal-half-vector cosine exactly as in the device evaluator. The furnace integral uses the A8 Smith and Schlick formula with the true sampling density."),out,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
