"""Publish a Kitchen transport decision only after the full paired matrix and applicable gates."""
import argparse
import json
from pathlib import Path

from _scripts.kitchen_render_comparison import save,sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(run):
    attribution=run/"hdr-attribution.json"
    report=read(attribution)
    needed=report["diagnosis"]["single_factor_followup_required"]
    candidate,confirmation=run/"candidate-score.json",run/"confirmation-score.json"
    selected=False
    if needed:
        screen=read(candidate)
        if screen["confirmation_required"]:
            confirm=read(confirmation)
            if not isinstance(confirm.get("passed"),bool):
                raise ValueError("Invalid independent camera confirmation")
            selected=confirm["passed"]
            reason="confirmation_passed" if selected else "confirmation_failed"
        else:
            reason="development_candidate_failed"
    else:
        reason="positive_development_delta_not_resolved"
    candidate_receipt=sha256(candidate) if needed else None
    renderer=run/"exact-tracer" if selected else run.parent/"tracer"
    library,=renderer.glob("eag_pt_tracer_optix*.so")
    base_record=read(run/"renders/arm-s0-n1024-seed19/hdr-render.json")
    candidate_record=read(run/"candidate/arm-s0-n64-seed0/hdr-render.json") if needed else None
    default_check=read(run/"exact-default-off.json")
    if any(v!=0 for v in default_check.values()):
        raise ValueError("Frozen default equivalence check failed")
    seed=read(run/"seed-test/seed-test.json")
    if seed["same_max"]!=0 or seed["independent_mae"]<=0:
        raise ValueError("Seed pairing has not been verified")
    info=dict(selected_exact_ggx=selected,reason=reason,path_tracer_sha256=sha256(library),
              source_commit=(candidate_record if selected else base_record)["code"],
              freeze_code_sha256=sha256(Path(__file__)),attribution_sha256=sha256(attribution),
              candidate_receipt_sha256=candidate_receipt,
              confirmation_receipt_sha256=sha256(confirmation) if needed and screen["confirmation_required"] else None,
              native_path=str(library.resolve()),input_arm_sha256=base_record["model_sha256"],
              seed_check=seed,default_check=default_check)
    out=run/"freeze.json"
    if out.exists():
        if info!=read(out):
            raise ValueError("Existing freeze decision differs")
    else:
        save(out,info)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    freeze(p.parse_args().run)
