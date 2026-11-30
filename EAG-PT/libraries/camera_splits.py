"""Resolve pre-registered camera identities before loading any image data."""

from collections import Counter
import json
from pathlib import Path


def load_camera_split(split_path, transforms_path, eval_split):
    if eval_split not in ("dev", "test"):
        raise ValueError(f"Invalid evaluation split {eval_split!r}")
    with Path(transforms_path).open(encoding="utf-8") as stream:
        frames = [frame["file_name"] for frame in json.load(stream)["frames"]]
    with Path(split_path).open(encoding="utf-8") as stream:
        splits = json.load(stream)["splits"]
    if set(splits) != {"train", "dev", "test"}:
        raise ValueError("Camera manifest requires train, dev and test")
    if any(not isinstance(group, list) or not group for group in splits.values()):
        raise ValueError("Each camera split must be a nonempty list")
    identities = [name for group in splits.values() for name in group]
    for label, names in (("split", identities), ("transforms", frames)):
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError(f"Invalid camera name in {label}")
        duplicates = [name for name, count in Counter(names).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate cameras in {label}: {duplicates[:5]}")
    missing = set(frames) - set(identities)
    extra = set(identities) - set(frames)
    if missing or extra:
        raise ValueError(f"Split mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")
    return splits["train"], splits[eval_split]
