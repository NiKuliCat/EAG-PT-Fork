import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from libraries.bake_teachers import record_teacher, teacher_paths, write_manifest
from libraries.camera_splits import load_camera_split


class CameraIdentityTest(unittest.TestCase):
    def test_explicit_split_rejects_overlap_and_omission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, transforms = root/"split.json", root/"transforms.json"
            transforms.write_text(json.dumps({"frames": [{"file_name": n} for n in "abcd"]}))
            groups = {"train": ["d", "b"], "test": ["a"], "dev": ["c"]}
            manifest.write_text(json.dumps({"splits": groups}))
            self.assertEqual(load_camera_split(manifest, transforms, "dev"), (["d","b"],["c"]))
            for invalid in (["a"], ["e"]):
                groups["dev"] = invalid
                manifest.write_text(json.dumps({"splits": groups}))
                with self.assertRaises(ValueError):
                    load_camera_split(manifest, transforms, "test")

    def test_four_shuffled_teachers_validate_pose_and_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ply = folder/"edited.ply"
            ply.write_bytes(b"frozen model")
            cameras = [SimpleNamespace(name=f"{i:04d}-0045", image_width=540, image_height=360,
                        focal_x=400., focal_y=400., center_x=270., center_y=180.,
                        camera_R=np.eye(3), camera_t=np.array([i,0.,1.])) for i in (45,3,261,1)]
            records, paths = [], []
            for idx, camera in enumerate(cameras):
                path = folder/f"teacher-{3-idx}.exr"
                path.write_bytes(camera.name.encode())
                paths.append(path)
                records.append(record_teacher(camera, path))
            write_manifest(folder, records[::-1], ply, 64, 7, 100)
            self.assertEqual(teacher_paths(folder, cameras, ply, require_manifest=True), paths)
            cameras[1].center_y += .25
            with self.assertRaisesRegex(ValueError,"calibration"):
                teacher_paths(folder, cameras, ply, require_manifest=True)
            cameras[1].center_y -= .25
            paths[2].write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError,"hash"):
                teacher_paths(folder, cameras, ply, require_manifest=True)


if __name__ == "__main__":
    unittest.main()
