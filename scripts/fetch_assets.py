"""Download object meshes that this repository does not redistribute.

The object meshes listed below come from MultiGrasp (https://github.com/MultiGrasp/MultiGrasp),
which declares no license, so they are fetched from a pinned upstream commit and verified by
SHA-256 instead of being committed here.

    python scripts/fetch_assets.py
"""

import hashlib
import urllib.request
from pathlib import Path

MULTIGRASP_COMMIT: str = "27a28b8d495fcdfe705ce5b8bf087a638fe7a2c2"
RAW_BASE: str = f"https://raw.githubusercontent.com/MultiGrasp/MultiGrasp/{MULTIGRASP_COMMIT}/data/objects"
OBJECTS_ROOT: Path = Path(__file__).resolve().parents[1] / "assets" / "shadow_hand" / "objects"

# relative path under data/objects -> expected SHA-256
FILES: dict[str, str] = {
    "bottle/bottle.stl": "d51f7d8f9924604b6704d8cbb0288b8c53310228814912b65b321ba698212be2",
    "bulb/bulb.stl": "12ba394260725ccd6982a11a0814ab947ee7c8f3359ad4d38013567d585f5bcb",
    "camera/camera.stl": "bb7a0adeb2db01264118f4f962e024fe57ec731aa10a16a9236fbb6b2184f7bb",
    "cube/cube.stl": "b77aee92db6b14962dad4f1db0b3357ec8ddf31478da1ce803392f9fd767f4dd",
    "cube_small/cube_small.stl": "bb65c6394c3fad1ceb1f12cd5b9997deb7ac3d196c00784d03e43519b16da6cd",
    "cylinder/cylinder.stl": "b4d66d78c5ae1607350e1d1b7759416eef7f4b3ddd29a3238e8e7a5519de4263",
    "duck/duck.stl": "d7c6f41ed4ed9b28fe92e34c1f22552b35e6113ca724820befe5e963a27a6002",
    "knob/knob.stl": "4c0c7bcdd2373501166deba214eb96e98d5595a8fa313c2165e9fc8c60f2e534",
    "mouse/mouse.stl": "1282a2b78863f2126ffc68da703b6af03a9df4155b515ef86409c577aef39e1e",
    "pear/pear.stl": "fcda26150eccf814cf137d42bb9a2bb51fd5351ab6ac005f1e06da6cff29e669",
    "sphere/sphere.stl": "c3b8ac24db16da46feb135c1d80c06e8d9d88dce90e3254aa16bf17642905816",
    "strawberry/strawberry.stl": "fe1f406a56ebfd4ed14d26c0c443313c7a427244cc94aa41db1dcadf449626f8",
    "train/train.stl": "11632239d2102177d7bd23a6148b0c1e3cdfddb49193838880ca0292c2155a18",
}


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    for rel, expected in FILES.items():
        dst: Path = OBJECTS_ROOT / rel
        if dst.exists() and sha256_of(dst.read_bytes()) == expected:
            print(f"ok (cached) {dst.relative_to(OBJECTS_ROOT.parents[2])}")
            continue
        url: str = f"{RAW_BASE}/{rel}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            data: bytes = resp.read()
        got: str = sha256_of(data)
        if got != expected:
            raise SystemExit(f"SHA-256 mismatch for {url}: expected {expected}, got {got}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        print(f"ok {dst.relative_to(OBJECTS_ROOT.parents[2])}")


if __name__ == "__main__":
    main()
