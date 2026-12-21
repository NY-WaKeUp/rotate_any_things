"""Object asset builders for baoding balls, blocks, and scaled STL objects."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import mujoco

from mjlab.entity import EntityCfg

from rotate_any_things.constants import BAODING_BALL_RADIUS

if TYPE_CHECKING:
    import numpy as np

OBJECTS_ROOT = (
    Path(__file__).resolve().parents[3]
    / "assets"
    / "shadow_hand"
    / "objects"
)
SCALED_STLS_ROOT = OBJECTS_ROOT / "scaled_stls"

_STL_BBOX_CACHE: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
_STL_SUPPORT_CACHE: dict[
    tuple[str, int, int], tuple[tuple[float, float, float], ...]
] = {}
_STL_SUPPORT_ASYM_CACHE: dict[tuple[str, int, int], float] = {}


def _load_stl_vertices(path: Path) -> np.ndarray:
    """Load raw STL triangle vertices in meters as an ``[N, 3]`` float64 array."""
    import struct  # 局部导入：只有量包围盒/支撑顶点时才需要

    import numpy as np

    raw: bytes = path.read_bytes()
    n_tri: int = struct.unpack("<I", raw[80:84])[0] if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * n_tri:
        blob: np.ndarray = np.frombuffer(
            raw[84:], dtype=np.uint8, count=n_tri * 50
        ).reshape(n_tri, 50)
        verts: np.ndarray = (
            blob[:, 12:48].copy().view(np.float32).reshape(-1, 3).astype(np.float64)
        )
    else:
        rows: list[list[str]] = [
            line.split() for line in raw.decode("utf-8", errors="ignore").splitlines()
        ]
        verts = np.asarray(
            [
                [float(r[1]), float(r[2]), float(r[3])]
                for r in rows
                if len(r) == 4 and r[0] == "vertex"
            ],
            dtype=np.float64,
        )
    return verts


def stl_bbox(
    object_name: str, scale_level: int = 1
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(半尺寸, 包围盒中心偏移)，单位**米**。

    缩放后的 STL 顶点坐标本身就是米，直接读顶点即可，不需要 ``mesh_scale``。
    放在对象资产层是因为三处都要同一份数：摆放（``reset_objects_on_palm`` 的法向
    贴面高度与 pair 轴间距）、工作区盒按物件尺度缩放、以及 ``center_origin`` 的
    几何原点归中。非球形物体的 STL 原点几乎都不在包围盒中心（bottle 原点在瓶底），
    不归中时"body 原点贴面"会让半个物体陷进掌里。
    """
    key: str = f"{object_name}@{scale_level}"
    cached: tuple[tuple[float, float, float], tuple[float, float, float]] | None = (
        _STL_BBOX_CACHE.get(key)
    )
    if cached is not None:
        return cached
    verts: np.ndarray = _load_stl_vertices(
        _resolve_stl_path(object_name, scale_level=scale_level)
    )
    lo: np.ndarray = verts.min(axis=0)
    hi: np.ndarray = verts.max(axis=0)
    result: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (float((hi[0] - lo[0]) / 2.0), float((hi[1] - lo[1]) / 2.0), float((hi[2] - lo[2]) / 2.0)),
        (float((hi[0] + lo[0]) / 2.0), float((hi[1] + lo[1]) / 2.0), float((hi[2] + lo[2]) / 2.0)),
    )
    _STL_BBOX_CACHE[key] = result
    return result


def stl_support_vertices(
    object_name: str, scale_level: int = 1, max_dirs: int = 512
) -> tuple[tuple[float, float, float], ...]:
    """Return bbox-centered extreme vertices for exact SO(3) convex-hull support queries."""
    cache_key: tuple[str, int, int] = (object_name, int(scale_level), int(max_dirs))
    cached: tuple[tuple[float, float, float], ...] | None = _STL_SUPPORT_CACHE.get(
        cache_key
    )
    if cached is not None:
        return cached
    import numpy as np

    verts: np.ndarray = _load_stl_vertices(
        _resolve_stl_path(object_name, scale_level=scale_level)
    )
    _half, center = stl_bbox(object_name, scale_level=scale_level)
    center_arr: np.ndarray = np.asarray(center, dtype=np.float64)
    verts_c: np.ndarray = verts - center_arr
    uniq: np.ndarray = np.unique(verts_c, axis=0)
    if len(uniq) > int(max_dirs):
        k: int = max(1, int(max_dirs))
        idx: np.ndarray = np.arange(k, dtype=np.float64) + 0.5
        phi: np.ndarray = np.arccos(1.0 - 2.0 * idx / float(k))
        theta: np.ndarray = np.pi * (1.0 + 5.0**0.5) * idx
        dirs: np.ndarray = np.stack(
            [
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi),
            ],
            axis=-1,
        )
        ext_idx: np.ndarray = np.unique(np.argmax(uniq @ dirs.T, axis=0))
        selected: np.ndarray = uniq[ext_idx]
    else:
        selected = uniq
    result: tuple[tuple[float, float, float], ...] = tuple(
        (float(v[0]), float(v[1]), float(v[2])) for v in selected
    )
    _STL_SUPPORT_CACHE[cache_key] = result
    return result


def stl_support_height_asymmetry(
    object_name: str, scale_level: int = 1, num_dirs: int = 2048
) -> float:
    """Measure convex-hull resting height asymmetry ``(p90 - p10) / (p90 + p10)``."""
    cache_key: tuple[str, int, int] = (object_name, int(scale_level), int(num_dirs))
    cached: float | None = _STL_SUPPORT_ASYM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    import numpy as np

    verts: tuple[tuple[float, float, float], ...] = stl_support_vertices(
        object_name, scale_level=scale_level
    )
    sv_arr: np.ndarray = np.asarray(verts, dtype=np.float64)
    k: int = max(8, int(num_dirs))
    idx: np.ndarray = np.arange(k, dtype=np.float64) + 0.5
    phi: np.ndarray = np.arccos(1.0 - 2.0 * idx / float(k))
    theta: np.ndarray = np.pi * (1.0 + 5.0**0.5) * idx
    dirs: np.ndarray = np.stack(
        [
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ],
        axis=-1,
    )
    sh: np.ndarray = (dirs @ sv_arr.T).max(axis=1)
    pct: np.ndarray = np.percentile(sh, [10.0, 90.0])
    p10_f: float = float(pct[0])
    p90_f: float = float(pct[1])
    asym: float = float((p90_f - p10_f) / max(p90_f + p10_f, 1e-6))
    _STL_SUPPORT_ASYM_CACHE[cache_key] = asym
    return asym

def _resolve_stl_path(object_name: str, scale_level: int = 1) -> Path:
    """Resolve STL path for scaled_stls (scale_level 1..3) or base objects (0)."""
    if scale_level > 0:
        suffix = "_scaled" * scale_level
        candidate = SCALED_STLS_ROOT / object_name / f"{object_name}{suffix}.stl"
        if candidate.exists():
            return candidate
    for base_dir in (
        OBJECTS_ROOT / object_name / f"{object_name}.stl",
        OBJECTS_ROOT / "contactdb_objects" / f"{object_name}.stl",
        OBJECTS_ROOT / "ycb_objects" / f"{object_name}.stl",
    ):
        if base_dir.exists():
            return base_dir
    raise FileNotFoundError(
        f"STL asset not found for object={object_name!r}, scale_level={scale_level}"
        " (MultiGrasp meshes are downloaded by `python scripts/fetch_assets.py`)"
    )


def get_baoding_ball_spec(
    radius: float = BAODING_BALL_RADIUS,
    mass: float = 0.14,
    rgba: tuple[float, float, float, float] = (0.2, 0.4, 0.8, 1.0),
) -> mujoco.MjSpec:
    """Create a baoding sphere MjSpec with a freejoint (ported from ball.xml / ball2.xml)."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="object_joint")
    body.add_geom(
        name="object_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(radius, 0.0, 0.0),
        mass=mass,
        condim=4,
        friction=(1.0, 0.005, 0.001),
        rgba=rgba,
    )
    return spec


def get_block_spec(
    half_extent: float = 0.025,
    mass: float = 0.14,
    rgba: tuple[float, float, float, float] = (0.85, 0.55, 0.15, 1.0),
) -> mujoco.MjSpec:
    """Create a cube/block MjSpec with a freejoint."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="object_joint")
    body.add_geom(
        name="object_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(half_extent, half_extent, half_extent),
        mass=mass,
        condim=4,
        friction=(1.0, 0.005, 0.001),
        rgba=rgba,
    )
    return spec


def get_stl_object_spec(
    object_name: str,
    scale_level: int = 1,
    mesh_scale: float = 1.0,
    mass: float = 0.14,
    rgba: tuple[float, float, float, float] = (0.25, 0.7, 0.45, 1.0),
    center_origin: bool = False,
) -> mujoco.MjSpec:
    """Create an MjSpec from a scaled STL mesh with a freejoint.

    ``center_origin=True`` 把 geom 平移 ``-bbox_center``，使 body 的原点落在包围盒
    中心（默认关闭；物件对任务显式传 ``center_origin=True``）。坐标轴仍沿网格自身轴：
    摆放方按"palm x = 网格 x"来算间距，所以只对朝向与掌面大致对齐的物件成立。
    """
    stl_path = _resolve_stl_path(object_name, scale_level=scale_level)
    spec = mujoco.MjSpec()
    mesh = spec.add_mesh(
        name=f"{object_name}_mesh",
        file=str(stl_path),
        scale=(mesh_scale, mesh_scale, mesh_scale),
    )
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="object_joint")
    geom_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    if center_origin:
        _half, center = stl_bbox(object_name, scale_level=scale_level)
        geom_offset = (-center[0] * mesh_scale, -center[1] * mesh_scale, -center[2] * mesh_scale)
    body.add_geom(
        name="object_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
        pos=geom_offset,
        mass=mass,
        condim=4,
        friction=(1.0, 0.005, 0.001),
        rgba=rgba,
    )
    return spec


def get_object_cfg(
    object_type: Literal["baoding", "block"] | str = "baoding",
    init_pos: tuple[float, float, float] = (0.024, -0.3725, 0.42),
    scale_level: int = 1,
    mesh_scale: float = 1.0,
    rgba: tuple[float, float, float, float] = (0.2, 0.4, 0.8, 1.0),
    center_origin: bool = False,
    mass: float = 0.14,
) -> EntityCfg:
    """Build an mjlab EntityCfg for any supported object."""
    if object_type == "baoding":
        spec_fn = partial(get_baoding_ball_spec, rgba=rgba)
    elif object_type == "block":
        spec_fn = partial(get_block_spec, rgba=rgba)
    else:
        spec_fn = partial(
            get_stl_object_spec,
            object_name=object_type,
            scale_level=scale_level,
            mesh_scale=mesh_scale,
            rgba=rgba,
            center_origin=center_origin,
            mass=mass,
        )
    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(pos=init_pos),
    )
