"""Canonical in-memory mesh: glTF conventions (right-handed, Y-up, meters).

Render vertices stay split at UV seams and material borders exactly as glTF stores them.
Topology analysis welds positions separately (see diagnostics.py) so seams are never mistaken for holes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Material:
    name: str = "material"
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic_factor: float = 0.0
    roughness_factor: float = 1.0
    base_color_png: bytes | None = None  # sRGB
    metallic_roughness_png: bytes | None = None  # linear: G = roughness, B = metallic
    origin: str = "authored"  # authored | model-derived | default | baked

    @property
    def textured(self) -> bool:
        return self.base_color_png is not None or self.metallic_roughness_png is not None


@dataclass
class Mesh:
    positions: np.ndarray  # float64 [N,3]
    triangles: np.ndarray  # int64 [F,3]
    uvs: np.ndarray | None = None  # float64 [N,2]
    normals: np.ndarray | None = None  # float64 [N,3]
    face_material: np.ndarray | None = None  # int64 [F]
    materials: list[Material] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        self.triangles = np.asarray(self.triangles, dtype=np.int64).reshape(-1, 3)
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float64).reshape(-1, 2)
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float64).reshape(-1, 3)
        if self.face_material is None:
            self.face_material = np.zeros(len(self.triangles), dtype=np.int64)
        else:
            self.face_material = np.asarray(self.face_material, dtype=np.int64).reshape(-1)
        if not self.materials:
            self.materials = [Material(name="default", origin="default")]

    @property
    def vertex_count(self) -> int:
        return int(len(self.positions))

    @property
    def face_count(self) -> int:
        return int(len(self.triangles))

    def copy(self) -> Mesh:
        return Mesh(
            positions=self.positions.copy(),
            triangles=self.triangles.copy(),
            uvs=None if self.uvs is None else self.uvs.copy(),
            normals=None if self.normals is None else self.normals.copy(),
            face_material=self.face_material.copy(),
            materials=list(self.materials),
        )

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.positions) == 0:
            z = np.zeros(3)
            return z, z
        used = self.positions[np.unique(self.triangles)] if len(self.triangles) else self.positions
        return used.min(axis=0), used.max(axis=0)

    def diagonal(self) -> float:
        lo, hi = self.bounds()
        return float(np.linalg.norm(hi - lo))

    def face_areas(self) -> np.ndarray:
        p = self.positions
        t = self.triangles
        if len(t) == 0:
            return np.zeros(0)
        cr = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        return 0.5 * np.linalg.norm(cr, axis=1)

    def surface_area(self) -> float:
        return float(self.face_areas().sum())

    def compute_normals(self) -> np.ndarray:
        """Area-weighted vertex normals on the render vertices."""
        p, t = self.positions, self.triangles
        n = np.zeros_like(p)
        if len(t):
            fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            for k in range(3):
                np.add.at(n, t[:, k], fn)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        return n / ln

    def compact(self) -> tuple[Mesh, np.ndarray]:
        """Drop unreferenced vertices. Returns the new mesh and old->new index map (-1 = dropped)."""
        used = np.unique(self.triangles) if len(self.triangles) else np.zeros(0, dtype=np.int64)
        remap = -np.ones(len(self.positions), dtype=np.int64)
        remap[used] = np.arange(len(used))
        m = Mesh(
            positions=self.positions[used],
            triangles=remap[self.triangles] if len(self.triangles) else self.triangles,
            uvs=None if self.uvs is None else self.uvs[used],
            normals=None if self.normals is None else self.normals[used],
            face_material=self.face_material.copy(),
            materials=list(self.materials),
        )
        return m, remap
