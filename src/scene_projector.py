from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np
import open3d as o3d

from scene_loader import LoadedScene


@dataclass
class TomatoInstance:
    tom_id: str
    instance_idx: int
    body_mesh: o3d.geometry.TriangleMesh
    T_wo: np.ndarray
    calyx_mesh: Optional[o3d.geometry.TriangleMesh] = None
    calyx_idx: Optional[int] = None


@dataclass
class ProjectionOutput:
    instance_map: np.ndarray
    depth_buffer: np.ndarray
    amodal_masks: Dict[str, np.ndarray]
    visible_masks: Dict[str, np.ndarray]
    visible_body_masks: Dict[str, np.ndarray]
    visibility: Dict[str, float]


@dataclass
class SceneProjector:
    K: np.ndarray
    width: int
    height: int
    instances: Dict[str, TomatoInstance] = field(default_factory=dict)
    _rays: o3d.core.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rays = self._build_camera_rays()

    @classmethod
    def from_loaded_scene(
        cls,
        scene: LoadedScene,
        scale: float = 0.985,
        calyx_in_mm: bool = True,
        camera_id: Optional[int] = None,
    ) -> "SceneProjector":
        if not scene.views:
            raise ValueError("LoadedScene has no views to infer camera intrinsics.")
        cam = scene.cameras[camera_id] if camera_id is not None else scene.get_camera(scene.views[0])

        projector = cls(K=cam.K, width=cam.width, height=cam.height)
        for asset in scene.assets:
            projector.add_instance(
                tom_id=asset.tom_id,
                body_path=str(asset.body_mesh_path),
                T_wo_meters=asset.T_wo,
                scale=scale,
                calyx_path=str(asset.calyx_mesh_path) if asset.calyx_mesh_path else None,
                calyx_in_mm=calyx_in_mm,
            )
        return projector

    def _build_camera_rays(self) -> o3d.core.Tensor:
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        uv1 = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3)
        dirs = (np.linalg.inv(self.K) @ uv1.T).T
        origins = np.zeros_like(dirs)
        rays = np.hstack([origins, dirs]).astype(np.float32)
        return o3d.core.Tensor(rays.reshape(self.height, self.width, 6))

    @staticmethod
    def _load_geometry_only(path: str, scale: float) -> o3d.geometry.TriangleMesh:
        raw = o3d.io.read_triangle_mesh(path)
        clean = o3d.geometry.TriangleMesh(raw.vertices, raw.triangles)
        clean.scale(scale, center=np.zeros(3))
        return clean

    def add_instance(
        self,
        tom_id: str,
        body_path: str,
        T_wo_meters: np.ndarray,
        scale: float = 0.985,
        calyx_path: Optional[str] = None,
        calyx_in_mm: bool = True,
    ) -> None:
        idx = len(self.instances) + 1
        mesh = self._load_geometry_only(body_path, scale)

        calyx = None
        if calyx_path is not None:
            calyx = self._load_geometry_only(calyx_path, 1.0)  # Load calyx without scaling first
            calyx_scale = (scale / 1000.0) if calyx_in_mm else scale
            calyx.scale(calyx_scale, center=np.zeros(3))

        self.instances[tom_id] = TomatoInstance(
            tom_id=tom_id,
            instance_idx=idx,
            body_mesh=mesh,
            T_wo=np.asarray(T_wo_meters, dtype=np.float64),
            calyx_mesh=calyx,
            calyx_idx=-idx,
        )

    @staticmethod
    def _to_camera_t_mesh(
        mesh: o3d.geometry.TriangleMesh, T_co: np.ndarray
    ) -> o3d.t.geometry.TriangleMesh:
        m = o3d.geometry.TriangleMesh(mesh)
        m.transform(T_co)
        return o3d.t.geometry.TriangleMesh.from_legacy(m)

    def project_scene(self, T_cw_meters: np.ndarray) -> ProjectionOutput:
        joint_scene = o3d.t.geometry.RaycastingScene()
        geom_id_to_label: Dict[int, int] = {}
        amodal_masks: Dict[str, np.ndarray] = {}
        in_frame_frac: Dict[str, float] = {}

        for tom_id, inst in self.instances.items():
            T_co = T_cw_meters @ inst.T_wo

            # Fraction of body mesh vertices projecting inside the image (prevents border-sliver false positives)
            verts = np.asarray(inst.body_mesh.vertices)
            verts_c = verts @ T_co[:3, :3].T + T_co[:3, 3]
            z = verts_c[:, 2]
            valid_z = z > 1e-4
            in_bounds = np.zeros(len(verts), dtype=bool)
            if valid_z.any():
                uv = verts_c[valid_z] @ self.K.T
                u = uv[:, 0] / uv[:, 2]
                v = uv[:, 1] / uv[:, 2]
                in_bounds[valid_z] = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
            in_frame_frac[tom_id] = float(in_bounds.mean()) if len(verts) > 0 else 0.0

            t_body = self._to_camera_t_mesh(inst.body_mesh, T_co)
            gid_body = joint_scene.add_triangles(t_body)
            geom_id_to_label[gid_body] = inst.instance_idx

            solo_scene = o3d.t.geometry.RaycastingScene()
            solo_scene.add_triangles(t_body)
            solo_ans = solo_scene.cast_rays(self._rays)
            amodal_masks[tom_id] = np.isfinite(solo_ans["t_hit"].numpy())

            if inst.calyx_mesh is not None and inst.calyx_idx is not None:
                t_calyx = self._to_camera_t_mesh(inst.calyx_mesh, T_co)
                gid_cal = joint_scene.add_triangles(t_calyx)
                geom_id_to_label[gid_cal] = inst.calyx_idx

        ans = joint_scene.cast_rays(self._rays)
        t_hit = ans["t_hit"].numpy()
        raw_gids = ans["geometry_ids"].numpy()

        instance_map = np.zeros((self.height, self.width), dtype=np.int32)
        for gid, label in geom_id_to_label.items():
            instance_map[raw_gids == gid] = label

        visible_masks: Dict[str, np.ndarray] = {}
        visible_body_masks: Dict[str, np.ndarray] = {}
        visibility: Dict[str, float] = {}
        for tom_id, inst in self.instances.items():
            body_vis = instance_map == inst.instance_idx
            cal_vis = (
                (instance_map == inst.calyx_idx)
                if inst.calyx_idx is not None
                else np.zeros_like(body_vis)
            )
            visible_masks[tom_id] = body_vis | cal_vis
            visible_body_masks[tom_id] = body_vis
            amodal_area = float(amodal_masks[tom_id].sum())
            onscreen_vis = float(body_vis.sum()) / amodal_area if amodal_area > 0 else 0.0
            visibility[tom_id] = onscreen_vis * in_frame_frac[tom_id]

        return ProjectionOutput(
            instance_map=instance_map,
            depth_buffer=t_hit,
            amodal_masks=amodal_masks,
            visible_masks=visible_masks,
            visible_body_masks=visible_body_masks,
            visibility=visibility,
        )