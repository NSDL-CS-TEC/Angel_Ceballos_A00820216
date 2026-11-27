from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import json
import logging
import numpy as np
from natsort import natsorted

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: Tuple[float, ...]

    @property
    def K(self) -> np.ndarray:
        """Builds the 3x3 pinhole intrinsics matrix from COLMAP camera params."""
        if self.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            fx = fy = self.params[0]
            cx, cy = self.params[1], self.params[2]
        elif self.model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"}:
            fx, fy, cx, cy = self.params[0], self.params[1], self.params[2], self.params[3]
        else:
            raise ValueError(f"Unsupported COLMAP camera model: {self.model}")

        return np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class ViewFrame:
    frame_id: str
    camera_id: int
    rgb_path: Path
    depth_path: Path
    T_cw: np.ndarray  # (4, 4) World -> Camera (meters)
    T_wc: np.ndarray  # (4, 4) Camera -> World (meters)

    @property
    def center_w(self) -> np.ndarray:
        return self.T_wc[:3, 3]


@dataclass(frozen=True)
class TomatoAsset:
    tom_id: str
    body_mesh_path: Path
    calyx_mesh_path: Optional[Path]
    T_wo: np.ndarray  # (4, 4) Object -> World (meters)


@dataclass(frozen=True)
class LoadedScene:
    scene_dir: Path
    cameras: Dict[int, ColmapCamera]
    views: List[ViewFrame]
    assets: List[TomatoAsset]

    def get_camera(self, view: ViewFrame) -> ColmapCamera:
        return self.cameras[view.camera_id]

    @staticmethod
    def relative_pose(T_cw_src: np.ndarray, T_cw_dst: np.ndarray) -> np.ndarray:
        """Computes T_{src -> dst} = T_cw_dst @ inv(T_cw_src)."""
        R_src = T_cw_src[:3, :3]
        t_src = T_cw_src[:3, 3]
        T_wc_src = np.eye(4, dtype=np.float64)
        T_wc_src[:3, :3] = R_src.T
        T_wc_src[:3, 3] = -R_src.T @ t_src
        return T_cw_dst @ T_wc_src


class SceneLoader:
    """Loads and validates COLMAP calibration/poses, views, and GT tomato assets."""

    def __init__(self, scene_dir: Union[Path, str]) -> None:
        self.scene_dir = Path(scene_dir)
        if not self.scene_dir.is_dir():
            raise FileNotFoundError(f"Scene directory not found: {self.scene_dir}")

    @staticmethod
    def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
        qw, qx, qy, qz = qvec
        return np.array(
            [
                [1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
                [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qx * qw],
                [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx * qx - 2 * qy * qy],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _validate_se3(mat: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.shape != (4, 4):
            raise ValueError(f"{name} must have shape (4, 4), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values")
        return arr

    @staticmethod
    def _single_image_path(folder: Path) -> Path:
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing image folder: {folder}")
        files = natsorted(
            [p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        if not files:
            raise FileNotFoundError(f"No images found in {folder}")
        if len(files) > 1:
            logger.warning("Multiple images in %s; using %s", folder, files[0].name)
        return files[0]

    def _load_bad_frame_ids(self, bad_frames_filename: str = "bad_frames.json") -> Set[str]:
        bad_path = self.scene_dir / bad_frames_filename
        if not bad_path.is_file():
            return set()
        with bad_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        bad_ids = {Path(fp).stem for fp in payload.get("filepaths", [])}
        logger.info("Loaded %d bad frame IDs to exclude from %s", len(bad_ids), bad_path.name)
        return bad_ids

    def load_colmap_cameras(self, colmap_dir: Path) -> Dict[int, ColmapCamera]:
        cameras_txt = colmap_dir / "cameras.txt"
        if not cameras_txt.is_file():
            raise FileNotFoundError(f"Missing {cameras_txt}")

        cams: Dict[int, ColmapCamera] = {}
        with cameras_txt.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                p = s.split()
                cam_id = int(p[0])
                cams[cam_id] = ColmapCamera(
                    camera_id=cam_id,
                    model=p[1],
                    width=int(p[2]),
                    height=int(p[3]),
                    params=tuple(float(v) for v in p[4:]),
                )
        logger.info("Parsed %d COLMAP cameras", len(cams))
        return cams

    def load_colmap_views(
        self,
        colmap_dir: Path,
        camera_prefix: str = "left",
        rgb_dir: Union[Path, str] = Path("stereo/imgs/left"),
        depth_dir: Union[Path, str] = Path("stereo/depth"),
    ) -> List[ViewFrame]:
        images_txt = colmap_dir / "images.txt"
        if not images_txt.is_file():
            raise FileNotFoundError(f"Missing {images_txt}")

        rgb_root = self.scene_dir / rgb_dir
        depth_root = self.scene_dir / depth_dir

        raw_records = []
        with images_txt.open("r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

        # COLMAP images.txt stores 2 lines per image (pose line, then 2D points line)
        for idx in range(0, len(lines), 2):
            p = lines[idx].split()
            if len(p) < 10:
                continue
            name = p[9]
            if camera_prefix and camera_prefix not in name:
                continue

            qvec = np.array([float(v) for v in p[1:5]], dtype=np.float64)
            tvec = np.array([float(v) for v in p[5:8]], dtype=np.float64)
            cam_id = int(p[8])

            R_cw = self._qvec2rotmat(qvec)
            T_cw = np.eye(4, dtype=np.float64)
            T_cw[:3, :3] = R_cw
            T_cw[:3, 3] = tvec

            T_wc = np.eye(4, dtype=np.float64)
            T_wc[:3, :3] = R_cw.T
            T_wc[:3, 3] = -R_cw.T @ tvec

            raw_records.append((name, cam_id, T_cw, T_wc))

        bad_frame_ids = self._load_bad_frame_ids()

        views: List[ViewFrame] = []
        for name, cam_id, T_cw, T_wc in natsorted(raw_records, key=lambda r: r[0]):
            frame_id = Path(name).stem
            if frame_id in bad_frame_ids:
                continue

            rgb_path = rgb_root / f"{frame_id}.png"
            depth_path = depth_root / f"{frame_id}.png"

            if not rgb_path.is_file() or not depth_path.is_file():
                logger.warning("Missing RGB or depth for frame %s; skipping", frame_id)
                continue

            views.append(
                ViewFrame(
                    frame_id=frame_id,
                    camera_id=cam_id,
                    rgb_path=rgb_path,
                    depth_path=depth_path,
                    T_cw=T_cw,
                    T_wc=T_wc,
                )
            )
        logger.info("Loaded %d '%s' views from %s", len(views), camera_prefix, rgb_root)
        return views

    def load_tomato_assets(
        self, report_filename: str = "optimization_report.json", translation_in_mm: bool = False
    ) -> List[TomatoAsset]:
        report_path = self.scene_dir / report_filename
        if not report_path.is_file():
            raise FileNotFoundError(f"Optimization report not found: {report_path}")

        with report_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        assets: List[TomatoAsset] = []
        for tom_id, payload in natsorted(raw.items()):
            if "final_T_wo" not in payload:
                logger.warning("Skipping %s: missing 'final_T_wo'", tom_id)
                continue

            T_wo = self._validate_se3(payload["final_T_wo"], f"{tom_id}.final_T_wo")
            if translation_in_mm:
                T_wo[:3, 3] /= 1000.0

            num = tom_id.split("_")[-1]
            model_dir = self.scene_dir / "models" / f"m{num}"
            body_path = model_dir / "model" / "mesh.obj"
            if not body_path.is_file():
                raise FileNotFoundError(f"Body mesh missing for {tom_id}: {body_path}")

            calyx_candidate = model_dir / "calyx" / "calyx_mesh.obj"
            calyx_path = calyx_candidate if calyx_candidate.is_file() else None

            assets.append(
                TomatoAsset(
                    tom_id=tom_id,
                    body_mesh_path=body_path,
                    calyx_mesh_path=calyx_path,
                    T_wo=T_wo,
                )
            )

        if not assets:
            raise ValueError(f"No valid tomato assets loaded from {report_path}")
        logger.info("Loaded %d tomato assets", len(assets))
        return assets

    def load_scene(
        self,
        colmap_rel_path: Union[Path, str] = Path("stereo/sparse/0_txt"),
        camera_prefix: str = "left",
        report_filename: str = "optimization_report.json",
        translation_in_mm: bool = False,
    ) -> LoadedScene:
        colmap_dir = self.scene_dir / colmap_rel_path
        cameras = self.load_colmap_cameras(colmap_dir)
        views = self.load_colmap_views(colmap_dir, camera_prefix=camera_prefix)
        assets = self.load_tomato_assets(
            report_filename=report_filename,
            translation_in_mm=translation_in_mm,
        )
        return LoadedScene(
            scene_dir=self.scene_dir,
            cameras=cameras,
            views=views,
            assets=assets,
        )