import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


def _apply_fg_color_jitter(
    rgb: torch.Tensor,
    n_views: int = 1,
    jitter_p: float = 0.75,
    max_hue_deg: float = 55.0,
    gray_p: float = 0.15,
    noise_std: float = 0.02,
) -> torch.Tensor:
    """
    GPU-vectorized color-space augmentation applied ONLY to non-black foreground
    pixels so masked background stays strictly 0.0:
      - Window-consistent (shared across all N views of the same tomato):
        hue rotation (+/-55 deg), base brightness (0.65-1.35), saturation (0.4-1.5),
        and random grayscale (p=0.15).
      - Per-view (independent across views to simulate auto-exposure & shadows):
        mild exposure (0.85-1.15), contrast (0.80-1.20), and Gaussian noise (std=0.02).
    Args:
        rgb: (B*N, 3, H, W) float32 tensor in [0, 1]
        n_views: number of consecutive views belonging to each sample window
    """
    bsz = rgb.shape[0]
    device = rgb.device
    dtype = rgb.dtype
    fg_mask = (rgb.sum(dim=1, keepdim=True) > 1e-4).to(dtype)  # (B*N, 1, H, W)

    n_views = max(1, int(n_views))
    num_win = bsz // n_views if (bsz % n_views == 0) else bsz
    rep = bsz // num_win

    # 1. Window-consistent hue rotation around k = [1, 1, 1] / sqrt(3)
    max_rad = math.radians(max_hue_deg)
    angles_w = torch.empty(num_win, device=device, dtype=dtype).uniform_(-max_rad, max_rad)
    angles = angles_w.repeat_interleave(rep, dim=0)
    cos_a = torch.cos(angles).view(bsz, 1, 1)
    sin_a = torch.sin(angles).view(bsz, 1, 1)

    eye = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    kkT = torch.full((1, 3, 3), 1.0 / 3.0, device=device, dtype=dtype)
    k_cross = torch.tensor(
        [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]],
        device=device,
        dtype=dtype,
    ).unsqueeze(0) / math.sqrt(3.0)
    R_hue = cos_a * eye + (1.0 - cos_a) * kkT + sin_a * k_cross  # (B*N, 3, 3)

    x = torch.einsum("bij,bjhw->bihw", R_hue, rgb)

    # 2. Window-consistent base brightness & saturation + mild per-view exposure/contrast
    bright_win = torch.empty(num_win, 1, 1, 1, device=device, dtype=dtype).uniform_(0.65, 1.35).repeat_interleave(rep, dim=0)
    sat_win = torch.empty(num_win, 1, 1, 1, device=device, dtype=dtype).uniform_(0.40, 1.50).repeat_interleave(rep, dim=0)
    exp_view = torch.empty(bsz, 1, 1, 1, device=device, dtype=dtype).uniform_(0.85, 1.15)
    contrast_view = torch.empty(bsz, 1, 1, 1, device=device, dtype=dtype).uniform_(0.80, 1.20)

    x = x * bright_win * exp_view
    fg_count = fg_mask.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    fg_mean = (x * fg_mask).sum(dim=(2, 3), keepdim=True) / fg_count
    x = fg_mean + contrast_view * (x - fg_mean)

    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = gray + sat_win * (x - gray)

    # 3. Window-consistent random grayscale (p=0.15)
    if gray_p > 0.0:
        is_gray_w = (torch.rand(num_win, 1, 1, 1, device=device) < gray_p).to(dtype)
        is_gray = is_gray_w.repeat_interleave(rep, dim=0)
        x = x * (1.0 - is_gray) + gray.expand_as(x) * is_gray

    # 4. Per-view mild Gaussian sensor noise
    if noise_std > 0.0:
        x = x + torch.randn_like(x) * noise_std

    out = x.clamp(0.0, 1.0) * fg_mask
    if jitter_p < 1.0:
        apply_w = (torch.rand(num_win, 1, 1, 1, device=device) < jitter_p).to(dtype)
        apply_mask = apply_w.repeat_interleave(rep, dim=0)
        return out * apply_mask + rgb * (1.0 - apply_mask)
    return out


class VisualStream(nn.Module):
    """
    ImageNet-pretrained ResNet-18 adapted for 64x64 or 128x128 masked RGB crops:
    - Keeps maxpool bypassed so 64x64 lands on 4x4 and 128x128 lands on 8x8 at layer4.
    - spatial_grid=4 (default for 64x64): Conv2d(512, 32, 1) -> 32 x 4 x 4 = 512-d.
    - spatial_grid=8 (for 128x128): preserves the full 8x8 spatial layout all the way
      to the final projection via Conv2d(512, 16, 1) -> 16 x 8 x 8 = 1024-d -> out_dim.
    - Fuses visual features with 4D camera-ray bounding box metadata (bbox_rays).
    """

    def __init__(
        self,
        out_dim: int = 128,
        pretrained: bool = True,
        color_jitter: bool = True,
        spatial_grid: int = 4,
    ) -> None:
        super().__init__()
        self.color_jitter = color_jitter
        self.spatial_grid = spatial_grid
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        backbone.maxpool = nn.Identity()
        backbone.avgpool = nn.Identity()
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Preserve 4x4 (32*16 = 512-d) or 8x8 (16*64 = 1024-d) spatial grid into self.proj
        head_ch = 32 if spatial_grid <= 4 else 16
        flat_dim = head_ch * spatial_grid * spatial_grid
        self.spatial_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((spatial_grid, spatial_grid)),
            nn.Conv2d(512, head_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_ch),
            nn.GELU(),
            nn.Flatten(start_dim=1),
        )

        self.ray_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(flat_dim + 32, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def _forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        return x  # (B, 512, 4, 4) for 64x64; (B, 512, 8, 8) for 128x128

    def forward(
        self, rgb: torch.Tensor, bbox_rays: torch.Tensor, n_views: int = 1
    ) -> torch.Tensor:
        if self.training and self.color_jitter:
            rgb = _apply_fg_color_jitter(rgb, n_views=n_views)
        x = (rgb - self.img_mean) / self.img_std
        f_map = self._forward_backbone(x)
        f_img = self.spatial_head(f_map)
        f_ray = self.ray_mlp(bbox_rays)
        return self.proj(torch.cat([f_img, f_ray], dim=-1))


class PointNetStream(nn.Module):
    """
    Centroid-centered PointNet encoder on local 3D depth points (M=256 or 512).
    When p_bar_override is supplied (Multi-View), centers all N views around the
    shared multi-view centroid p_bar_global so cross-view 3D extents (left vs.
    right cheeks) are preserved directly in point coordinates.
    """

    def __init__(self, out_dim: int = 128, jitter_std_mm: float = 1.5) -> None:
        super().__init__()
        self.jitter_std_mm = jitter_std_mm
        self.pt_mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(256 + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        pcd_cN: torch.Tensor,
        p_bar_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pcd_cN: (B, M, 3) points in reference camera frame C_N (mm)
            p_bar_override: optional (B, 3) shared centroid in C_N (mm)
        Returns:
            f_geo: (B, out_dim) geometric feature
            p_bar: (B, 3) centroid used for centering (mm)
        """
        p_bar = p_bar_override if p_bar_override is not None else pcd_cN.mean(dim=1)
        pts_centered = pcd_cN - p_bar.unsqueeze(1)

        if self.training and self.jitter_std_mm > 0.0:
            pts_centered = pts_centered + torch.randn_like(pts_centered) * self.jitter_std_mm

        pts_norm = pts_centered / 50.0
        pt_feats = self.pt_mlp(pts_norm)  # (B, M, 256)
        global_feat = pt_feats.max(dim=1).values  # (B, 256)

        p_bar_m = p_bar / 1000.0
        f_geo = self.proj(torch.cat([global_feat, p_bar_m], dim=-1))
        return f_geo, p_bar


class TwoStreamEncoder(nn.Module):
    """
    Reusable Two-Stream Late-Fusion Encoder (Visual + Geometric) with
    mutually exclusive Modality Dropout (p=0.15) during training.
    """

    def __init__(
        self,
        stream_dim: int = 128,
        fused_dim: int = 128,
        modality_drop_p: float = 0.15,
        fusion_dropout: float = 0.20,
        pretrained_resnet: bool = True,
        color_jitter: bool = True,
        spatial_grid: int = 4,
        jitter_std_mm: float = 1.5,
    ) -> None:
        super().__init__()
        self.modality_drop_p = modality_drop_p
        self.visual = VisualStream(
            out_dim=stream_dim,
            pretrained=pretrained_resnet,
            color_jitter=color_jitter,
            spatial_grid=spatial_grid,
        )
        self.geometric = PointNetStream(out_dim=stream_dim, jitter_std_mm=jitter_std_mm)
        self.fusion = nn.Sequential(
            nn.Linear(stream_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(256, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.GELU(),
        )

    def forward(
        self,
        rgb: torch.Tensor,
        bbox_rays: torch.Tensor,
        pcd_cN: torch.Tensor,
        n_views: int = 1,
        p_bar_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_vis = self.visual(rgb, bbox_rays, n_views=n_views)
        f_geo, p_bar = self.geometric(pcd_cN, p_bar_override=p_bar_override)

        if self.training and self.modality_drop_p > 0.0:
            bsz = f_vis.shape[0]
            u = torch.rand(bsz, 1, device=f_vis.device)
            half_p = 0.5 * self.modality_drop_p
            drop_vis = (u < half_p).to(f_vis.dtype)
            drop_geo = ((u >= half_p) & (u < self.modality_drop_p)).to(f_geo.dtype)
            f_vis = f_vis * (1.0 - drop_vis)
            f_geo = f_geo * (1.0 - drop_geo)

        fused = self.fusion(torch.cat([f_vis, f_geo], dim=-1))
        return fused, p_bar


class PoseRegressionHeads(nn.Module):
    """
    Shared 12-parameter pedicel-aligned regression heads used by both N=1 and N=5 models:
      - dt_mm: residual translation relative to centroid anchor p_bar
      - r6d: 6D rotation (bias initialized to orthonormal identity)
      - dims_mm: strictly positive OBB dimensions via softplus + 1.0 (bias init ~45 mm)
      - bbox_offset_mm: body OBB center offset in canonical frame
    """

    def __init__(self, in_dim: int = 128) -> None:
        super().__init__()
        self.head_dt = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.head_r6d = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 6),
        )
        self.head_dims = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )
        self.head_offset = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

        # Initialize dims head bias so F.softplus(bias) + 1.0 ~= 45.0 mm
        init_bias = math.log(math.expm1(44.0))
        nn.init.constant_(self.head_dims[-1].bias, init_bias)

        # Initialize r6d head bias to valid orthonormal identity [1, 0, 0, 0, 1, 0]
        with torch.no_grad():
            self.head_r6d[-1].bias.copy_(
                torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
            )

    def forward(
        self, feat: torch.Tensor, p_bar_anchor: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        dt_mm = self.head_dt(feat)
        t_mm = p_bar_anchor + dt_mm
        r6d = self.head_r6d(feat)
        dims_mm = F.softplus(self.head_dims(feat)) + 1.0
        bbox_offset_mm = self.head_offset(feat)

        return {
            "t_mm": t_mm,
            "dt_mm": dt_mm,
            "r6d": r6d,
            "dims_mm": dims_mm,
            "bbox_offset_mm": bbox_offset_mm,
        }


class SingleShotTwoStreamNet(nn.Module):
    """
    Single-Shot (N=1) Two-Stream Baseline on frame C_N.
    """

    def __init__(
        self,
        fused_dim: int = 128,
        modality_drop_p: float = 0.15,
        fusion_dropout: float = 0.20,
        pretrained_resnet: bool = True,
        color_jitter: bool = True,
        spatial_grid: int = 4,
        jitter_std_mm: float = 1.5,
    ) -> None:
        super().__init__()
        self.encoder = TwoStreamEncoder(
            stream_dim=128,
            fused_dim=fused_dim,
            modality_drop_p=modality_drop_p,
            fusion_dropout=fusion_dropout,
            pretrained_resnet=pretrained_resnet,
            color_jitter=color_jitter,
            spatial_grid=spatial_grid,
            jitter_std_mm=jitter_std_mm,
        )
        self.heads = PoseRegressionHeads(in_dim=fused_dim)

    def param_groups(
        self, lr: float, backbone_lr_scale: float = 0.33
    ) -> List[Dict[str, object]]:
        """Separates pretrained ResNet-18 backbone params for differential LR."""
        backbone_params = list(self.encoder.visual.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        other_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr * backbone_lr_scale},
            {"params": other_params, "lr": lr},
        ]

    def forward(
        self, rgb: torch.Tensor, bbox_rays: torch.Tensor, pcd_cN: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        feat, p_bar = self.encoder(rgb, bbox_rays, pcd_cN, n_views=1)
        return self.heads(feat, p_bar)


class MultiViewTwoStreamNet(nn.Module):
    """
    Multi-View (N-view) Two-Stream Late-Fusion Transformer:
    1. Computes the shared multi-view 3D centroid p_bar_global across all N views in C_N
       so every view's PointNet operates in the same tomato-centered 3D frame.
    2. Encodes each view via weight-shared TwoStreamEncoder -> (B, N, D).
    3. Adds relative-pose positional embedding phi_pos(tau_iN) and a learned
       context/reference role embedding.
    4. Runs a Pre-LN TransformerEncoder across the N view tokens.
    5. Reads out the updated reference token C_N (index -1) into PoseRegressionHeads,
       anchored to p_bar_global (or reference-view centroid).
    """

    def __init__(
        self,
        fused_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        transformer_dropout: float = 0.15,
        modality_drop_p: float = 0.15,
        fusion_dropout: float = 0.20,
        pretrained_resnet: bool = True,
        color_jitter: bool = True,
        spatial_grid: int = 4,
        jitter_std_mm: float = 1.5,
        use_pose_pe: bool = True,
        anchor_mode: str = "mean",
    ) -> None:
        super().__init__()
        if anchor_mode not in ("mean", "ref"):
            raise ValueError(f"anchor_mode must be 'mean' or 'ref', got {anchor_mode}")
        self.fused_dim = fused_dim
        self.use_pose_pe = use_pose_pe
        self.anchor_mode = anchor_mode

        self.encoder = TwoStreamEncoder(
            stream_dim=128,
            fused_dim=fused_dim,
            modality_drop_p=modality_drop_p,
            fusion_dropout=fusion_dropout,
            pretrained_resnet=pretrained_resnet,
            color_jitter=color_jitter,
            spatial_grid=spatial_grid,
            jitter_std_mm=jitter_std_mm,
        )

        # Relative pose positional embedding phi_pos(tau_iN): [t_iN_mm / 100, r6d] -> fused_dim
        self.pose_pe = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, fused_dim),
            nn.LayerNorm(fused_dim),
        )
        # Learned view-role embedding: 0 = context view, 1 = reference anchor C_N
        self.role_embed = nn.Embedding(2, fused_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=fused_dim,
            nhead=num_heads,
            dim_feedforward=fused_dim * 2,
            dropout=transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(fused_dim),
        )
        self.heads = PoseRegressionHeads(in_dim=fused_dim)

    def param_groups(
        self, lr: float, backbone_lr_scale: float = 0.33
    ) -> List[Dict[str, object]]:
        """Separates pretrained ResNet-18 backbone params for differential LR."""
        backbone_params = list(self.encoder.visual.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        other_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": backbone_params, "lr": lr * backbone_lr_scale},
            {"params": other_params, "lr": lr},
        ]

    def forward(
        self,
        rgb: torch.Tensor,
        bbox_rays: torch.Tensor,
        pcd_cN: torch.Tensor,
        tau_iN: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            rgb: (B, N, 3, H, W)
            bbox_rays: (B, N, 4)
            pcd_cN: (B, N, M, 3) points in reference camera frame C_N (mm)
            tau_iN: (B, N, 9) relative poses [t_iN_mm (3), r6d (6)]
        """
        bsz, n_views = rgb.shape[:2]
        m_pts = pcd_cN.shape[2]

        # Shared multi-view centroid in C_N so all N views share one tomato-centered 3D frame
        p_bar_global = pcd_cN.mean(dim=(1, 2))  # (B, 3)
        p_bar_flat_override = (
            p_bar_global.unsqueeze(1).expand(bsz, n_views, 3).reshape(bsz * n_views, 3)
        )

        # Fold (B, N) -> (B*N) for weight-shared per-view encoding
        rgb_flat = rgb.reshape(bsz * n_views, 3, rgb.shape[3], rgb.shape[4])
        bbox_flat = bbox_rays.reshape(bsz * n_views, 4)
        pcd_flat = pcd_cN.reshape(bsz * n_views, m_pts, 3)

        feat_flat, _ = self.encoder(
            rgb_flat,
            bbox_flat,
            pcd_flat,
            n_views=n_views,
            p_bar_override=p_bar_flat_override,
        )
        tokens = feat_flat.view(bsz, n_views, self.fused_dim)

        # Add relative pose positional embedding phi_pos(tau_iN)
        if self.use_pose_pe:
            tau_scaled = torch.cat([tau_iN[..., :3] / 100.0, tau_iN[..., 3:]], dim=-1)
            tokens = tokens + self.pose_pe(tau_scaled)

        # Mark context views (0) vs reference anchor C_N (1 at idx -1)
        role_ids = torch.zeros(n_views, dtype=torch.long, device=rgb.device)
        role_ids[-1] = 1
        tokens = tokens + self.role_embed(role_ids).unsqueeze(0)

        # Multi-view self-attention across all N view tokens
        tokens = self.transformer(tokens)
        feat_ref = tokens[:, -1]  # (B, fused_dim)

        # Centroid anchor in C_N: shared multi-view mean or reference view C_N
        p_bar_anchor = p_bar_global if self.anchor_mode == "mean" else pcd_cN[:, -1].mean(dim=1)
        return self.heads(feat_ref, p_bar_anchor)