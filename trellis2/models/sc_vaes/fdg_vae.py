from typing import *
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...modules import sparse as sp
from .sparse_unet_vae import (
    SparseResBlock3d,
    SparseConvNeXtBlock3d,
    
    SparseResBlockDownsample3d,
    SparseResBlockUpsample3d,
    SparseResBlockS2C3d,
    SparseResBlockC2S3d,
)
from .sparse_unet_vae import (
    SparseUnetVaeEncoder,
    SparseUnetVaeDecoder,
)
from ...representations import Mesh
try:
    from o_voxel.convert import flexible_dual_grid_to_mesh
except ImportError:
    flexible_dual_grid_to_mesh = None


def _voxel_fallback_mesh(coords: torch.Tensor, intersected: torch.Tensor, resolution: int, max_voxels: int = 20000) -> Mesh:
    occupied = intersected.bool().any(dim=-1) if intersected.numel() else torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
    coords = coords[occupied]
    if coords.shape[0] == 0:
        coords = torch.zeros((1, 3), dtype=torch.int32, device=intersected.device)
    coords = coords[:max_voxels].float().cpu()
    size = 1.0 / float(resolution)
    base = coords * size - 0.5
    corners = torch.tensor([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=torch.float32) * size
    cube_faces = torch.tensor([
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3],
        [3, 7, 4], [3, 4, 0],
    ], dtype=torch.int32)
    vertices = (base[:, None, :] + corners[None, :, :]).reshape(-1, 3)
    offsets = (torch.arange(coords.shape[0], dtype=torch.int32) * 8)[:, None, None]
    faces = (cube_faces[None, :, :] + offsets).reshape(-1, 3)
    return Mesh(vertices, faces)


class FlexiDualGridVaeEncoder(SparseUnetVaeEncoder):
    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__(
            6,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            down_block_type,
            block_args,
            use_fp16,
        )
        
    def forward(self, vertices: sp.SparseTensor, intersected: sp.SparseTensor, sample_posterior=False, return_raw=False):
        x = vertices.replace(torch.cat([
            vertices.feats - 0.5,
            intersected.feats.float() - 0.5,
        ], dim=1))
        return super().forward(x, sample_posterior, return_raw)
    
    
class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    def __init__(
        self,
        resolution: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        voxel_margin: float = 0.5,
        use_fp16: bool = False,
    ):
        self.resolution = resolution
        self.voxel_margin = voxel_margin
        
        super().__init__(
            7,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            up_block_type,
            block_args,
            use_fp16,
        )

    def set_resolution(self, resolution: int) -> None:
        self.resolution = resolution
        
    def forward(self, x: sp.SparseTensor, gt_intersected: sp.SparseTensor = None, **kwargs):
        use_voxel_fallback = flexible_dual_grid_to_mesh is None and os.environ.get("TRELLIS_MESH_FALLBACK") == "voxel"
        if flexible_dual_grid_to_mesh is None and not use_voxel_fallback:
            raise RuntimeError("o_voxel is required to decode FlexiDualGridVaeDecoder meshes and is not available on Metal.")
        decoded = super().forward(x, **kwargs)
        if self.training:
            if use_voxel_fallback:
                raise RuntimeError("TRELLIS_MESH_FALLBACK=voxel only supports inference.")
            h, subs_gt, subs = decoded
            vertices = h.replace((1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
            intersected_logits = h.replace(h.feats[..., 3:6])
            quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
            mesh = [Mesh(*flexible_dual_grid_to_mesh(
                v.coords[:, 1:], v.feats, i.feats, q.feats,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=self.resolution,
                train=True
            )) for v, i, q in zip(vertices, gt_intersected, quad_lerp)]
            return mesh, vertices, intersected_logits, subs_gt, subs
        else:
            out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
            h = out_list[0]
            vertices = h.replace((1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
            intersected = h.replace(h.feats[..., 3:6] > 0)
            quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))
            if use_voxel_fallback:
                max_voxels = int(os.environ.get("TRELLIS_VOXEL_FALLBACK_MAX", "20000"))
                mesh = [_voxel_fallback_mesh(i.coords[:, 1:], i.feats, self.resolution, max_voxels=max_voxels) for i in intersected]
            else:
                mesh = [Mesh(*flexible_dual_grid_to_mesh(
                    v.coords[:, 1:], v.feats, i.feats, q.feats,
                    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                    grid_size=self.resolution,
                    train=False
                )) for v, i, q in zip(vertices, intersected, quad_lerp)]
            out_list[0] = mesh
            return out_list[0] if len(out_list) == 1 else tuple(out_list)
