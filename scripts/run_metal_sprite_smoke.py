#!/usr/bin/env python3
import argparse
import os
import time

import torch
import trimesh
from PIL import Image

from trellis2.modules.sparse import SparseTensor
from trellis2.pipelines import Trellis2ImageTo3DPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run a minimal TRELLIS.2 sprite smoke test on macOS MPS.")
    parser.add_argument("--input", required=True, help="Alpha-masked input PNG.")
    parser.add_argument("--output", required=True, help="Output GLB path.")
    parser.add_argument("--latent-limit", type=int, default=1024, help="Shape latent token subset to decode.")
    parser.add_argument("--sparse-steps", type=int, default=1)
    parser.add_argument("--shape-steps", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TRELLIS_FAST_LOAD", "1")
    os.environ.setdefault("TRELLIS_DINOV3_FALLBACK", "hf:facebook/dinov2-large")
    os.environ.setdefault("TRELLIS_SKIP_REMBG", "1")
    os.environ.setdefault("TRELLIS_MESH_FALLBACK", "voxel")
    os.environ.setdefault("TRELLIS_VOXEL_FALLBACK_MAX", "5000")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "torch")
    os.environ.setdefault("SPARSE_CONV_BACKEND", "none")

    Trellis2ImageTo3DPipeline.model_names_to_load = [
        "sparse_structure_flow_model",
        "sparse_structure_decoder",
        "shape_slat_flow_model_512",
        "shape_slat_decoder",
    ]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}", flush=True)
    print("loading pipeline", flush=True)
    t0 = time.time()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.low_vram = True
    pipeline.to(device)
    print(f"loaded pipeline in {time.time() - t0:.1f}s", flush=True)

    image = Image.open(args.input).convert("RGBA")
    image = pipeline.preprocess_image(image)
    cond = pipeline.get_cond([image], 512)
    print(f"cond={tuple(cond['cond'].shape)} {cond['cond'].device}", flush=True)

    sampler = {
        "steps": args.sparse_steps,
        "guidance_strength": 1.0,
        "guidance_rescale": 0.0,
        "rescale_t": 1.0,
    }
    coords = pipeline.sample_sparse_structure(cond, 32, 1, sampler)
    print(f"coords={tuple(coords.shape)} {coords.device}", flush=True)

    shape_sampler = {
        "steps": args.shape_steps,
        "guidance_strength": 1.0,
        "guidance_rescale": 0.0,
        "rescale_t": 1.0,
    }
    slat = pipeline.sample_shape_slat(cond, pipeline.models["shape_slat_flow_model_512"], coords, shape_sampler)
    print(f"shape_slat={tuple(slat.feats.shape)} {slat.feats.device}", flush=True)

    limit = min(args.latent_limit, slat.feats.shape[0])
    slat_small = SparseTensor(
        feats=slat.feats[:limit],
        coords=slat.coords[:limit],
        shape=torch.Size([1, slat.feats.shape[1]]),
    )
    t0 = time.time()
    meshes, _ = pipeline.decode_shape_slat(slat_small, 512)
    mesh = meshes[0]
    print(f"decoded vertices={tuple(mesh.vertices.shape)} faces={tuple(mesh.faces.shape)} in {time.time() - t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    trimesh.Trimesh(
        vertices=mesh.vertices.cpu().numpy(),
        faces=mesh.faces.cpu().numpy(),
        process=False,
    ).export(args.output)
    print(f"exported {args.output} bytes={os.path.getsize(args.output)}", flush=True)


if __name__ == "__main__":
    main()
