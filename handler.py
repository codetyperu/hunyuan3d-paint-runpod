import base64
import gc
import gzip
import io
import os
import shutil
import sys
import tempfile
import time
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

VOLUME_ROOT = "/runpod-volume"
MANAGED_HF_CACHE = os.path.join(VOLUME_ROOT, "huggingface-cache", "hub")


def _resolve_writable_cache_root() -> str:
    if os.path.isdir(VOLUME_ROOT):
        candidate = os.path.join(VOLUME_ROOT, "huggingface")
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_test")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
            return candidate
        except OSError:
            pass
    fallback = os.environ.get("HF_HOME", "/tmp/huggingface")
    os.makedirs(fallback, exist_ok=True)
    return fallback


CACHE_ROOT = _resolve_writable_cache_root()
os.environ["HF_HOME"] = CACHE_ROOT
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["TORCH_HOME"] = os.path.join(CACHE_ROOT, "torch")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

os.chdir("/opt/Hunyuan3D-2.1")
for p in ("/opt/Hunyuan3D-2.1", "/opt/Hunyuan3D-2.1/hy3dpaint", "/opt/Hunyuan3D-2.1/hy3dshape"):
    if p not in sys.path:
        sys.path.insert(0, p)

# Stub `bpy` before importing hy3dpaint so headless container needs zero Blender/X11 dependencies
if "bpy" not in sys.modules:
    sys.modules["bpy"] = types.ModuleType("bpy")

try:
    from torchvision_fix import apply_fix

    apply_fix()
except Exception as exc:
    print(f"[hy3dpaint] torchvision_fix notice: {exc}", flush=True)

import huggingface_hub
import numpy as np
import requests
import runpod
import torch
import trimesh
from PIL import Image

MODEL_ID = os.environ.get("HUNYUAN_PAINT_MODEL_ID", "tencent/Hunyuan3D-2.1")
MAX_INLINE_GZIP_BYTES = int(os.environ.get("MAX_INLINE_GZIP_BYTES", str(6_500_000)))
WARM_READ_WORKERS = max(1, min(24, int(os.environ.get("WARM_READ_WORKERS", "12"))))

_PAINT_PIPE: Any = None
_BOOT_METRICS: Dict[str, Any] = {}
_JOBS_SERVED = 0


def _find_runpod_cached_snapshot(repo_id: str) -> Optional[str]:
    if "/" not in repo_id:
        return None
    org, name = repo_id.split("/", 1)
    snaps_dir = os.path.join(MANAGED_HF_CACHE, f"models--{org}--{name}", "snapshots")
    if os.path.isdir(snaps_dir):
        entries = [
            os.path.join(snaps_dir, d)
            for d in sorted(os.listdir(snaps_dir))
            if os.path.isdir(os.path.join(snaps_dir, d))
        ]
        if entries:
            return entries[-1]
    return None


def _warm_dir_to_ram(dirs: List[str]) -> Dict[str, Any]:
    t0 = time.time()
    seen = set()
    files: List[Tuple[str, int]] = []
    for root_dir in dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir, followlinks=True):
            # Only warm paintpbr subfolder, skip shape dit model.fp16.ckpt if unneeded
            if "hunyuan3d-dit" in dirpath:
                continue
            for fname in filenames:
                if not fname.endswith((".safetensors", ".bin", ".pt", ".pth", ".json")):
                    continue
                fpath = os.path.realpath(os.path.join(dirpath, fname))
                if fpath in seen or not os.path.isfile(fpath):
                    continue
                seen.add(fpath)
                try:
                    sz = os.path.getsize(fpath)
                except OSError:
                    continue
                if sz > 0:
                    files.append((fpath, sz))

    if not files:
        return {"files": 0, "gb": 0.0, "sec": 0.0, "mb_per_s": 0.0}

    files.sort(key=lambda x: x[1], reverse=True)
    chunk_size = 16 * 1024 * 1024

    def _read_file(path: str) -> int:
        total = 0
        with open(path, "rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                total += len(buf)
        return total

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=WARM_READ_WORKERS) as pool:
        for nbytes in pool.map(_read_file, [p for p, _ in files]):
            total_bytes += nbytes

    elapsed = max(0.01, time.time() - t0)
    gb = round(total_bytes / (1024**3), 2)
    mb_s = round((total_bytes / (1024**2)) / elapsed, 1)
    print(f"[hy3dpaint] Parallel RAM warm-read: {len(files)} files, {gb} GB in {elapsed:.2f}s ({mb_s} MB/s)", flush=True)
    return {"files": len(files), "gb": gb, "sec": round(elapsed, 2), "mb_per_s": mb_s}


def _install_headless_obj_to_glb_patch() -> None:
    """Replace Blender `bpy` OBJ->GLB converter with pure trimesh PBR glTF 2.0 exporter."""
    import DifferentiableRenderer.mesh_utils as mesh_utils_mod
    import textureGenPipeline as tgp_mod

    def _trimesh_convert_obj_to_glb(
        obj_path: str,
        glb_path: str,
        shade_type: str = "SMOOTH",
        auto_smooth_angle: float = 60,
        merge_vertices: bool = False,
        max_tex_dim: int = 2048,
    ) -> bool:
        base_path = os.path.splitext(obj_path)[0]
        loaded = trimesh.load(obj_path, force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)

        def _load_tex(suffix: str, mode: str = "RGB") -> Optional[Image.Image]:
            for ext in (".jpg", ".png", ".webp"):
                p = f"{base_path}{suffix}{ext}"
                if os.path.isfile(p):
                    im = Image.open(p).convert(mode)
                    if max(im.size) > max_tex_dim:
                        im = im.resize((max_tex_dim, max_tex_dim), Image.Resampling.LANCZOS)
                    return im
            return None

        albedo = _load_tex("", "RGB")
        metallic = _load_tex("_metallic", "L")
        roughness = _load_tex("_roughness", "L")
        normal = _load_tex("_normal", "RGB")

        mr_img = None
        if metallic is not None or roughness is not None:
            ref_sz = (albedo.size if albedo else (metallic.size if metallic else roughness.size))
            r_arr = np.array(roughness.resize(ref_sz, Image.Resampling.LANCZOS)) if roughness else np.full((ref_sz[1], ref_sz[0]), 200, dtype=np.uint8)
            m_arr = np.array(metallic.resize(ref_sz, Image.Resampling.LANCZOS)) if metallic else np.zeros((ref_sz[1], ref_sz[0]), dtype=np.uint8)
            z_arr = np.zeros_like(r_arr)
            # glTF 2.0 metallicRoughness packing: G = roughness, B = metallic
            mr_img = Image.fromarray(np.stack([z_arr, r_arr, m_arr], axis=-1), mode="RGB")

        pbr_mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=albedo,
            metallicRoughnessTexture=mr_img,
            normalTexture=normal,
            metallicFactor=1.0 if mr_img is not None else 0.05,
            roughnessFactor=1.0 if mr_img is not None else 0.7,
        )
        uv = getattr(loaded.visual, "uv", None)
        loaded.visual = trimesh.visual.TextureVisuals(uv=uv, material=pbr_mat)
        glb_bytes = loaded.export(file_type="glb")
        with open(glb_path, "wb") as f:
            f.write(glb_bytes)
        return True

    mesh_utils_mod.convert_obj_to_glb = _trimesh_convert_obj_to_glb
    tgp_mod.convert_obj_to_glb = _trimesh_convert_obj_to_glb
    print("[hy3dpaint] Installed pure-trimesh PBR OBJ->GLB exporter (zero Blender bloat)", flush=True)


def _install_fast_uv_patch() -> None:
    """Reuse existing valid UVs on GLB/OBJ meshes (0s CPU); cap raw untextured STL faces at 50k before xatlas."""
    import textureGenPipeline as tgp_mod
    import utils.uvwrap_utils as uvw_mod
    import xatlas

    def _smart_mesh_uv_wrap(mesh: Any) -> Any:
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)

        uv_existing = getattr(getattr(mesh, "visual", None), "uv", None)
        if (
            uv_existing is not None
            and len(uv_existing) == len(mesh.vertices)
            and len(mesh.vertices) > 0
            and float(np.ptp(uv_existing)) > 1e-4
        ):
            print(f"[hy3dpaint] Reusing existing UV map ({len(mesh.vertices)} verts, {len(mesh.faces)} faces) in 0.00s", flush=True)
            return mesh

        if len(mesh.faces) > 60_000:
            try:
                import fast_simplification

                t_s = time.time()
                v_new, f_new = fast_simplification.simplify(
                    np.asarray(mesh.vertices, dtype=np.float32),
                    np.asarray(mesh.faces, dtype=np.int32),
                    target_count=50_000,
                )
                mesh = trimesh.Trimesh(vertices=v_new, faces=f_new, process=True)
                print(f"[hy3dpaint] Simplified untextured mesh to {len(mesh.faces)} faces for fast UV wrap in {time.time() - t_s:.2f}s", flush=True)
            except Exception as exc:
                print(f"[hy3dpaint] fast_simplification skipped: {exc}", flush=True)

        t_uv = time.time()
        vmapping, indices, uvs = xatlas.parametrize(mesh.vertices, mesh.faces)
        mesh.vertices = mesh.vertices[vmapping]
        mesh.faces = indices
        mesh.visual = trimesh.visual.TextureVisuals(uv=uvs)
        print(f"[hy3dpaint] xatlas UV unwrap ({len(mesh.faces)} faces) done in {time.time() - t_uv:.2f}s", flush=True)
        return mesh

    uvw_mod.mesh_uv_wrap = _smart_mesh_uv_wrap
    tgp_mod.mesh_uv_wrap = _smart_mesh_uv_wrap


def _install_cached_snapshot_patch(cached_dir: Optional[str]) -> None:
    if not cached_dir or not os.path.isdir(cached_dir):
        return
    orig_snapshot_download = huggingface_hub.snapshot_download

    def _patched_snapshot_download(repo_id: str, *args, **kwargs):
        if repo_id in (MODEL_ID, cached_dir) or os.path.isdir(str(repo_id)):
            return cached_dir if repo_id == MODEL_ID else str(repo_id)
        cached_other = _find_runpod_cached_snapshot(str(repo_id))
        if cached_other:
            return cached_other
        return orig_snapshot_download(repo_id, *args, **kwargs)

    huggingface_hub.snapshot_download = _patched_snapshot_download


def get_paint_pipeline():
    global _PAINT_PIPE, _BOOT_METRICS
    if _PAINT_PIPE is None:
        t0 = time.time()
        cached_dir = _find_runpod_cached_snapshot(MODEL_ID)
        _install_cached_snapshot_patch(cached_dir)
        _install_headless_obj_to_glb_patch()
        _install_fast_uv_patch()
        baked_dino = "/opt/models/dinov2-giant"
        warm_dirs = [d for d in (cached_dir, baked_dino if os.path.isdir(baked_dino) else None) if d]
        warm_stats = _warm_dir_to_ram(warm_dirs)

        from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        t_load = time.time()
        max_views = int(os.environ.get("HUNYUAN_PAINT_VIEWS", "6"))
        res = int(os.environ.get("HUNYUAN_PAINT_RES", "512"))
        conf = Hunyuan3DPaintConfig(max_views, res)
        conf.multiview_cfg_path = "/opt/Hunyuan3D-2.1/hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
        conf.realesrgan_ckpt_path = "/opt/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        conf.multiview_pretrained_path = cached_dir if cached_dir else MODEL_ID
        if os.path.isdir(baked_dino):
            conf.dino_ckpt_path = baked_dino
        else:
            dino_cached = _find_runpod_cached_snapshot("facebook/dinov2-giant")
            if dino_cached:
                conf.dino_ckpt_path = dino_cached

        _PAINT_PIPE = Hunyuan3DPaintPipeline(conf)
        _BOOT_METRICS = {
            "warm_read": warm_stats,
            "load_sec": round(time.time() - t_load, 2),
            "total_boot_sec": round(time.time() - t0, 2),
            "cached_model_used": bool(cached_dir),
        }
        print(f"[hy3dpaint] Pipeline ready in {_BOOT_METRICS['total_boot_sec']}s", flush=True)
    return _PAINT_PIPE


def _download_or_decode_bytes(src: str) -> bytes:
    if not src or not isinstance(src, str):
        raise ValueError("Missing required input URL or base64 payload")
    if src.startswith(("http://", "https://")):
        r = requests.get(src, timeout=60)
        r.raise_for_status()
        return r.content
    if src.startswith("data:"):
        _, b64 = src.split(",", 1)
        return base64.b64decode(b64)
    return base64.b64decode(src)


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    global _JOBS_SERVED
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = job.get("id") or uuid.uuid4().hex
    _JOBS_SERVED += 1
    is_first_job = _JOBS_SERVED == 1

    if inp.get("warmup_only"):
        get_paint_pipeline()
        return {
            "ok": True,
            "engine": "hunyuan3d_paint_v2_1",
            "warmed": True,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            "elapsed_sec": round(time.time() - t_start, 2),
        }

    # Accept mesh via `mesh_gz_base64` or `mesh_url` or `mesh`
    mesh_ext = str(inp.get("mesh_format") or "glb").lower().lstrip(".")
    if mesh_ext not in ("glb", "stl", "obj", "ply"):
        mesh_ext = "glb"

    workdir = tempfile.mkdtemp(prefix=f"hy3dpaint_{job_id}_")
    try:
        in_mesh_path = os.path.join(workdir, f"input_mesh.{mesh_ext}")
        if inp.get("mesh_gz_base64"):
            raw_mesh = gzip.decompress(base64.b64decode(inp["mesh_gz_base64"]))
        else:
            raw_mesh = _download_or_decode_bytes(inp.get("mesh_url") or inp.get("mesh") or "")
        with open(in_mesh_path, "wb") as f:
            f.write(raw_mesh)

        # Normalize STL/PLY to GLB/OBJ cleanly if needed
        if mesh_ext in ("stl", "ply"):
            m_loaded = trimesh.load(in_mesh_path, force="mesh")
            norm_glb = os.path.join(workdir, "input_norm.glb")
            m_loaded.export(norm_glb)
            in_mesh_path = norm_glb

        img_bytes = _download_or_decode_bytes(inp.get("image") or inp.get("image_url") or "")
        in_img_path = os.path.join(workdir, "ref_image.png")
        im = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        im.save(in_img_path)

        use_remesh = bool(inp.get("use_remesh", False))
        pipe = get_paint_pipeline()

        t_gen = time.time()
        out_obj_path = os.path.join(workdir, "painted.obj")
        out_glb_path = os.path.join(workdir, "painted.glb")
        pipe(
            mesh_path=in_mesh_path,
            image_path=in_img_path,
            output_mesh_path=out_obj_path,
            use_remesh=use_remesh,
            save_glb=True,
        )
        gen_sec = round(time.time() - t_gen, 2)

        if not os.path.isfile(out_glb_path):
            # Fallback if pipeline wrote to different extension
            cand = os.path.splitext(out_obj_path)[0] + ".glb"
            if os.path.isfile(cand):
                out_glb_path = cand

        with open(out_glb_path, "rb") as f:
            glb_bytes = f.read()
        gz_bytes = gzip.compress(glb_bytes, compresslevel=6)

        # Re-export with 1024px textures if > 6.5 MB inline limit
        if len(gz_bytes) > MAX_INLINE_GZIP_BYTES:
            import DifferentiableRenderer.mesh_utils as mesh_utils_mod

            smaller_glb = os.path.join(workdir, "painted_1k.glb")
            mesh_utils_mod.convert_obj_to_glb(out_obj_path, smaller_glb, max_tex_dim=1024)
            with open(smaller_glb, "rb") as f:
                glb_bytes = f.read()
            gz_bytes = gzip.compress(glb_bytes, compresslevel=6)

        return {
            "glb_gz_base64": base64.b64encode(gz_bytes).decode("ascii"),
            "engine": "hunyuan3d_paint_v2_1",
            "glb_bytes": len(glb_bytes),
            "gz_bytes": len(gz_bytes),
            "use_remesh": use_remesh,
            "gen_sec": gen_sec,
            "total_sec": round(time.time() - t_start, 2),
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
        }
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    if os.environ.get("PRELOAD_MODEL_ON_BOOT", "1") == "1":
        get_paint_pipeline()
    runpod.serverless.start({"handler": handler})
