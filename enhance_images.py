import sys
import json
import subprocess
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def ensure_pkg(import_name, pip_name):
    try:
        __import__(import_name)
    except ImportError:
        print(f"Installing {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


ensure_pkg("PIL", "pillow")
ensure_pkg("cv2", "opencv-python-headless")
ensure_pkg("numpy", "numpy")

import numpy as np
import cv2
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "_work" / "raw_images"
OUT_DIR = ROOT / "assets" / "images"
MANIFEST_PATH = ROOT / "_work" / "assets_manifest.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def enhance_image(src_path: Path, dst_path: Path) -> dict:
    # Always load via PIL for Unicode-safe Windows paths + EXIF orientation fix
    with Image.open(src_path) as pil_im:
        pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
        orig_w, orig_h = pil_im.size
        is_low_res = orig_w < 1000 or orig_h < 700
        upscaled = False

        # Upscale small photos 2x using Lanczos (capped at max side 1920)
        if orig_w < 1000:
            scale = 2.0
            if max(orig_w, orig_h) * scale > 1920:
                scale = 1920.0 / max(orig_w, orig_h)
            if scale > 1.05:
                new_w = int(round(orig_w * scale))
                new_h = int(round(orig_h * scale))
                pil_im = pil_im.resize((new_w, new_h), Image.Resampling.LANCZOS)
                upscaled = True
        elif max(orig_w, orig_h) > 1920:
            scale = 1920.0 / max(orig_w, orig_h)
            new_w = int(round(orig_w * scale))
            new_h = int(round(orig_h * scale))
            pil_im = pil_im.resize((new_w, new_h), Image.Resampling.LANCZOS)

        rgb = np.array(pil_im, dtype=np.uint8)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Edge-preserving gentle smoothing after upscaling to reduce blocky artifacts
    if upscaled:
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=20, sigmaSpace=20)

    # Light grain denoise (mild h=4 keeps skin texture natural)
    bgr = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=15
    )

    # Gentle local contrast enhancement (CLAHE) on L channel to remove haze
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_std = float(np.std(l_ch))
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    if l_std < 48.0:
        l_blend = cv2.addWeighted(l_ch, 0.60, l_clahe, 0.40, 0)
    else:
        l_blend = cv2.addWeighted(l_ch, 0.72, l_clahe, 0.28, 0)
    bgr = cv2.cvtColor(cv2.merge((l_blend, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Natural Unsharp Mask
    amount = 0.55 if upscaled else 0.45
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    sharp = bgr.astype(np.float32) + amount * (bgr.astype(np.float32) - blurred.astype(np.float32))
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)

    out_rgb = cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)
    out_pil = Image.fromarray(out_rgb)
    final_w, final_h = out_pil.size
    out_pil.save(dst_path, "JPEG", quality=92, optimize=True, subsampling=0)
    size_kb = round(dst_path.stat().st_size / 1024, 1)

    ratio = final_w / max(final_h, 1)
    if ratio >= 1.18:
        orientation = "landscape"
    elif ratio <= 0.85:
        orientation = "portrait"
    else:
        orientation = "square"

    return {
        "filename": dst_path.name,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "final_w": final_w,
        "final_h": final_h,
        "upscaled": upscaled,
        "hazy_boost": l_std < 48.0,
        "l_std": round(l_std, 1),
        "is_low_res": is_low_res,
        "orientation": orientation,
        "size_kb": size_kb,
    }


def main():
    source_dir = RAW_DIR if RAW_DIR.exists() and any(RAW_DIR.iterdir()) else OUT_DIR
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([f for f in source_dir.iterdir() if f.is_file() and f.suffix.lower() in exts])
    if not files:
        print(f"No images found in {source_dir}")
        sys.exit(1)

    print(f"Enhancing {len(files)} images from: {source_dir}")
    print(f"{'File':<18} {'Original':<12} {'Final':<12} {'Upscale':<8} {'LowRes':<7} {'Orient':<10} {'KB':>7}")
    print("-" * 80)

    manifest = []
    for f in files:
        dst_name = f.stem + ".jpg"
        dst_path = OUT_DIR / dst_name
        info = enhance_image(f, dst_path)
        manifest.append(info)
        print(
            f"{info['filename']:<18} "
            f"{info['orig_w']}x{info['orig_h']:<7} "
            f"{info['final_w']}x{info['final_h']:<7} "
            f"{'YES' if info['upscaled'] else 'no':<8} "
            f"{'YES' if info['is_low_res'] else 'no':<7} "
            f"{info['orientation']:<10} "
            f"{info['size_kb']:>7.1f}"
        )

    if MANIFEST_PATH.parent.exists():
        with open(MANIFEST_PATH, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, ensure_ascii=False, indent=2)
        print(f"\nSaved manifest: {MANIFEST_PATH}")
    print("Enhancement complete!")


if __name__ == "__main__":
    main()
