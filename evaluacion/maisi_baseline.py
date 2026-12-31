from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

RAIZ = Path(__file__).resolve().parents[1]
BUNDLE = Path(str(_R.DATOS / "maisi/maisi_ct_generative"))
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(RAIZ / "cta_gen"))
import tejidos as T
import common as C

OUT_SIZE = (512, 512, 256)
SPACING = (0.6, 0.6, 0.6)
MM = 0.6


def a_maisi(S):
    sem, tis = S["sem"], S["tis"]
    lab = np.zeros(sem.shape, np.uint8)
    lab[(tis == T.EXTRA) | (tis == T.NONE)] = 200
    lab[sem == C.BONE] = 120
    lab[(tis == T.ENCEFALO) | (tis == T.LCR)] = 22
    return lab


def a_mm(lab):
    import scipy.ndimage as ndi
    return lab if MM == 0.6 else ndi.zoom(lab, 0.6 / MM, order=0)


def de_mm(img, shape):
    import scipy.ndimage as ndi
    if MM == 0.6:
        return img
    return ndi.zoom(img, [a / b for a, b in zip(shape, img.shape)], order=1)


def pad(lab):
    out = np.zeros(OUT_SIZE, np.uint8)
    o = [(a - b) // 2 for a, b in zip(OUT_SIZE, lab.shape)]
    out[o[0]:o[0] + lab.shape[0], o[1]:o[1] + lab.shape[1], o[2]:o[2] + lab.shape[2]] = lab
    return out, o


def carga_modelos():
    from monai.bundle import ConfigParser
    p = ConfigParser()
    p.read_config(str(BUNDLE / "configs" / "inference.json"))
    p["bundle_root"] = str(BUNDLE)
    p["output_size_xy"], p["output_size_z"] = OUT_SIZE[0], OUT_SIZE[2]
    p["spacing_xy"], p["spacing_z"] = SPACING[0], SPACING[2]
    for k in ("load_autoencoder", "load_diffusion", "copy_controlnet_state", "load_controlnet"):
        p.get_parsed_content(k)
    m = {k: p.get_parsed_content(k) for k in ("autoencoder", "diffusion_unet", "controlnet",
                                                "noise_scheduler", "scale_factor", "device",
                                                "latent_shape", "num_inference_steps",
                                                "autoencoder_sliding_window_infer_size",
                                                "autoencoder_sliding_window_infer_overlap")}
    for k in ("autoencoder", "diffusion_unet", "controlnet"):
        m[k].eval()
    return m


def genera(m, lab, seed):
    from scripts.sample import ldm_conditional_sample_one_image, modality_mapping
    from monai.data import MetaTensor
    torch.manual_seed(seed); np.random.seed(seed)
    dev = m["device"]
    x = MetaTensor(torch.from_numpy(lab.astype(np.int64))[None, None])
    spacing = torch.FloatTensor(SPACING).unsqueeze(0).half().to(dev) * 1e2
    modality = torch.ones_like(spacing[:, 0]).long() * modality_mapping["ct"]
    img, _ = ldm_conditional_sample_one_image(
        autoencoder=m["autoencoder"], diffusion_unet=m["diffusion_unet"], controlnet=m["controlnet"],
        noise_scheduler=m["noise_scheduler"], scale_factor=m["scale_factor"], device=dev,
        combine_label_or=x, modality_tensor=modality, spacing_tensor=spacing,
        latent_shape=m["latent_shape"], output_size=list(OUT_SIZE), noise_factor=1.0,
        num_inference_steps=m["num_inference_steps"],
        autoencoder_sliding_window_infer_size=m["autoencoder_sliding_window_infer_size"],
        autoencoder_sliding_window_infer_overlap=m["autoencoder_sliding_window_infer_overlap"])
    return img[0, 0].float().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="validacion_v28/maisi/casos")
    ap.add_argument("--mm", type=float, default=0.6, choices=[0.6, 1.0])
    ap.add_argument("--gen", nargs="*", default=None,
                    help="carpetas de casos (globs); por defecto una por semilla de casos/ y los de casos_param")
    a = ap.parse_args()
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    global OUT_SIZE, SPACING, MM
    if a.mm == 1.0:
        OUT_SIZE, SPACING, MM = (256, 256, 256), (1.0, 1.0, 1.0), 1.0
    if a.gen:
        import glob
        dirs = sorted({Path(p) for g in a.gen for p in glob.glob(str(RAIZ / g)) if Path(p, "S.npz").exists()})
    else:
        from figuras_v28 import seleccion
        dirs = [d for _, (d, _) in sorted(seleccion().items())]
        dirs += sorted(p.parent for p in (RAIZ / "casos_param").glob("sint_*/S.npz"))
    m = carga_modelos()
    for d in dirs:
        dst = out / d.name
        if (dst / "ncct.nii.gz").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        S = np.load(d / "S.npz")
        seed = int(json.loads((d / "info.json").read_text(encoding="utf-8"))["seed"])
        lab0 = a_mm(a_maisi(S))
        lab, o = pad(lab0)
        t0 = time.time()
        img = genera(m, lab, seed)
        sh = lab0.shape
        img = de_mm(img[o[0]:o[0] + sh[0], o[1]:o[1] + sh[1], o[2]:o[2] + sh[2]], S["sem"].shape)
        nib.save(nib.Nifti1Image(img.astype(np.float32), S["affine"]), str(dst / "ncct.nii.gz"))
        nib.save(nib.Nifti1Image(a_maisi(S), S["affine"]), str(dst / "maisi_label.nii.gz"))
        shutil.copy(d / "S.npz", dst / "S.npz"); shutil.copy(d / "info.json", dst / "info.json")
        print(f"{d.name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
