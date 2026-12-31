from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference

RAIZ = Path(__file__).resolve().parents[2]
for p in ("synthetic_anatomy", "cta_gen", "lib", "ncct_gen"):
    sys.path.insert(0, str(RAIZ / p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="casos_aprendida/sint_*")
    ap.add_argument("--out", default="validacion_v28/gan/casos")
    ap.add_argument("--ckpt", default=str(Path(__file__).parent / "ckpt" / "gan_best.pt"))
    a = ap.parse_args()
    import pinta as P
    G = P.MN.build().to(P.DEV)
    ck = torch.load(a.ckpt, map_location=P.DEV, weights_only=False)
    G.load_state_dict(ck["G"]); G.eval()
    print(f"GAN {a.ckpt}: iteracion {ck['it']}, val L1 {ck['val_l1']:.4f}", flush=True)
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p.parent for p in RAIZ.glob(a.gen + "/img.npz")):
        o = out / d.name
        if (o / "ncct.nii.gz").exists():
            continue
        o.mkdir(exist_ok=True)
        S, info = P.carga(d)
        seed = int(info["seed"])
        cta = np.load(d / "img.npz")["cta"].astype(np.float32)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        sem_ncct = P.MN.sin_vasos(S["sem"])
        tis_p, par_p = P.GN.rellena_tejido(sem_ncct, S["tis"], S["par"])
        tis_p, par_p = P.T.recorta_cuello(sem_ncct, tis_p, par_p)
        tis_p, par_p, _ = P.GN.realza_surcos(cta, tis_p, par_p)
        with torch.no_grad():
            seg = P.MN.labelmap(sem_ncct[None], tis_p[None], par_p[None], S["les"][None], P.DEV)

            def red(s):
                z = torch.randn((s.shape[0], 1, *s.shape[2:]), device=P.DEV)
                t = torch.zeros((s.shape[0],), device=P.DEV, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return G(x=z, timesteps=t, seg=s).float()

            x = sliding_window_inference(seg, (96, 96, 96), 4, red, overlap=0.5, mode="gaussian")
            x = P.N.denormalize(x[0, 0]).clamp(-1, 1).cpu().numpy()
        del seg
        torch.cuda.empty_cache()
        crudo = P.N.to_hu(x)
        hu = P.GN.aplana_z(crudo, tis_p, par_p)
        hu, _ = P.GN.grano(hu, tis_p, rng)
        hu = P.GN.componer(hu, S["sem"], tis_p, cta, rng)
        nib.save(nib.Nifti1Image(np.asarray(crudo, np.float32), S["affine"]), str(o / "crudo.nii.gz"))
        nib.save(nib.Nifti1Image(np.asarray(hu, np.float32), S["affine"]), str(o / "ncct.nii.gz"))
        for f in ("S.npz", "info.json"):
            shutil.copy(d / f, o / f)
        print(d.name, flush=True)


if __name__ == "__main__":
    main()
