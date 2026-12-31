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
    ap.add_argument("--out", default="validacion_v28/gan_cta/casos")
    ap.add_argument("--ckpt", default=str(Path(__file__).parent / "ckpt" / "gan_best.pt"))
    a = ap.parse_args()
    import pinta as P
    G = P.M.build().to(P.DEV)
    ck = torch.load(a.ckpt, map_location=P.DEV, weights_only=False)
    G.load_state_dict(ck["G"]); G.eval()
    print(f"GAN CTA {a.ckpt}: iteracion {ck['it']}, val L1 {ck['val_l1']:.4f}", flush=True)
    out = RAIZ / a.out; out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p.parent for p in RAIZ.glob(a.gen + "/S.npz")):
        o = out / d.name
        if (o / "cta.nii.gz").exists():
            continue
        o.mkdir(exist_ok=True)
        S, info = P.carga(d)
        seed = int(info["seed"])
        torch.manual_seed(seed)
        sem, tis, par = S["sem"], S["tis"], S["par"]
        with torch.no_grad():
            seg = P.M.labelmap(sem[None], tis[None], par[None], P.DEV)

            def red(s):
                z = torch.randn((s.shape[0], 1, *s.shape[2:]), device=P.DEV)
                t = torch.zeros((s.shape[0],), device=P.DEV, dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return G(x=z, timesteps=t, seg=s).float()

            x = sliding_window_inference(seg, (96, 96, 96), 4, red, overlap=0.5, mode="gaussian")
            x = P.C.denormalize(x[0, 0]).clamp(-1, 1).cpu().numpy()
        del seg
        torch.cuda.empty_cache()
        crudo = P.C.to_hu(x)
        pac = P.GEN.paciente_aleatorio(np.random.default_rng(seed))
        pac["gb"] = 0.0
        hu = P.GEN.modula_parenquima(crudo, tis, par, pac["gb"], plano=pac.get("plano", 0.7))
        hu = P.GEN.ajusta_gris_blanca(hu, par, P.CTA["gb_obj"])
        hu = P.GEN.estilo_escaner(hu, sem, tis, pac["nivel"], pac["ruido"], pac["corte"])
        nib.save(nib.Nifti1Image(np.asarray(crudo, np.float32), S["affine"]), str(o / "crudo.nii.gz"))
        nib.save(nib.Nifti1Image(np.asarray(hu, np.float32), S["affine"]), str(o / "cta.nii.gz"))
        for f in ("S.npz", "info.json"):
            shutil.copy(d / f, o / f)
        print(d.name, flush=True)


if __name__ == "__main__":
    main()
