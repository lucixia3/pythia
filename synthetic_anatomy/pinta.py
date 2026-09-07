"""Runs the two frozen diffusion painters over a label map -> CTA and NCCT."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent
for _p in (RAIZ, RAIZ.parent / "cta_gen", RAIZ.parent / "ncct_gen"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common as C
import model as M
import generate as GEN
import common_ncct as N
import model_ncct as MN
import generate_ncct as GN
import tejidos as T

DEV = "cuda" if torch.cuda.is_available() else "cpu"

CTA = dict(steps=50, guidance=1.3, gb_obj=11.0)
NCCT = dict(steps=50, guidance=1.6)


def carga(caso_dir):
    d = np.load(Path(caso_dir) / "S.npz")
    info = json.loads((Path(caso_dir) / "info.json").read_text(encoding="utf-8"))
    return {k: d[k] for k in d.files}, info


def pinta_cta(S, seed, net=None, ckpt="gen_best.pt", callback=None,
              guidance=None, gb_obj=None):
    net = net or GEN.load_gen(ckpt)
    sem, tis, par = S["sem"], S["tis"], S["par"]
    x = M.sample(net, M.sampler(), sem, DEV, tis=tis, par=par,
                 steps=CTA["steps"], seed=seed,
                 guidance=CTA["guidance"] if guidance is None else float(guidance),
                 progress=callback)
    hu = C.to_hu(x)
    pac = GEN.paciente_aleatorio(np.random.default_rng(seed))
    pac["gb"] = 0.0
    hu = GEN.modula_parenquima(hu, tis, par, pac["gb"], plano=pac.get("plano", 0.7))
    hu = GEN.ajusta_gris_blanca(hu, par,
                                CTA["gb_obj"] if gb_obj is None else float(gb_obj))
    hu = GEN.estilo_escaner(hu, sem, tis, pac["nivel"], pac["ruido"], pac["corte"])
    return hu, net


def _carga_ncct(ckpt="ncct_best.pt"):
    ck = torch.load(N.ROOT / "ckpt" / ckpt, map_location=DEV, weights_only=False)
    net = MN.build().to(DEV)
    net.load_state_dict(ck["model"])
    net.eval()
    return net


def carga_redes(ckpt_cta="gen_best.pt", ckpt_ncct="ncct_best.pt"):
    return {"cta": GEN.load_gen(ckpt_cta), "ncct": _carga_ncct(ckpt_ncct)}


def pinta_ncct(S, cta_hu, seed, net=None, ckpt="ncct_best.pt", callback=None,
               guidance=None):
    net = net or _carga_ncct(ckpt)
    rng = np.random.default_rng(seed)
    sem, tis, par, les = S["sem"], S["tis"], S["par"], S["les"]

    sem_ncct = MN.sin_vasos(sem)
    tis_p, par_p = GN.rellena_tejido(sem_ncct, tis, par)
    tis_p, par_p = T.recorta_cuello(sem_ncct, tis_p, par_p)
    tis_p, par_p, thr_s = GN.realza_surcos(cta_hu, tis_p, par_p)
    x = MN.sample(net, M.sampler(), sem_ncct, DEV, tis=tis_p, par=par_p, les=les,
                  steps=NCCT["steps"], seed=seed,
                  guidance=NCCT["guidance"] if guidance is None else float(guidance),
                  overlap=(0.5, 0.5, 0.75), progress=callback)
    hu = GN.aplana_z(N.to_hu(x), tis_p, par_p)
    hu, s_grano = GN.grano(hu, tis_p, rng)
    hu = GN.componer(hu, sem, tis_p, cta_hu, rng)
    return hu, net, {"grano": s_grano, "umbral_surcos": thr_s}


def pinta_caso(caso_dir, out_dir=None, redes=None, verboso=False,
               guidance_cta=None, gb_obj=None, guidance_ncct=None,
               cb_cta=None, cb_ncct=None):
    S, info = carga(caso_dir)
    seed = int(info["seed"])
    redes = redes or {}
    cb = (lambda i, n: print(f"    paso {i}/{n}", flush=True)) if verboso else None

    cta, redes["cta"] = pinta_cta(S, seed, redes.get("cta"), callback=cb_cta or cb,
                                  guidance=guidance_cta, gb_obj=gb_obj)
    ncct, redes["ncct"], det = pinta_ncct(S, cta, seed, redes.get("ncct"),
                                          callback=cb_ncct or cb,
                                          guidance=guidance_ncct)

    out = Path(out_dir or caso_dir)
    out.mkdir(parents=True, exist_ok=True)
    aff = S["affine"]
    C.save_nifti(out / "cta.nii.gz", cta.astype(np.float32), aff)
    N.save_nifti(out / "ncct.nii.gz", ncct.astype(np.float32), aff) \
        if hasattr(N, "save_nifti") else C.save_nifti(out / "ncct.nii.gz",
                                                      ncct.astype(np.float32), aff)
    np.savez_compressed(out / "img.npz", cta=cta.astype(np.float32),
                        ncct=ncct.astype(np.float32))
    (out / "pintado.json").write_text(json.dumps(det, indent=1), encoding="utf-8")
    return cta, ncct, redes


def pinta_lote(directorios, n=None):
    import time
    redes = {}
    for d in directorios:
        casos = sorted(Path(d).glob("*/S.npz"))[:n]
        print(f"=== {d}: {len(casos)} casos ===", flush=True)
        for i, p in enumerate(casos, 1):
            if (p.parent / "img.npz").exists():
                print(f"[{i}/{len(casos)}] {p.parent.name} ya pintado", flush=True)
                continue
            t0 = time.time()
            try:
                _, _, redes = pinta_caso(p.parent, redes=redes)
                print(f"[{i}/{len(casos)}] {p.parent.name} "
                      f"{time.time() - t0:.0f}s", flush=True)
            except Exception as ex:
                print(f"[{i}/{len(casos)}] {p.parent.name} FALLO: {ex!r}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--caso", default=None)
    ap.add_argument("--lote", nargs="*", default=None,
                    help="directorios de lote; se pintan en SERIE")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    import time
    t0 = time.time()
    if a.lote:
        pinta_lote(a.lote, a.n)
    else:
        pinta_caso(a.caso, a.out, verboso=a.v)
    print(f"terminado en {(time.time() - t0) / 3600:.1f} h ({DEV})")
