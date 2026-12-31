from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "cta_gen"))
import tejidos as T
import common as C

EST26 = np.ones((3, 3, 3), bool)


def perfil(tis, par):
    intra = (tis == T.ENCEFALO) | (tis == T.LCR)
    n = max(int(intra.sum()), 1)
    lcr = tis == T.LCR
    prof = lcr & (ndi.distance_transform_edt(intra) > 12)
    _, nb = ndi.label((tis == T.ENCEFALO) & (par == T.BLANCA), structure=EST26)
    return {"f_lcr": float(lcr.sum() / n), "f_vent": float(prof.sum() / n),
            "f_gris": float(((tis == T.ENCEFALO) & (par == T.GRIS)).sum() / n),
            "comp_blanca": int(nb), "intra_ml": n * 0.216 / 1000}


def arbol(ves):
    m = ves > 0
    _, nc = ndi.label(m, structure=EST26)
    sueltos = []
    for v in np.unique(ves[m]):
        s = ves == v
        anillo = ndi.binary_dilation(s, EST26) & m & ~s
        if not anillo.any():
            sueltos.append(C.VESSEL_NAMES[int(v) - 1])
    pres = {n: bool((ves == C.VID[n]).sum() >= 20) for n in ("Acom", "R-Pcom", "L-Pcom")}
    return {"componentes": int(nc), "sueltos": sueltos, **pres}


def pid(s):
    m = re.search(r"stroke_?(\d+)", s)
    return f"isles{int(m.group(1))}" if m else s


def base_real():
    ids, pac, M = [], [], []
    for f in sorted(glob.glob(str(_R.REPO / "ncct_gen/datos/*/*.npz"))):
        t = np.load(f)["tis"]
        ids.append("ncct/" + Path(f).stem); pac.append(pid(Path(f).stem))
        M.append((((t == T.ENCEFALO) | (t == T.LCR))[::2, ::2, ::2]).ravel())
    for f in sorted(glob.glob(str(_R.REPO / "cta_gen/sem/*/*.npz"))):
        z = np.load(f)
        if "tis" not in z.files:
            continue
        t = z["tis"]
        ids.append("cta/" + Path(f).parent.name + "/" + Path(f).stem); pac.append(pid(Path(f).stem))
        M.append((((t == T.ENCEFALO) | (t == T.LCR))[::2, ::2, ::2]).ravel())
    for f in sorted((RAIZ / "anatomia_aprendida" / "datos" / "cq500_v2").glob("*.npz")):
        y = np.load(f)["y"]
        ids.append("cq500/" + f.stem); pac.append(f.stem)
        M.append((y >= 3).ravel())
    return ids, np.array(pac), torch.from_numpy(np.stack(M)).float()


def dice_max(G, R, excl=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G, R = G.to(dev), R.to(dev)
    inter = G @ R.T
    sg, sr = G.sum(1), R.sum(1)
    d = 2 * inter / (sg[:, None] + sr[None, :])
    if excl is not None:
        d[torch.from_numpy(excl).to(dev)] = -1
    v, j = d.max(1)
    j = j.cpu().numpy()
    dif = (sg.cpu().numpy() + sr.cpu().numpy()[j] - 2 * inter.cpu().numpy()[np.arange(len(j)), j])
    return v.cpu().numpy(), j, dif


def q(v):
    v = np.asarray(v, float)
    return {"mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", default="validacion_v28/anatomia/mapas.json")
    a = ap.parse_args()
    fuentes = {
        "real": sorted(glob.glob(str(_R.REPO / "ncct_gen/datos/val/*.npz")))
                + sorted(glob.glob(str(_R.REPO / "ncct_gen/datos/train/*.npz"))),
        "parametrica": sorted(glob.glob(str(RAIZ / "casos_param" / "sint_*" / "S.npz")))
                       + sorted(glob.glob(str(RAIZ / "casos_util" / "sint_*" / "S.npz"))),
        "aprendida": sorted(glob.glob(str(RAIZ / "mapas_aprendida" / "sint_*" / "S.npz")))
                     + sorted(glob.glob(str(RAIZ / "casos_aprendida" / "sint_*" / "S.npz")))}
    ids, pac, R = base_real()
    rr, _, _ = dice_max(R, R, excl=(pac[:, None] == pac[None, :]))
    p95 = float(np.percentile(rr, 95))
    res = {"n": a.n, "real_real_dice": {"p95": p95, "mediana": float(np.median(rr))}, "n_base_real": len(ids),
           "fuentes": {}}
    for nom, fs in fuentes.items():
        fs = fs[:a.n]
        filas, G = [], []
        for f in fs:
            d = np.load(f)
            p = perfil(d["tis"], d["par"])
            if "ves_intacto" in d.files:
                p["arbol"] = arbol(d["ves_intacto"])
            p["caso"] = str(Path(f).parent.name if nom != "real" else Path(f).stem)
            filas.append(p)
            G.append((((d["tis"] == T.ENCEFALO) | (d["tis"] == T.LCR))[::2, ::2, ::2]).ravel())
        G = torch.from_numpy(np.stack(G)).float()
        excl = None
        if nom == "real":
            pg = np.array([pid(x["caso"]) for x in filas])
            excl = pg[:, None] == pac[None, :]
        v, j, dif = dice_max(G, R, excl)
        for x, vv, jj, dd in zip(filas, v, j, dif):
            x["dice_max"] = float(vv); x["vecino"] = ids[jj]; x["voxeles_distintos_1p2mm"] = int(dd)
        r = {k: q([x[k] for x in filas]) for k in ("f_lcr", "f_vent", "f_gris", "comp_blanca", "intra_ml", "dice_max")}
        r["pct_sobre_p95"] = float((v > p95).mean() * 100)
        if "arbol" in filas[0]:
            r["arbol"] = {"un_componente_pct": 100 * np.mean([x["arbol"]["componentes"] == 1 for x in filas]),
                          "componentes": q([x["arbol"]["componentes"] for x in filas]),
                          "con_sueltos_pct": 100 * np.mean([bool(x["arbol"]["sueltos"]) for x in filas])}
        r["n"] = len(filas)
        res["fuentes"][nom] = {**r, "por_caso": filas}
        print(nom, {k: (round(v_["mediana"], 3) if isinstance(v_, dict) and "mediana" in v_ else v_)
                    for k, v_ in r.items() if k not in ("arbol",)}, r.get("arbol", ""), flush=True)
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("p95 real-real", round(p95, 3), "->", out)


if __name__ == "__main__":
    main()
