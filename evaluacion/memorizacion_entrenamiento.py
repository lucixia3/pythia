from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob, json
from pathlib import Path
import numpy as np, nibabel as nib, torch
import figura_memorizacion as FMZ
J, VF, V, CM = FMZ.J, FMZ.VF, FMZ.V, FMZ.CM

RAIZ = Path(__file__).resolve().parents[1]
CTA_PREP = (_R.REPO / "cta_gen/prep")
CTA_SEM = (_R.REPO / "cta_gen/sem")
NCCT = (_R.REPO / "ncct_gen/datos")
OUT = RAIZ / "validacion_v28" / "memorizacion_entrenamiento"


def main():
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    ds = sorted(Path(p) for p in glob.glob(str(RAIZ / "casos_aprendida" / "sint_*")) if Path(p, "ncct.nii.gz").exists())
    ids, pac, R = CM.base_real()
    G = torch.from_numpy(np.stack([FMZ.mascara(np.load(d / "S.npz")["tis"]) for d in ds])).float()
    rr, _, _ = CM.dice_max(R, R, excl=(pac[:, None] == pac[None, :]))
    g, j, _ = CM.dice_max(G, R)
    comp = {}
    for i in ids:
        k = i.split("/")[0] if not i.startswith("cta/") else "cta/" + i.split("/")[1]
        comp[k] = comp.get(k, 0) + 1
    print("Dice base", len(ids), comp, flush=True)
    del R
    real = {"ncct": FMZ.Cortes(), "cta": FMZ.Cortes()}
    for f in sorted(glob.glob(str(NCCT / "*" / "*.npz"))):
        hu, tis, _ = VF.carga_real_ncct(f)
        real["ncct"].mete(Path(f).stem, hu, tis, J.VENTANA["ncct"])
    for sub in ("isles", "topaneu", "topcow"):
        for f in sorted((CTA_PREP / sub).glob("*.npz")):
            hu = VF.CC.to_hu(np.load(f)["img"].astype(np.float32))
            tis = np.load(CTA_SEM / sub / f.name)["tis"]
            real["cta"].mete(f"{sub}/{f.stem}", hu, tis, J.VENTANA["cta"])
    gen = {"ncct": FMZ.Cortes(), "cta": FMZ.Cortes()}
    for d in ds:
        S = np.load(d / "S.npz")
        gen["ncct"].mete(d.name, np.asarray(nib.load(d / "ncct.nii.gz").dataobj, np.float32), V.tis_ncct(d, S)[0], J.VENTANA["ncct"])
        gen["cta"].mete(d.name, np.asarray(nib.load(d / "cta.nii.gz").dataobj, np.float32), S["tis"], J.VENTANA["cta"])
    print("reales", len(real["ncct"].nombres), "NCCT,", len(real["cta"].nombres), "CTA", flush=True)
    res = {"n_generados": len(ds), "base": {"dice": len(ids), "dice_composicion": comp,
                                            "ncc_ncct": len(real["ncct"].nombres), "ncc_cta": len(real["cta"].nombres)},
           "resumen": {"dice_entrenamiento": FMZ.resume(g, rr)}, "por_caso": {}}
    for m in ("ncct", "cta"):
        Xr, Xg = FMZ.normaliza(real[m].c), FMZ.normaliza(gen[m].c)
        pr = np.array([J.pid(n.split("/")[-1]) for n in real[m].nombres])
        excl = pr[:, None] == pr[None, :]
        gm = J.max_por_vol(FMZ.ncc_max(Xg, gen[m].vol, Xr, real[m].vol), gen[m].vol)
        rm = J.max_por_vol(FMZ.ncc_max(Xr, real[m].vol, Xr, real[m].vol, excl=excl), real[m].vol)
        res["resumen"][f"ncc_{m}"] = FMZ.resume(gm, rm)
        res["por_caso"][f"ncc_{m}"] = [float(x) for x in gm]
        res[f"real_real_ncc_{m}"] = [float(x) for x in rm]
        print(m, json.dumps(res["resumen"][f"ncc_{m}"]), flush=True)
    res["por_caso"]["dice"] = [float(x) for x in g]
    res["vecino_dice"] = [ids[k] for k in j]
    print("dice", json.dumps(res["resumen"]["dice_entrenamiento"]), flush=True)
    (OUT / "memorizacion_entrenamiento.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
