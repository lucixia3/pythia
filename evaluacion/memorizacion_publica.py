from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

import juntos_v28 as J

RAIZ = Path(__file__).resolve().parents[1]
VF, V = J.VF, J.V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=["casos_aprendida/sint_*"])
    ap.add_argument("--out", default="validacion_v28/lote_aprendida_50/memorizacion_publica.json")
    a = ap.parse_args()
    ds = sorted({Path(p) for g in a.gen for p in glob.glob(str(RAIZ / g)) if Path(p, "ncct.nii.gz").exists()})
    real = {"ncct": J.Base(), "cta": J.Base()}
    paciente = []
    for f in sorted(glob.glob(str(VF.REAL_NCCT / "*.npz"))):
        hu, tis, _ = VF.carga_real_ncct(f)
        real["ncct"].mete(f"ISLES {Path(f).stem}", hu, tis, J.VENTANA["ncct"], hist=False)
        paciente.append(J.pid(Path(f).stem))
    for f in sorted(glob.glob(str(VF.REAL_CTA / "isles" / "*.npz"))):
        hu, tis, _ = VF.carga_real_cta(f)
        if tis is not None:
            real["cta"].mete(f"ISLES CTA {Path(f).stem}", hu, tis, J.VENTANA["cta"], hist=False)
    gen = {"ncct": J.Base(), "cta": J.Base()}
    for d in ds:
        S = np.load(d / "S.npz")
        tis_n, _ = V.tis_ncct(d, S)
        gen["ncct"].mete(d.name, np.asarray(nib.load(d / "ncct.nii.gz").dataobj, np.float32), tis_n,
                         J.VENTANA["ncct"], hist=False)
        gen["cta"].mete(d.name, np.asarray(nib.load(d / "cta.nii.gz").dataobj, np.float32), S["tis"],
                        J.VENTANA["cta"], hist=False, mask=False)
    print(f"reales: {len(real['ncct'].nombres)} NCCT, {len(real['cta'].nombres)} CTA; generados: {len(ds)}", flush=True)

    pac = np.array(paciente)
    mismo_pac = torch.from_numpy(pac[:, None] == pac[None, :]).cuda()
    pac_d = np.array(paciente + [J.pid(n.split()[-1]) for n in real["cta"].nombres])
    mismo_d = torch.from_numpy(pac_d[:, None] == pac_d[None, :]).cuda()
    nom_d = real["ncct"].nombres + real["cta"].nombres
    shape = J.intracraneal(np.zeros((256, 256, 192), np.uint8)).shape
    Mr = torch.cat([real["ncct"].M(shape), real["cta"].M(shape)]); Mg = gen["ncct"].M(shape)
    dg, jg = J.dice_nn(Mg, Mr)
    dr, _ = J.dice_nn(Mr, Mr, mismo=mismo_d)
    memo = {"dice": (dg, dr)}
    for m in ("ncct", "cta"):
        Xr, Xg = real[m].X(), gen[m].X()
        vr = np.array(real[m].vol)
        exc = mismo_pac if m == "ncct" else torch.eye(len(real[m].nombres), dtype=torch.bool, device="cuda")
        g, _ = J.ncc_por_caso(Xg, gen[m].vol, Xr, vr)
        r, _ = J.ncc_por_caso(Xr, vr, Xr, vr, excluye=exc)
        memo[f"ncc_{m}"] = (J.max_por_vol(g, gen[m].vol), J.max_por_vol(r, vr))
        torch.cuda.empty_cache()
    res = {"base_real": {"ncct_isles_train": len(real["ncct"].nombres), "cta_isles": len(real["cta"].nombres),
                         "hospital": 0},
           "n_generados": len(ds), "memo": {}}
    for k, (g, r) in memo.items():
        p = float(np.percentile(r, 95))
        res["memo"][k] = {"sint_mediana": float(np.median(g)), "sint_max": float(g.max()),
                          "real_real_mediana": float(np.median(r)), "real_real_p95": p,
                          "sint_sobre_p95": int((g > p).sum()), "n_sint": int(g.size)}
        print(k, res["memo"][k], flush=True)
    res["dice_vecino"] = {gen["ncct"].nombres[i]: nom_d[j] for i, j in enumerate(jg)}
    out = RAIZ / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
