from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel, wilcoxon

import precision_f1 as PF
import utilidad_estadistica as U
from utilidad_estadistica import NN


def existe(m, test):
    d = NN / "pred" / m / test
    return d.is_dir() and len(list(d.glob("*.nii.gz"))) >= {"aisd": 398, "isles": 19}[test]

RAIZ = Path(__file__).resolve().parents[1]
SUFS = ("", "b", "c")
BRAZOS = {"real": "R25{}", "difusion": "R25{}Sa46", "gan": "R25{}Sg46", "intensidad": "R25{}Si46",
          "carvemix": "R25{}Sc46", "donante": "R25{}Sd46"}


def modelos(patron):
    return [patron.format(s) + x for s in SUFS for x in ("", "_s1", "_s2")]


def dice_pac(m, test, excl):
    d = U.por_caso(m, test)
    ks = sorted(k for k in d if d[k]["ml_real"] > 0 and (excl is None or k not in excl))
    return ks, np.array([d[k]["dice"] for k in ks]), float(np.median([d[k]["ml_fp"] for k in ks]))


def main():
    cal = set("aisd_" + c for c in json.loads((RAIZ / "validacion_v28" / "aisd_calibracion_23.json").read_text())["casos"])
    res = {}
    for test, excl, lab in (("aisd", cal, "aisd_sin_calibracion"), ("isles", None, "isles")):
        ms = {b: modelos(p) for b, p in BRAZOS.items()}
        ms = {b: v for b, v in ms.items() if all(existe(m, test) for m in v)}
        por = {}
        for b, v in ms.items():
            filas = []
            for m in v:
                ks, dc, fp = dice_pac(m, test, excl)
                f = PF.mide(m, "aisd_sin_calibracion" if lab.startswith("aisd") else "isles")
                filas.append({"modelo": m, "dice": float(dc.mean()), "fp_mediana_ml": fp, **f, "_pac": dc})
            por[b] = filas
        r = {"brazos": list(por)}
        for b, filas in por.items():
            r[b] = {k: float(np.mean([f[k] for f in filas])) for k in filas[0] if k not in ("modelo", "_pac")}
            r[b]["por_modelo_dice"] = [round(f["dice"], 4) for f in filas]
        for ref in ("real", "difusion"):
            if ref not in por:
                continue
            for b in por:
                if b == ref:
                    continue
                c = {}
                for met in ("dice", "f1_lesion", "prec_lesion", "sens_lesion", "fp_mediana_ml"):
                    x = np.array([f[met] for f in por[b]]); y = np.array([f[met] for f in por[ref]])
                    n = int((x > y).sum())
                    sx, sy = x.reshape(3, 3).mean(1), y.reshape(3, 3).mean(1)
                    c[met] = {"dif_media": float((x - y).mean()), "parejas_mayor": n,
                              "signos_p": float(binomtest(n, 9).pvalue),
                              "t_subconjuntos_p": float(ttest_rel(sx, sy).pvalue)}
                px = np.mean([f["_pac"] for f in por[b]], 0); py = np.mean([f["_pac"] for f in por[ref]], 0)
                c["dice_wilcoxon_pacientes_p"] = float(wilcoxon(px, py).pvalue)
                r[f"{b}_vs_{ref}"] = c
                print(lab, f"{b} vs {ref}", {k: (round(v["dif_media"], 3), v["parejas_mayor"]) for k, v in c.items()
                                             if isinstance(v, dict)}, flush=True)
        res[lab] = r
    out = RAIZ / "validacion_v28" / "utilidad_estadistica" / "controles.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
