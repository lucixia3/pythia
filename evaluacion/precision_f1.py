import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

import utilidad_estadistica as U

OUT = U.RAIZ / "validacion_v28" / "utilidad_estadistica" / "precision_f1.json"
CAL = set("aisd_" + c for c in json.loads((U.RAIZ / "validacion_v28" / "aisd_calibracion_23.json").read_text())["casos"])


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def mide(modelo, test):
    d = U.por_caso(modelo, "aisd" if test.startswith("aisd") else "isles")
    if d is None:
        return None
    if test == "aisd_sin_calibracion":
        d = {k: v for k, v in d.items() if k not in CAL}
        assert len(d) == 375, len(d)
    les = sum(v.get("lesiones", 0) for v in d.values()); det = sum(v.get("lesiones_detectadas", 0) for v in d.values())
    cp = sum(v["comp_pred"] for v in d.values()); cfp = sum(v["comp_fp"] for v in d.values())
    vp = gt = pr = 0.0
    for v in d.values():
        g, fp, dc = v["ml_real"], v["ml_fp"], v["dice"]
        tp = dc * (g + fp) / (2 - dc) if g > 0 else 0.0
        vp += tp; gt += g; pr += tp + fp
    s_l, p_l = det / les, (cp - cfp) / cp if cp else 0.0
    s_v, p_v = vp / gt, vp / pr if pr else 0.0
    return {"sens_lesion": s_l, "prec_lesion": p_l, "f1_lesion": f1(p_l, s_l),
            "sens_voxel": s_v, "prec_voxel": p_v, "f1_voxel": f1(p_v, s_v), "comp_pred_por_paciente": cp / len(d)}


def main():
    res = {}
    for test in ("aisd_sin_calibracion", "isles"):
        for nivel, b in U.BRAZOS.items():
            S = [mide(m, test) for m in b["sin"]]; C = [mide(m, test) for m in b["con"]]
            pares = [(s, c) for s, c in zip(S, C) if s and c]
            r = {"parejas": len(pares)}
            for k in pares[0][0]:
                xs, xc = np.array([p[0][k] for p in pares]), np.array([p[1][k] for p in pares])
                mej = int((xc > xs).sum())
                r[k] = {"sin": float(xs.mean()), "con": float(xc.mean()), "con_mayor_en": mej,
                        "signos_p": float(binomtest(mej, len(pares)).pvalue) if len(pares) > 1 else None}
            res[f"{test}/{nivel}"] = r
            print(test, nivel, {k: (round(v["sin"], 3), round(v["con"], 3), v["con_mayor_en"]) for k, v in r.items()
                                if isinstance(v, dict)}, flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
