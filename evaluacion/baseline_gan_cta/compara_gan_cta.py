from __future__ import annotations

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "cta_gen"))
import tejidos as T

SG = RAIZ / "validacion_v28" / "segmenta_generados"
OUT = RAIZ / "validacion_v28" / "gan_cta"
BRAZOS = {"nuestro": RAIZ / "casos_aprendida", "gan": OUT / "casos"}


def intensidad(d):
    S = np.load(d / "S.npz")
    hu = np.asarray(nib.load(str(d / "cta.nii.gz")).dataobj, np.float32)
    ves = S["ves"] > 0
    enc = ndi.binary_dilation(np.isin(S["tis"], (T.ENCEFALO, T.LCR)), iterations=3)
    par = (S["tis"] == T.ENCEFALO) & ~ndi.binary_dilation(ves | (S["ves_intacto"] > 0), iterations=3)
    p0 = float(np.median(hu[par]))
    radio = ndi.distance_transform_edt(ves)
    rloc = ndi.maximum_filter(radio, size=3)
    gruesos, finos = ves & enc & (rloc > 1.5), ves & enc & (rloc <= 1.5)
    r = {"parenquima_hu": p0,
         "contraste_gruesos": float(np.median(hu[gruesos]) - p0) if gruesos.sum() > 50 else None,
         "contraste_finos": float(np.median(hu[finos]) - p0) if finos.sum() > 50 else None,
         "finos_visibles": float((hu[finos] - p0 > 50).mean()) if finos.sum() > 50 else None}
    apag = (S["ves_intacto"] > 0) & ~ves & enc
    r["ocluido_menos_parenquima"] = float(np.median(hu[apag]) - p0) if apag.sum() > 50 else None
    return r


def q(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mediana": float(np.median(v)), "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75))} if v else None


def pareado(a, b):
    k = [c for c in a if c in b and a[c] is not None and b[c] is not None]
    if len(k) < 5:
        return None
    x, y = np.array([a[c] for c in k]), np.array([b[c] for c in k])
    return {"n": len(k), "nuestro": q(list(x)), "gan": q(list(y)), "dif_mediana_gan_menos_nuestro": float(np.median(y - x)),
            "gan_mayor_en": int((y > x).sum()), "wilcoxon_p": float(wilcoxon(x, y).pvalue)}


def main():
    res = {}
    vas = {"nuestro": json.loads((SG / "vasos.json").read_text(encoding="utf-8"))["generados"],
           "gan": json.loads((SG / "vasos_gan_cta.json").read_text(encoding="utf-8"))["generados"]}

    def distal(r):
        v = [d for n, d in r["por_clase"].items() if n not in COW_N]
        return float(np.mean(v)) if v else None
    import common as C
    COW_N = {n for n, i in C.VID.items() if i <= 13}
    met = {"dice_arbol": lambda r: r["dice_arbol"], "dice_clase_36": lambda r: r["dice_clase_media"],
           "dice_cow_13": lambda r: r["dice_cow_media"], "dice_distal": distal,
           "ocluida_frac_segmentada": lambda r: (r.get("ocluida") or {}).get("frac_segmentada_vs_intacto")}
    res["vasos"] = {m: pareado({c: f(r) for c, r in vas["nuestro"].items()}, {c: f(r) for c, r in vas["gan"].items()})
                    for m, f in met.items()}
    inten = {b: {} for b in BRAZOS}
    for d in sorted((OUT / "casos").glob("sint_*")):
        for b, base in BRAZOS.items():
            inten[b][d.name] = intensidad(base / d.name)
        print(d.name, {b: {k: round(v, 1) for k, v in inten[b][d.name].items() if v is not None} for b in BRAZOS}, flush=True)
    res["intensidad"] = {m: pareado({c: v[m] for c, v in inten["nuestro"].items()}, {c: v[m] for c, v in inten["gan"].items()})
                         for m in ("contraste_gruesos", "contraste_finos", "finos_visibles", "ocluido_menos_parenquima")}
    res["por_caso_intensidad"] = inten
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compara.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("vasos", "intensidad")}, indent=1))
    print("->", OUT / "compara.json")


if __name__ == "__main__":
    main()
