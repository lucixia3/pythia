"""Measurement tool: lesion-minus-mirror HU on a reference corpus."""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "lib"))
import prep_aisd as A

LCR_THR = 0.62 * A.CORPUS_P50_HU
HUESO_HU = 2.5 * A.CORPUS_P50_HU


def eje_lr(dentro):
    mejor, eje = -1.0, 0
    for a in (0, 1):
        f = np.flip(dentro, axis=a)
        j = (dentro & f).sum() / max((dentro | f).sum(), 1)
        if j > mejor:
            mejor, eje = j, a
    return eje, mejor


def mide(hu, dentro, lesion):
    eje, sim = eje_lr(dentro)
    if sim < 0.80:
        return None
    hf = np.flip(hu, axis=eje)
    df = np.flip(dentro, axis=eje)
    lf = np.flip(lesion, axis=eje)
    ok = (lesion & dentro & df & ~lf
          & (hf > LCR_THR) & (hf < HUESO_HU)
          & (hu > 0))
    if ok.sum() < 300:
        return None
    return float(np.median(hu[ok] - hf[ok])), int(ok.sum()), eje


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()

    z = zipfile.ZipFile(A.AISD / "image.zip")
    zm = zipfile.ZipFile(A.AISD / "mask.zip")
    casos = sorted({n.split("/")[1] for n in z.namelist()
                    if n.count("/") >= 2 and n.endswith(".png")})
    print(f"{len(casos)} casos en AISD; se miden {a.n}")

    vals, vols, malos = [], [], 0
    for c in casos[:a.n]:
        try:
            img, les = A._volumen(z, zm, c)
            if img is None or les is None or les.sum() < 200:
                malos += 1
                continue
            dentro = A.intracraneal(img)
            hu = A.a_escala_corpus(img, dentro)
            if hu is None:
                malos += 1
                continue
            r = mide(hu, dentro, les > 0)
            if r is None:
                malos += 1
                continue
            vals.append(r[0])
            vols.append(int((les > 0).sum()))
        except Exception:
            malos += 1
    v = np.array(vals)
    print(f"  medidos {len(v)}, descartados {malos}\n")
    print("infarto agudo REAL, lesion menos su espejo (HU, escala del corpus):")
    for q, n in ((10, "p10"), (25, "p25"), (50, "MEDIANA"), (75, "p75"), (90, "p90")):
        print(f"  {n:>8} {np.percentile(v, q):+7.1f} HU")
    print(f"\n  media {v.mean():+.1f}   sd {v.std():.1f}   "
          f"volumen mediano {np.median(vols):.0f} vox")
    print("\ngenerado el 27/08, para comparar:")
    print("  fase evidente  -3.3 a -4.0 HU en gris     fase marcado  -5.7 HU")


if __name__ == "__main__":
    main()
