import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import rutas as _R
r"""Control del revisor para la oclusion visible: la misma medida en segmentos PERMEABLES.
Para cada caso y cada segmento del arbol intacto (>= 20 voxeles): fraccion = voxeles que la red del poligono
segmenta con esa clase en la CTA generada / voxeles del segmento en el arbol intacto. Oclusion 'visible' si < 0.5.
Un segmento permeable (sin tocar por la oclusion: mismo numero de voxeles pedido que intacto) con fraccion < 0.5
es un 'falso visible'. CPU.
"""
import os, sys, json, glob
from pathlib import Path
import numpy as np, nibabel as nib
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_R.REPO / "cta_gen"))
import common as C
import pseudolabel as P
from analisis_fallos import grupo_arteria
OUT = RAIZ / "validacion_v28" / "control_oclusion"


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "pred").mkdir(exist_ok=True)
    P.DEV = "cpu"
    net, patch = P.load_seg()
    nombres = {v: k for k, v in C.VID.items()}
    filas = []
    for g in sorted(Path(p) for p in glob.glob(str(RAIZ / "casos_aprendida" / "sint_*")) if (Path(p) / "cta.nii.gz").exists()):
        cache = OUT / "pred" / f"{g.name}.npz"
        if cache.exists():
            pred = np.load(cache)["pred"]
        else:
            hu = np.asarray(nib.load(str(g / "cta.nii.gz")).dataobj, np.float32)
            pred = P.predict(net, C.to_unit(hu).astype(np.float32), patch).astype(np.uint8)
            np.savez_compressed(cache, pred=pred)
        S = np.load(g / "S.npz"); ves, vi_ = S["ves"], S["ves_intacto"]
        info = json.loads((g / "info.json").read_text(encoding="utf-8"))
        art = (info.get("oclusion") or {}).get("arteria")
        for c in range(1, 37):
            vi = int((vi_ == c).sum())
            if vi < 20:
                continue
            vp = int((ves == c).sum()); vo = int((pred == c).sum())
            n = nombres[c]
            estado = "ocluido" if n == art else ("permeable" if vp == vi else "afectado")
            filas.append({"caso": g.name, "segmento": n, "grupo": grupo_arteria(n),
                          "estado": estado, "vox_intacto": vi, "vox_pedido": vp, "vox_segmentado": vo, "frac": vo / vi})
        print(g.name, art, flush=True)
    res = {"filas": filas, "resumen": {}}
    grupos = sorted({f["grupo"] for f in filas if f["estado"] == "ocluido"})
    for gr in grupos:
        oc = [f["frac"] < 0.5 for f in filas if f["grupo"] == gr and f["estado"] == "ocluido"]
        pe = [f["frac"] < 0.5 for f in filas if f["grupo"] == gr and f["estado"] == "permeable"]
        res["resumen"][gr] = {"n_ocluidos": len(oc), "visible_ocluidos": float(np.mean(oc)) if oc else None,
                              "n_permeables": len(pe), "falso_visible_permeables": float(np.mean(pe)) if pe else None}
    todos_pe = [f for f in filas if f["estado"] == "permeable"]
    res["resumen"]["por_segmento_permeable"] = {}
    for n in sorted({f["segmento"] for f in todos_pe}):
        v = [f["frac"] < 0.5 for f in todos_pe if f["segmento"] == n]
        res["resumen"]["por_segmento_permeable"][n] = {"n": len(v), "falso_visible": float(np.mean(v))}
    print(json.dumps({k: v for k, v in res["resumen"].items() if k != "por_segmento_permeable"}, indent=1))
    (OUT / "control_oclusion.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
