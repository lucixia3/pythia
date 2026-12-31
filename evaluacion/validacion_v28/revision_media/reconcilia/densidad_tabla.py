import json, sys
from pathlib import Path
import nibabel as nib, numpy as np
from scipy.stats import mannwhitneyu
R = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R)); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import densidad_cruda as DC
D = R / "validacion_v28" / "densidad_cruda"
prev = json.loads((D / "densidades.json").read_text())
gen = {}
for o in sorted(D.glob("sint_*/final.nii.gz")):
    o = o.parent; S = np.load(R / "casos_aprendida" / o.name / "S.npz"); tp = np.load(o / "tejido_pintado.npz")
    les = S["les"] > 0
    hu = np.asarray(nib.load(str(R / "casos_aprendida" / o.name / "ncct.nii.gz")).dataobj, np.float32)
    gen[o.name] = DC.medidas(hu, tp["tis"], tp["par"], les if les.any() else None)
real = []
for f in sorted(DC.VF.REAL_NCCT.glob("*.npz")):
    d = np.load(f); les = d["les"] > 0
    real.append(DC.medidas(DC.VF.CN.to_hu(d["img"].astype(np.float32)), d["tis"], d["par"], les if les.sum() >= 300 else None))
res = {}
for k in ("lcr", "gris", "blanca", "gris_menos_blanca"):
    g = [v[k] for v in gen.values()]; r = [v[k] for v in real]
    fin = [prev["por_caso"][c]["final"][k] for c in gen]
    res[k] = {"generado": DC.q(g), "real": DC.q(r), "p_mannwhitney": float(mannwhitneyu(g, r).pvalue),
              "max_dif_vs_final_densidad_cruda": float(np.max(np.abs(np.array(g) - np.array(fin))))}
    print(k, json.dumps(res[k]))
(Path(__file__).parent / "densidad_tabla.json").write_text(json.dumps(res, indent=1))
