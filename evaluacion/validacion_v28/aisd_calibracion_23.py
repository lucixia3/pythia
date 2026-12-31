import json, sys, zipfile
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recalibra_aisd as R
A, IR = R.A, R.IR
A.CORPUS_P50_HU = 25.0; IR.LCR_THR = 0.62 * 25.0; IR.HUESO_HU = 2.5 * 25.0
z = zipfile.ZipFile(A.AISD / "image.zip"); zm = zipfile.ZipFile(A.AISD / "mask.zip")
casos = sorted({x.split("/")[1] for x in z.namelist() if x.count("/") >= 2 and x.endswith(".png")})
med, vals = [], []
for c in casos:
    try:
        img, les = A._volumen(z, zm, c)
        if img is None or les is None or les.sum() < 200:
            continue
        dentro = A.intracraneal(img); hu = A.a_escala_corpus(img, dentro)
        r = IR.mide(hu, dentro, les > 0) if hu is not None else None
        if r is None:
            continue
        med.append(c); vals.append(float(r[0]))
    except Exception:
        continue
    if len(med) == 23:
        break
v = np.array(vals)
q = {"mediana": round(float(np.median(v)), 1), "p25": round(float(np.percentile(v, 25)), 1), "p10": round(float(np.percentile(v, 10)), 1)}
ok = q == {"mediana": -2.4, "p25": -3.7, "p10": -5.2}
out = {"casos": med, "cuantiles": q, "coincide_con_v28b": ok}
(RAIZ / "validacion_v28" / "aisd_calibracion_23.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
