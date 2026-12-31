import json, collections
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parents[1]
D = RAIZ / "validacion_v28" / "control_oclusion"
F = json.loads((D / "control_oclusion.json").read_text(encoding="utf-8"))["filas"]
pe = collections.defaultdict(list)
for f in F:
    if f["estado"] == "permeable":
        pe[f["segmento"]].append(f["frac"])
fiable = sorted(s for s, v in pe.items() if np.mean(np.array(v) >= 0.5) >= 0.85)
casos = []
for o in (f for f in F if f["estado"] == "ocluido"):
    dist = [f for f in F if f["caso"] == o["caso"] and f["estado"] == "afectado" and f["vox_pedido"] == 0 and f["segmento"] in fiable]
    if dist:
        aus = [f["frac"] < 0.5 for f in dist]
        casos.append({"caso": o["caso"], "ocluido": o["segmento"], "distales": {f["segmento"]: f["frac"] for f in dist},
                      "frac_distales_ausentes": float(np.mean(aus))})
res = {"segmentos_fiables": fiable,
       "falso_ausente_permeables": {s: float(np.mean(np.array(pe[s]) < 0.5)) for s in fiable},
       "n_casos": len(casos), "todas_ausentes": sum(c["frac_distales_ausentes"] == 1 for c in casos),
       "mayoria_ausentes": sum(c["frac_distales_ausentes"] >= 0.5 for c in casos), "casos": casos}
(D / "control_distal.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "casos"}, indent=1))
