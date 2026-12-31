import json, sys
from pathlib import Path
import numpy as np
R0 = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(R0)); sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import fid_cerebro as FC, fid_medico as FM, valida_fidelidad as VF
SETS = {"ncct": FM.SETS, "cta": ["nuestro=casos_aprendida/sint_*"]}
redes = {"inception": VF.Inception("cuda"), "radimagenet": FM.RadImageNet("cuda")}
res = {"protocolo": "referencia comun para suelo y generados; h = min(20, reales // 2); 100 sorteos; IC 2.5-97.5 %"}
for m in ("cta", "ncct"):
    reales = [c for c in FC.real(m, 24) if c]
    gens = {}
    for s in SETS[m]:
        nm, pat = s.split("=", 1)
        ds = sorted({p.parent for p in R0.glob(pat + "/ncct.nii.gz")})
        if m == "cta":
            ds = [d for d in ds if (d / "cta.nii.gz").exists()]
        gens[nm] = [FC.gen(d, m, 24) for d in ds]
    h = min(20, len(reales) // 2)
    res[m] = {"n_real": len(reales), "h": h, "n_gen": {k: len(v) for k, v in gens.items()}}
    for nr, red in redes.items():
        rng = np.random.default_rng(0)
        fr = [red.feats(c) for c in reales]; fg = {k: [red.feats(c) for c in v] for k, v in gens.items()}
        out = {k: [] for k in ["suelo", *fg]}
        for _ in range(100):
            p = rng.permutation(len(fr))
            Rf = np.concatenate([fr[i] for i in p[h:]])
            out["suelo"].append(VF.fid(Rf, np.concatenate([fr[i] for i in p[:h]])))
            for k, v in fg.items():
                out[k].append(VF.fid(Rf, np.concatenate([v[i] for i in rng.choice(len(v), h, replace=False)])))
        res[m][nr] = {k: FM.resume(v) for k, v in out.items()}
        res[m][nr]["cociente_nuestro_suelo"] = float(np.mean(out["nuestro"]) / np.mean(out["suelo"]))
        print(m, nr, json.dumps({k: round(v["media"], 2) for k, v in res[m][nr].items() if isinstance(v, dict)}), flush=True)
(Path(__file__).parent / "fid_suelo_comun.json").write_text(json.dumps(res, indent=1))
