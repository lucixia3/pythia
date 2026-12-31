import json, sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import utilidad_estadistica as U
cal = set("aisd_" + c for c in json.loads((R / "validacion_v28/aisd_calibracion_23.json").read_text())["casos"])
res = {}
for test, excl in (("aisd", cal), ("isles", set())):
    filas = []
    for s in ("", "b", "c"):
        for x in ("", "_s1", "_s2"):
            for brazo, pat in (("real", "R25{}"), ("difusion", "R25{}Sa46")):
                d = U.por_caso(pat.format(s) + x, test)
                for k, v in d.items():
                    if v["ml_real"] > 0 and k not in excl:
                        filas.append({"pac": k, "pareja": s + x, "brazo": int(brazo == "difusion"), "dice": v["dice"]})
    df = pd.DataFrame(filas)
    df["g"] = 1
    m = smf.mixedlm("dice ~ brazo", df, groups="g", re_formula="0", vc_formula={"pac": "0 + C(pac)", "pareja": "0 + C(pareja)", "pareja_brazo": "0 + C(pareja):brazo"}).fit(reml=True)
    ci = m.conf_int().loc["brazo"].tolist()
    res[test] = {"efecto_difusion": float(m.params["brazo"]), "IC95": ci, "p": float(m.pvalues["brazo"])}
    print(test, json.dumps(res[test]))
(Path(__file__).parent / "modelo_mixto.json").write_text(json.dumps(res, indent=1))
