import json, sys, itertools
from pathlib import Path
import pandas as pd, statsmodels.formula.api as smf
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import utilidad_estadistica as U
cal = set("aisd_" + c for c in json.loads((R / "validacion_v28/aisd_calibracion_23.json").read_text())["casos"])
PAT = {"real": "R25{}", "difusion": "R25{}Sa46", "gan": "R25{}Sg46", "intensidad": "R25{}Si46"}
COMP = [("difusion", "real"), ("gan", "real"), ("intensidad", "real"), ("gan", "difusion"), ("intensidad", "difusion")]
res = {}
for test, excl in (("aisd", cal), ("isles", set())):
    res[test] = {}
    for a, b in COMP:
        filas = []
        for s in ("", "b", "c"):
            for x in ("", "_s1", "_s2"):
                for brazo in (a, b):
                    d = U.por_caso(PAT[brazo].format(s) + x, test)
                    for k, v in d.items():
                        if v["ml_real"] > 0 and k not in excl:
                            filas.append({"pac": k, "pareja": s + x, "brazo": int(brazo == a), "dice": v["dice"]})
        df = pd.DataFrame(filas); df["g"] = 1
        m = smf.mixedlm("dice ~ brazo", df, groups="g", re_formula="0", vc_formula={"pac": "0 + C(pac)", "pareja": "0 + C(pareja)", "pareja_brazo": "0 + C(pareja):brazo"}).fit(reml=True)
        r = {"efecto": float(m.params["brazo"]), "IC95": m.conf_int().loc["brazo"].tolist(), "p": float(m.pvalues["brazo"]), "n_pac": int(df.pac.nunique())}
        res[test][f"{a}_vs_{b}"] = r
        print(test, a, "vs", b, json.dumps(r))
(Path(__file__).parent / "modelo_mixto_controles.json").write_text(json.dumps(res, indent=1))
