import argparse, collections, json, sys
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
for p in ("synthetic_anatomy", "cta_gen", "ncct_gen", "lib"):
    sys.path.insert(0, str(RAIZ / p))
sys.path.insert(0, str(RAIZ))
import ensambla as EN
import cow_edit as CE
import territorios as TE
import genera as G

ARTERIAS = list(G.ARTERIAS) + ["R-VA", "L-VA", "R-ICA-C1-C5", "L-ICA-C1-C5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--out", default="validacion_v28/combinaciones.json")
    a = ap.parse_args()
    res = {"variantes": G.VARIANTES, "arterias": ARTERIAS, "por_semilla": {}}
    for s in a.seeds:
        ves = EN.ensambla(seed=s, variante="CoW completo", sano=True)["ves_intacto"]
        clase = {}
        for v in G.VARIANTES:
            v2, _ = CE.apply_variant(ves, v)
            for art in ARTERIAS:
                try:
                    _, _, info = CE.occlude(v2, art, frac=0.5, rng=np.random.default_rng(0), variante=v)
                except ValueError as e:
                    clase[f"{v} | {art}"] = f"imposible: {e}"; continue
                vol = TE.territorios(info.get("apagados", []), art, 0.5,
                                     distal_muerto=not info.get("distal_retrogrado", False))
                clase[f"{v} | {art}"] = "con_infarto" if vol else "sin_infarto"
        c = collections.Counter(x.split(":")[0] for x in clase.values())
        res["por_semilla"][s] = {"recuento": dict(c), "clase": clase}
        print(f"semilla {s}: {dict(c)}", flush=True)
        for k, x in clase.items():
            if x != "con_infarto":
                print("   ", k, "->", x, flush=True)
    (RAIZ / a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
