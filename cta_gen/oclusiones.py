import json
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common as C
import cow_edit as E

ROOT = Path(__file__).parent
OUT = ROOT / "oclus"

FRAC = (0.35, 0.95)


def _ves_de_sem(sem):
    ves = np.zeros(sem.shape, np.uint8)
    m = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    ves[m] = sem[m] - C.VESSEL0 + 1
    return ves


def _receta(ves, variante, arteria, frac, rng):
    ves2, _ = E.apply_variant(ves, variante)
    _, _, info = E.occlude(ves2, arteria, frac=frac, rng=rng)
    apagados = [C.VID[n] for n in info["apagados"] if n in C.VID]
    return {"variante": variante, "arteria": arteria, "frac": round(float(frac), 3),
            "apagados": apagados,
            "n_apagados_vox": int(np.isin(ves, apagados).sum())}


def _procesar(args):
    f, k_por_donante, seed = args
    try:
        d = np.load(f)
        ves = _ves_de_sem(d["sem"])
        rng = np.random.default_rng(seed)

        vars_ = [v for v in E.VARIANTS if v in E.available_variants(ves)]
        arts = [a for a in C.OCCLUDABLE if a in E.occludable(ves)]
        if not arts:
            return f.stem, {"error": "ningun vaso ocluible"}

        recetas = []
        intentos = 0
        while len(recetas) < k_por_donante and intentos < k_por_donante * 4:
            intentos += 1
            v = vars_[rng.integers(len(vars_))] if vars_ else "CoW completo"
            a = arts[rng.integers(len(arts))]
            fr = float(rng.uniform(*FRAC))
            try:
                r = _receta(ves, v, a, fr, rng)
            except Exception:
                continue
            if not r["apagados"]:
                continue
            recetas.append(r)

        if not recetas:
            return f.stem, {"error": "ninguna receta valida"}

        OUT.mkdir(exist_ok=True)
        np.savez_compressed(OUT / f"{f.stem}.npz", meta=json.dumps(recetas))
        return f.stem, {"n": len(recetas),
                        "apagados": [len(r["apagados"]) for r in recetas]}
    except Exception as e:
        return f.stem, {"error": f"{type(e).__name__}: {e}"}


def cargar(stem):
    p = OUT / f"{stem}.npz"
    if not p.exists():
        return []
    return json.loads(str(np.load(p)["meta"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--por-donante", dest="k", type=int, default=4)
    ap.add_argument("--ds", nargs="*", default=["topaneu", "topcow", "isles"])
    a = ap.parse_args()

    tareas = [(f, a.k, i) for i, f in enumerate(
        sorted(p for ds in a.ds for p in (ROOT / "sem" / ds).glob("*.npz")))]
    print(f"{len(tareas)} donantes x {a.k} recetas, {a.workers} workers", flush=True)

    rep, malos = {}, 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (name, r) in enumerate(ex.map(_procesar, tareas), 1):
            rep[name] = r
            if "error" in r:
                malos += 1
                print(f"  [{k}/{len(tareas)}] {name}  {r['error']}", flush=True)
            elif k % 20 == 0 or k == len(tareas):
                print(f"  [{k}/{len(tareas)}] {name}  {r}", flush=True)

    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    ok = [r for r in rep.values() if "error" not in r]
    tot = sum(r["n"] for r in ok)
    print(f"\n{len(ok)} donantes, {tot} recetas, {malos} sin receta -> {OUT}")


if __name__ == "__main__":
    main()
