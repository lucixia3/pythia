from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
for _p in ("synthetic_anatomy", "cta_gen", "ncct_gen", "lib"):
    p = str(RAIZ / _p)
    if p not in sys.path:
        sys.path.insert(0, p)

VARIANTES = ["CoW completo", "Pcom derecha ausente", "Pcom izquierda ausente",
             "Pcom bilateral ausente", "Acom ausente", "PCA fetal derecha",
             "PCA fetal izquierda", "PCA fetal bilateral",
             "A1 hipoplasica derecha", "A1 hipoplasica izquierda",
             "A1 derecha ausente", "A1 izquierda ausente"]
ARTERIAS = ["BA", "R-P1P2", "L-P1P2", "R-ICA-C6-C7", "L-ICA-C6-C7", "R-M1",
            "L-M1", "R-Pcom", "L-Pcom", "Acom", "R-A1A2", "L-A1A2", "R-A3",
            "L-A3", "R-M2", "R-M3", "L-M2", "L-M3",
            "R-ICA-C1-C5", "L-ICA-C1-C5", "R-VA", "L-VA"]
GUIDANCE = {1: 0.84, 2: 1.24, 3: 2.13, 4: 2.8}

def ensambla(args, rng):
    import ensambla as EN

    if args.anatomia == "sintetica":
        caso = EN.ensambla(seed=args.seed, variante=args.variante,
                           arteria=args.arteria, frac=args.frac,
                           fase=args.fase, sano=args.sano)
        caso["info"]["fuente_anatomia"] = "sintetica"
        return caso

    if args.anatomia == "aprendida":
        import cabeza_aprendida as CA
        caso = EN.ensambla(seed=args.seed, variante=args.variante,
                           arteria=args.arteria, frac=args.frac,
                           fase=args.fase, sano=args.sano, cabeza_fn=CA.cabeza)
        caso["info"]["fuente_anatomia"] = "aprendida"
        return caso

    raise SystemExit(f"anatomia desconocida: {args.anatomia}")


def main():
    ap = argparse.ArgumentParser(
        description="CTA con oclusion + NCCT con infarto, del mismo paciente")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anatomia",
                    choices=("aprendida", "sintetica"), default="aprendida",
                    help="aprendida (la del articulo) o sintetica (cabeza parametrica)")
    ap.add_argument("--variante", default=None, choices=[None] + VARIANTES)
    ap.add_argument("--arteria", default=None, choices=[None] + ARTERIAS)
    ap.add_argument("--frac", type=float, default=None,
                    help="grado de oclusion 0-1; por defecto se sortea")
    ap.add_argument("--fase", type=int, default=None, choices=[None, 1, 2, 3, 4],
                    help="1 oculto  2 sutil  3 evidente  4 marcado")
    ap.add_argument("--sano", action="store_true", help="sin oclusion ni infarto")
    ap.add_argument("--seed", type=int, default=None,
                    help="por defecto se sortea uno nuevo en cada llamada; queda "
                         "escrito en info.json, que es como se repite un caso")
    ap.add_argument("--guidance_cta", type=float, default=1.1,
                    help="1.3 igualaba los vasos GRANDES al escaner real (+191 vs "
                         "+179 HU) pero sobre toda la etiqueta arterial se pasaba "
                         "(273 vs 172 HU de contraste). 1.1, pareado en 5 seeds, "
                         "deja 209: quita el 63%% del exceso sin tocar el parenquima")
    ap.add_argument("--guidance_fases", default=None,
                    help="guidance del NCCT para las fases 1,2,3,4 separadas por comas; por defecto GUIDANCE")
    ap.add_argument("--pasos", type=int, default=25,
                    help="pasos de difusion; 25 mide igual que 50 y tarda la mitad")
    ap.add_argument("--solo_mapa", action="store_true",
                    help="ensambla y para: escribe S.npz sin pintar (segundos, CPU)")
    ap.add_argument("--sin_barra", action="store_true",
                    help="sin barra de progreso: solo las lineas sueltas")
    ap.add_argument("--prior_lesion", default=None,
                    help="mapa de frecuencia de infarto (sin .nii.gz, en lesion2ncct_bundle/atlas) que decide donde "
                         "nace el infarto dentro del territorio. No se distribuye ninguno: sin el, uniforme")
    a = ap.parse_args()
    if a.prior_lesion:
        import ensambla as _EN
        _EN.PRIOR_LESION = a.prior_lesion
    if a.seed is None:
        a.seed = int(np.random.SeedSequence().entropy % 1_000_000)

    from exporta_mascaras import exporta
    from progreso import Barra
    if not a.solo_mapa:
        import pinta

    etapas = [("mapa", f"ensamblando el mapa ({a.anatomia})", 45, 45)]
    if not a.solo_mapa:
        etapas.append(("modelos", "cargando los pintores", 20, 20))
        etapas.append(("cta", "pintando la CTA", 13 * 60, None))
        etapas.append(("ncct", "pintando el NCCT", 13 * 60, None))
    etapas.append(("mascaras", "exportando las mascaras", 15, 15))
    b = Barra(etapas, activa=not a.sin_barra)

    t0 = time.time()
    rng = np.random.default_rng(a.seed + 10_000)
    b.etapa("mapa")
    caso = ensambla(a, rng)
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "S.npz",
                        **{k: v for k, v in caso.items()
                           if k != "info" and v is not None})
    caso["info"]["guidance_cta"] = a.guidance_cta
    caso["info"]["pasos"] = a.pasos
    (dest / "info.json").write_text(json.dumps(caso["info"], indent=1,
                                               default=str), encoding="utf-8")
    i = caso["info"]
    o = i.get("oclusion") or {}
    b.log(f"  seed {a.seed}   variante {i['variante']}"
          f"   oclusion {o.get('arteria', 'ninguna')}"
          f"   lesion {i['lesion'].get('ml_paciente', 0)} ml")

    if a.solo_mapa:
        b.etapa("mascaras")
        for n, v in exporta(dest):
            b.log(f"  {n}.nii.gz  {v} vox")
        b.cierra(f"\n-> {dest}   (solo el mapa, {(time.time()-t0):.0f}s)")
        return

    fase = int(caso["les"].max())
    tabla = GUIDANCE if a.guidance_fases is None else \
        dict(zip((1, 2, 3, 4), (float(v) for v in a.guidance_fases.split(","))))
    g = tabla.get(fase, 1.6)
    caso["info"]["guidance_ncct"] = g
    (dest / "info.json").write_text(json.dumps(caso["info"], indent=1,
                                               default=str), encoding="utf-8")
    pinta.CTA["steps"] = pinta.NCCT["steps"] = a.pasos
    b.log(f"  pintando: {a.pasos} pasos, guidance NCCT {g}")
    b.etapa("modelos")
    with b.pausada():
        redes = pinta.carga_redes()

    if True:
        paso = {"ncct": False}

        def cb_ncct(i, n):
            if not paso["ncct"]:
                paso["ncct"] = True
                b.etapa("ncct", total=n)
            b.paso(i, n)

        b.etapa("cta", total=a.pasos)
        pinta.pinta_caso(dest, redes=redes, guidance_ncct=g,
                         guidance_cta=a.guidance_cta,
                         cb_cta=b.callback(), cb_ncct=cb_ncct)

    b.etapa("mascaras")
    for n, v in exporta(dest):
        b.log(f"  {n}.nii.gz  {v} vox")
    b.cierra(f"\n-> {dest}   ({(time.time()-t0)/60:.0f} min)")


if __name__ == "__main__":
    main()
