r"""Genera un caso sintetico: CTA con oclusion + NCCT con el infarto, del mismo paciente.

    python genera.py --out caso1
    python genera.py --out caso2 --variante "Acom ausente" --arteria R-ICA-C6-C7 --fase 4
    python genera.py --out caso3 --sano

Es la configuracion del articulo: cabeza y tejidos de la anatomia aprendida (VAE + difusion
latente, `anatomia_aprendida/`), arbol arterial parametrico (`synthetic_anatomy/arbol.py`), y
variante, oclusion, territorio e infarto como ediciones de ese mapa (`cta_gen/cow_edit.py`,
`cta_gen/territorios.py`, `ncct_gen/infarto.py`). Ningun mapa ni voxel sale de un paciente.
`--anatomia sintetica` cambia la cabeza aprendida por la parametrica (`synthetic_anatomy/cabeza.py`).

Sin `--seed` cada llamada sortea la suya; queda escrita en `info.json` y pasandola se repite el caso.

## Salida
    cta.nii.gz        la angio-TC
    ncct.nii.gz       la TC sin contraste del mismo paciente
    les.nii.gz        la mascara del infarto (valor = fase)
    ves.nii.gz        el arbol ya ocluido
    ves_int.nii.gz    el arbol intacto; restado del anterior da lo que se apago
    S.npz             el mapa semantico completo
    info.json         variante, oclusion, territorios, ml, fase

Los volumenes llevan su affine y se leen en convencion radiologica.
"""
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
            "R-ICA-C1-C5", "L-ICA-C1-C5", "R-VA", "L-VA"]   # 22 sitios, como en el articulo
# guidance del NCCT por fase (oculto, sutil, evidente, marcado): la recalibrada con la que se
# generaron los 46 casos del articulo, que pone la mediana del contraste del infarto en el centro
# de su clase.
GUIDANCE = {1: 0.84, 2: 1.24, 3: 2.13, 4: 2.8}

def ensambla(args, rng):
    import ensambla as EN

    if args.anatomia == "sintetica":
        # Ni un mapa de donante: cabeza y arbol salen de (semilla + configs), que
        # son medias, desviaciones y modos PCA EN AGREGADO sobre 209 sujetos.
        # `EN.ensambla` hace por dentro lo mismo que esta funcion -- variante,
        # oclusion, siembra de WMH/calcio y lesion -- en el orden del ADR 001 4.
        caso = EN.ensambla(seed=args.seed, variante=args.variante,
                           arteria=args.arteria, frac=args.frac,
                           fase=args.fase, sano=args.sano)
        caso["info"]["fuente_anatomia"] = "sintetica"
        return caso

    if args.anatomia == "aprendida":
        # Cabeza y tejidos de un generador entrenado sobre mascaras reales (VAE + difusion
        # latente, `anatomia_aprendida/`); arbol, variante, oclusion, WMH/calcio y lesion,
        # exactamente como en `sintetica`. Tampoco hay ningun mapa de donante.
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
        # del sistema operativo, no del reloj: dos casos lanzados en el mismo
        # segundo -- un `for` de PowerShell -- saldrian identicos
        a.seed = int(np.random.SeedSequence().entropy % 1_000_000)

    from exporta_mascaras import exporta
    from progreso import Barra
    if not a.solo_mapa:
        import pinta                      # carga torch: solo si se va a pintar

    # el peso de cada etapa va en segundos aproximados; la barra los normaliza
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
    caso["info"]["guidance_cta"] = a.guidance_cta      # para distinguir repeticiones del mismo seed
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
    with b.pausada():                     # los cargadores imprimen por su cuenta
        redes = pinta.carga_redes()

    if True:
        # `pinta_caso` hace los dos pintados de una; la barra cambia de etapa
        # con el primer aviso del NCCT, que es cuando la CTA ya esta hecha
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
