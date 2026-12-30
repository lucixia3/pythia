"""API de generacion: variante de CoW + sitio de oclusion -> CTA sintetica.

    python generate.py --variant "Acom ausente" --artery R-ICA-C6-C7 --frac 0.9
    python generate.py --list                     # variantes y arterias disponibles

Un unico modelo. El pipeline es: se toma un donante, se edita su mapa de vasos
(variante + oclusion, con la hemodinamica del grafo del CoW en cow_edit) y el
generador pinta la CTA a partir del mapa editado.
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import cow_edit as E
import model as M
import tejidos as T

ROOT = Path(__file__).parent
DEV = "cuda"


def donors():
    return sorted((ROOT / "sem" / "topaneu").glob("*.npz")) + \
           sorted((ROOT / "sem" / "topcow").glob("*.npz"))


def load_donor(path):
    d = np.load(path)
    # `tis` (encefalo / extracraneal / LCR) es IMPRESCINDIBLE al muestrear: son los
    # canales de tejido que el modelo aprendio. Sin ellos el parenquima y el LCR
    # colapsan al mismo gris (~24 HU). Ver el porque en `generate`.
    # `par` (gris / blanca / WMH / calcio) es lo que hace que dos casos no parezcan
    # el mismo paciente: sin el, dentro del craneo solo hay una clase y el pintor
    # rellena con su textura media.
    for k in ("tis", "par"):
        if k not in d:
            raise SystemExit(f"{path.name} no tiene '{k}'. Ejecuta: python tejidos.py")
    return d["sem"], d["ves"], d["tis"], d["par"], d["affine"]


# Ramas distales que se pueden intercambiar entre donantes sin romper el nucleo del
# CoW: son terminales (o casi), asi que cambiarlas no desconecta el poligono. Los
# donantes estan centrados en el CoW (centroide de vasos con dispersion ~3 vox), asi
# que un segmento de otro donante cae casi en el mismo sitio.
GRUPOS_QUIMERA = [["R-M2", "R-M3"], ["L-M2", "L-M3"], ["R-A3"], ["L-A3"],
                  ["R-P3P4"], ["L-P3P4"], ["R-P1P2"], ["L-P1P2"],
                  ["R-Pcom"], ["L-Pcom"]]


def arbol_quimerico(base_ves, pool, rng, p=0.6):
    """Recombina ramas distales de VARIOS donantes -> un arbol que no es de ningun
    paciente. Fase 0 del plan de vasos sinteticos: rompe la trazabilidad y sirve para
    comprobar que el pintor SPADE traga geometria no-donante.

    Para cada grupo distal, con probabilidad `p`, se sustituyen sus voxeles por los del
    mismo grupo de otro donante. El nucleo del CoW (BA, ICAs, M1, A1, Acom...) se
    mantiene del base para no desconectar el poligono. Un cierre morfologico de 1 vox
    puentea los huequitos de la union (los donantes difieren ~3 vox en el centroide).
    """
    out = base_ves.copy()
    usados = []
    for grupo in GRUPOS_QUIMERA:
        ids = [C.VID[n] for n in grupo if n in C.VID]
        if not any((base_ves == i).any() for i in ids) or rng.random() > p:
            continue
        donor = pool[rng.integers(len(pool))]
        if not any((donor == i).any() for i in ids):
            continue
        for i in ids:                      # fuera los del base
            out[out == i] = 0
        for i in ids:                      # dentro los del donante
            out[donor == i] = i
        usados.append(grupo[0])
    # puentea huecos de la union: cierra el binario y etiqueta cada voxel nuevo con
    # la del vaso mas cercano (evita cortes visibles en la CTA)
    if usados:
        binm = out > 0
        nuevos = ndi.binary_closing(binm, iterations=1) & ~binm
        if nuevos.any():
            _, ind = ndi.distance_transform_edt(out == 0, return_indices=True)
            out[nuevos] = out[ind[0][nuevos], ind[1][nuevos], ind[2][nuevos]]
    return out, usados


def pick_donor(variant, artery, rng):
    """Un donante que tenga los segmentos que la variante y la oclusion tocan."""
    cand = donors()
    rng.shuffle(cand)
    for p in cand:
        sem, ves, tis, par, aff = load_donor(p)
        if variant not in E.available_variants(ves):
            continue
        if artery and artery not in E.occludable(ves):
            continue
        return p.stem, sem, ves, tis, par, aff
    raise RuntimeError(f"ningun donante compatible con {variant} + {artery}")


def rebuild_sem(sem, ves):
    """Mapa semantico nuevo: tejido del donante + vasos editados.

    Todo lo que era vaso/aneurisma y ya no esta pasa a parenquima, que es lo que
    el generador debe pintar donde el contraste ha desaparecido. La oclusion es
    justamente eso -- el vaso distal deja de verse -- y NO se marca ningun coagulo.
    """
    out = sem.copy()
    out[out >= C.VESSEL0] = C.SOFT
    m = ves > 0
    out[m] = C.VESSEL0 + ves[m].astype(np.uint8) - 1
    return out


def deform(rng, *mapas, alpha=6.0, sigma=12.0):
    """Deformacion elastica -> 'otro paciente' con la misma variante.

    Aplica EL MISMO campo a todos los mapas (sem, tis, ...) para que sigan
    alineados; devolverlos por separado si se pasa mas de uno.
    """
    shape = mapas[0].shape
    g = [ndi.gaussian_filter(rng.normal(0, 1, shape), sigma) * alpha for _ in range(3)]
    idx = np.indices(shape, dtype=np.float32)
    co = [idx[i] + g[i] for i in range(3)]
    out = [ndi.map_coordinates(m, co, order=0, mode="nearest").astype(m.dtype)
           for m in mapas]
    return out[0] if len(out) == 1 else out


def suaviza_parenquima(hu, sem, sigma=0.5):
    """Quita el moteado fino del parenquima SIN tocar vasos ni hueso.

    La difusion deja un grano de un voxel (|laplaciano| ~2x el del ruido de CT
    real) mientras que el ruido de alta frecuencia global ya casa. Un gaussiano
    suave (sigma 0.5) baja ese moteado hasta el nivel real; sigma mayor emborrona
    y da aspecto plastico. Se protege todo lo brillante (vaso/hueso etiquetado y
    >230 HU) para no perder nitidez donde importa. sigma=0 lo desactiva.
    """
    if not sigma:
        return hu
    ves = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
    protege = ndi.binary_dilation(ves | (sem == C.BONE) | (hu > 230), iterations=1)
    sm = ndi.gaussian_filter(hu, sigma)
    out = hu.copy()
    out[~protege] = sm[~protege]
    return out


# --- variacion de paciente ----------------------------------------------------
#
# Con el mapa de vasos ya resuelto (variante + oclusion), lo que hacia que todos los
# casos parecieran el MISMO paciente era el parenquima. Medido con la misma mascara
# y el mismo recorte (-20..120 HU) sobre 6 generados y 5 reales:
#
#                          sd     ruido alta frec.   estructura (sigma 6)   gris-blanca
#     real               14-17         14-18               5.7-9.3           +12 a +16 HU
#     generado (v1)      18-22         17-22              10.2-13.4          no existia
#
# O sea: al generado no le faltaba varianza, le sobraba -- pero de la clase mala.
# Ruido de mas y manchas de baja frecuencia de mas, y CERO organizacion gris/blanca.
# De ahi las tres piezas de aqui: aplanar la deriva, poner la anatomia que dicen las
# etiquetas, y sortear por caso el estilo del escaner y la patologia cronica.

def paciente_aleatorio(rng):
    """Los botones que distinguen a un paciente de otro, sorteados del `seed`.

    Los grados NO son uniformes: en una serie real la mayoria de los pacientes no
    tiene leucoaraiosis confluente. Con uniforme salia un 25% de Fazekas 3 y el
    lote entero parecia una cohorte de demencia vascular.
    """
    return {"atrofia": int(rng.choice(4, p=[.25, .30, .25, .20])),   # 0 joven, 3 mayor
            "leuco": int(rng.choice(4, p=[.40, .30, .20, .10])),     # Fazekas 0-3
            "calcio": int(rng.choice(4, p=[.35, .30, .20, .15])),    # focos extra
            "gb": float(rng.normal(14.0, 2.0)),          # contraste gris-blanca (HU)
            "nivel": float(rng.normal(0.0, 6.0)),        # nivel global del parenquima
            "ruido": float(rng.uniform(0.3, 0.8)),       # sigma del suavizado
            "corte": float(rng.uniform(0.0, 0.7))}       # grosor de corte (blur en z)


def rellena_tejido(sem, tis, par):
    """Un vaso que se apaga pasa a parenquima: dale tambien tejido y anatomia.

    `tis`/`par` solo etiquetan lo que era SOFT en el donante, asi que tras una
    oclusion (o una edicion de variante) los voxeles liberados quedan a NONE — el
    pintor los lee como 'sin informacion' justo donde tiene que pintar parenquima.
    Se rellenan con la etiqueta del vecino mas cercano, igual que hace
    `arbol_quimerico` con las uniones.
    """
    hueco = (sem == C.SOFT) & (tis == T.NONE)
    if not hueco.any():
        return tis, par
    _, ind = ndi.distance_transform_edt(tis == T.NONE, return_indices=True)
    ix = tuple(i[hueco] for i in ind)
    tis, par = tis.copy(), par.copy()
    tis[hueco] = tis[ix]
    par[hueco] = par[ix]
    return tis, par


def atrofia_cortical(tis, par, k):
    """Ensancha surcos y cisternas: la diferencia entre un cerebro de 40 y uno de 80.

    Crece SOLO desde el LCR superficial (los surcos que el donante ya tiene), no
    desde los ventriculos -- de eso se encarga el escalado ventricular de
    `paciente_ssm`. Usa el canal LCR, que el modelo ya tiene aprendido, asi que se
    ve incluso sin fine-tune.
    """
    if k <= 0:
        return tis, par
    enc, lcr = tis == T.ENCEFALO, tis == T.LCR
    d_ext = ndi.distance_transform_edt(enc | lcr)      # distancia al exterior
    cortical = lcr & (d_ext < 12)
    if not cortical.any():
        return tis, par
    crece = ndi.binary_dilation(cortical, iterations=int(k)) & enc
    tis, par = tis.copy(), par.copy()
    tis[crece] = T.LCR
    par[crece] = T.NADA
    return tis, par


def sembrar_leuco(tis, par, rng, grado):
    """Leucoaraiosis: halo periventricular de sustancia blanca hipodensa (Fazekas).

    Radios medidos contra el resultado: con 10 voxeles el grado 3 se comia el centro
    semioval entero (5.8% del volumen, un tercio de la sustancia blanca) y parecia
    edema, no leucoaraiosis.
    """
    r = (0, 2, 4, 7)[int(grado)]
    if r == 0:
        return par
    enc, lcr = tis == T.ENCEFALO, tis == T.LCR
    vent = lcr & (ndi.distance_transform_edt(enc | lcr) > 12)   # LCR profundo
    if not vent.any():
        return par
    d = ndi.distance_transform_edt(~vent)
    # borde irregular: una corona perfecta no existe en ningun paciente
    ruido = ndi.gaussian_filter(rng.normal(0, 1, par.shape).astype(np.float32), 6)
    ruido /= np.abs(ruido).max() + 1e-6
    par = par.copy()
    par[(d < r * (1 + 0.6 * ruido)) & (par == T.BLANCA)] = T.WMH
    return par


def sembrar_calcio(tis, par, rng, n):
    """Focos de calcio extra en plexos y ganglios basales."""
    if n <= 0:
        return par
    enc, lcr = tis == T.ENCEFALO, tis == T.LCR
    vent = lcr & (ndi.distance_transform_edt(enc | lcr) > 12)
    if not vent.any():
        return par
    cerca = ndi.binary_dilation(vent, iterations=10)
    cand = np.array(np.nonzero((enc | vent) & cerca))
    if cand.shape[1] == 0:
        return par
    par = par.copy()
    for _ in range(int(n)):
        c = cand[:, rng.integers(cand.shape[1])]
        r = int(rng.integers(1, 4))
        sl = tuple(slice(max(0, c[i] - r), c[i] + r + 1) for i in range(3))
        bloque = par[sl]
        zz = np.ogrid[tuple(slice(0, s) for s in bloque.shape)]
        d2 = sum((z - (c[i] - sl[i].start)) ** 2 for i, z in enumerate(zz))
        bloque[d2 <= r * r] = T.CALCIO
    return par


def modula_parenquima(hu, tis, par, gb, plano=0.7):
    """Pone la anatomia que dicen las etiquetas encima del HU generado.

    Puente hasta que el fine-tune de 49 canales lo pinte solo. Dos cosas:

    1. **Aplana la deriva de baja frecuencia** (`plano`): el generador deja manchas
       de sigma ~6 que en el real no estan (estructura 12.3 vs 6.9 HU) y que son lo
       que hace que el cerebro parezca amasado.
    2. **Anade el contraste gris-blanca** (`gb` HU, real +12 a +16), la hipodensidad
       de la WMH y la densidad del calcio, con el borde suavizado para que no se vea
       pegado.
    """
    enc = (tis == T.ENCEFALO) & (par > 0)
    if not enc.any():
        return hu
    out = hu.copy()
    if plano:
        w = ndi.gaussian_filter(enc.astype(np.float32), 6)
        v = ndi.gaussian_filter(np.where(enc, hu, 0).astype(np.float32), 6)
        deriva = np.where(w > 0.2, v / np.maximum(w, 1e-6), 0) - np.median(hu[enc])
        out[enc] -= (plano * deriva)[enc]

    off = np.zeros(hu.shape, np.float32)
    off[par == T.GRIS] = gb / 2
    off[par == T.BLANCA] = -gb / 2
    off[par == T.WMH] = -gb / 2 - 8.0
    off[par == T.CALCIO] = 120.0
    return out + ndi.gaussian_filter(off, 0.8)


def ajusta_gris_blanca(hu, par, objetivo):
    """Lleva el contraste gris-blanca del volumen pintado hasta `objetivo` HU.

    Tras el fine-tune el pintor pone la anatomia solo, pero se le va la mano: en el
    lote de 6 salio entre +15.3 y +19.0 HU, y el parenquima se lee demasiado a rayas.
    Los donantes reales de TopAneu estan en +12 a +16, y por debajo se ve mas
    homogeneo sin dejar de ser creible. Como las etiquetas estan, el ajuste es
    exacto: se mide lo que hay y se mueve cada clase la mitad de la diferencia, con
    el borde suavizado para que no aparezca un escalon donde antes habia una
    transicion.

    `objetivo=0` lo deja plano (parenquima sin diferenciacion, poco realista);
    None desactiva el ajuste.
    """
    if objetivo is None:
        return hu
    g, b = par == T.GRIS, par == T.BLANCA
    if g.sum() < 500 or b.sum() < 500:
        return hu
    actual = float(np.median(hu[g]) - np.median(hu[b]))
    d = objetivo - actual
    if abs(d) < 0.2:
        return hu
    off = np.zeros(hu.shape, np.float32)
    off[g] = d / 2
    off[b] = -d / 2
    return hu + ndi.gaussian_filter(off, 0.8)


def estilo_escaner(hu, sem, tis, nivel, ruido, corte):
    """Nivel, grano y grosor de corte: el mismo paciente en dos escaneres distintos.

    El nivel del parenquima varia entre donantes reales (gris 49-59 HU segun el
    caso) y el grano tambien (sd 14-18 HU). Aqui se sortea por caso en vez de dejar
    el sigma fijo de `--denoise`.
    """
    out = hu + nivel * ((tis == T.ENCEFALO) | (tis == T.EXTRA))
    out = suaviza_parenquima(out, sem, sigma=ruido)
    if corte > 0.05:                       # grosor de corte: solo emborrona en z
        protege = ndi.binary_dilation(
            (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1), iterations=1)
        sm = ndi.gaussian_filter1d(out, corte, axis=2)
        out = np.where(protege, out, sm)
    return out


def load_gen(ckpt="gen_best.pt"):
    ck = torch.load(ROOT / "ckpt" / ckpt, map_location=DEV, weights_only=False)
    net = M.build().to(DEV)
    try:
        net.load_state_dict(ck["model"])
    except RuntimeError:
        # checkpoint con menos canales de etiqueta (p.ej. los 45 de antes de `par`):
        # se copian los aprendidos y los nuevos entran a cero -> se comporta
        # exactamente como el checkpoint viejo hasta que haya fine-tune.
        r = M.warm_start(net, ck["model"], verbose=False)
        print(f"checkpoint de menos canales: {r['iguales']} tensores tal cual, "
              f"{r['ampliados']} ampliados con ceros", flush=True)
    net.eval()
    val = ck.get("val") or ck.get("best")
    print(f"generador: {ckpt}, epoca {ck['epoch']+1}, val {val:.4f}")
    return net


def generate(variant="CoW completo", artery=None, frac=None, seed=None,
             steps=50, do_deform=False, out=None, net=None, ckpt="gen_best.pt",
             guidance=1.3, denoise=0.5, chimeric=False, synthetic=False, pac=None):
    """`pac`: botones de paciente (ver `paciente_aleatorio`). None = sortear del
    seed, {} = desactivar (comportamiento v1, todos los casos con el mismo aspecto)."""
    rng = np.random.default_rng(seed)

    quimera = []
    if synthetic:
        # Fase 2: PACIENTE entero sintetico. La cabeza (craneo/cerebro/LCR) y los
        # vasos vienen del modelo estadistico (paciente_ssm), deformados con un unico
        # campo -> ni la imagen, ni el arbol, ni la cabeza son de un paciente
        # concreto. `cow_edit` impone variante/oclusion sobre los vasos deformados.
        import paciente_ssm as PS
        sem, tis, par = PS.muestrear(rng)
        ves = np.zeros(sem.shape, np.uint8)
        m = (sem >= C.VESSEL0) & (sem <= C.VESSEL0 + C.N_VESSEL - 1)
        ves[m] = sem[m] - C.VESSEL0 + 1
        aff = np.load(ROOT / "sem" / "topaneu" /
                      f"{str(np.load(ROOT / 'ckpt' / 'paciente_ssm.npz')['tpl_stem'])}.npz")["affine"]
        case = "sintetico"
    else:
        case, sem, ves, tis, par, aff = pick_donor(variant, artery, rng)

    if chimeric:
        # Fase 0: recombina ramas distales de otros donantes -> arbol de ningun
        # paciente. Solo TopAneu (arbol GT de 36 clases; TopCoW no tiene M2/M3, A3...).
        pool_p = [p for p in sorted((ROOT / "sem" / "topaneu").glob("*.npz"))
                  if p.stem != case]
        rng.shuffle(pool_p)
        pool = [load_donor(p)[1] for p in pool_p[:6]]
        ves, quimera = arbol_quimerico(ves, pool, rng)

    ves2, vinfo = E.apply_variant(ves, variant)
    oinfo = {}
    if artery:
        if frac is None:
            frac = float(rng.uniform(0.35, 0.9))
        # E.occlude devuelve tambien una mascara de trombo; NO se usa: la oclusion
        # es la ausencia de contraste distal, sin coagulo hiperdenso. En arboles
        # sinteticos alguna arteria puede quedar demasiado corta para ocluir: en ese
        # caso se genera sin oclusion en vez de abortar.
        try:
            ves2, _, oinfo = E.occlude(ves2, artery, frac=frac, rng=rng, variante=variant)
        except ValueError as e:
            print(f"  (oclusion {artery} omitida: {e})", flush=True)
            oinfo = {"omitida": str(e)}

    sem2 = rebuild_sem(sem, ves2)
    if do_deform:
        sem2, tis, par = deform(rng, sem2, tis, par)   # el mismo campo a los tres
    tis, par = rellena_tejido(sem2, tis, par)          # el vaso apagado es parenquima
    tis, par = T.recorta_cuello(sem2, tis, par)        # y el cuello NO es encefalo

    # el paciente: atrofia, leucoaraiosis y calcio son EDICIONES DEL MAPA, igual que
    # la variante y la oclusion; el estilo del escaner va despues, sobre el HU.
    pac = paciente_aleatorio(rng) if pac is None else dict(pac)
    if pac:
        tis, par = atrofia_cortical(tis, par, pac["atrofia"])
        par = sembrar_leuco(tis, par, rng, pac["leuco"])
        par = sembrar_calcio(tis, par, rng, pac["calcio"])

    net = net or load_gen(ckpt)
    sched = M.sampler()          # DDIM: con DDPM los vasos salen a +14 HU (ver model.sampler)
    # `tis` y `par` van SIEMPRE: son los canales de tejido y de anatomia del modelo.
    # Omitir `tis` colapsaba el parenquima y el LCR al mismo gris (bug historico).
    x = M.sample(net, sched, sem2, DEV, tis=tis, par=par, steps=steps, seed=seed,
                 guidance=guidance,
                 progress=lambda i, n: print(f"  paso {i}/{n}", flush=True))
    hu = C.to_hu(x)
    if pac:
        # Mientras el checkpoint sea el de 45 canales, `par` no lo ve el pintor y la
        # anatomia la pone esta modulacion. Tras el fine-tune sobra: --pac plano.
        hu = modula_parenquima(hu, tis, par, pac["gb"], plano=pac.get("plano", 0.7))
        hu = ajusta_gris_blanca(hu, par, pac.get("gb_obj"))
        hu = estilo_escaner(hu, sem2, tis, pac["nivel"], pac["ruido"], pac["corte"])
    else:
        hu = suaviza_parenquima(hu, sem2, sigma=denoise)

    tag = variant.replace(" ", "-")
    if artery:
        tag += f"_ocl-{artery}-f{frac:.2f}"
    out = Path(out or ROOT / "out" / f"{tag}.nii.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    C.save_nifti(out, hu.astype(np.float32), aff)
    C.save_nifti(str(out).replace(".nii.gz", "_sem.nii.gz"), sem2.astype(np.int16), aff)
    # `tis` y `par` tambien: son con lo que se mide luego el caso (contraste
    # gris-blanca, cuanto LCR ha puesto la atrofia) y con lo que se elige el corte
    C.save_nifti(str(out).replace(".nii.gz", "_tis.nii.gz"), tis.astype(np.int16), aff)
    C.save_nifti(str(out).replace(".nii.gz", "_par.nii.gz"), par.astype(np.int16), aff)

    info = {"donante": case, "variante": variant, "cambios": vinfo,
            "oclusion": oinfo, "quimera": quimera,
            "paciente": {k: (round(v, 2) if isinstance(v, float) else v)
                         for k, v in pac.items()},
            "salida": str(out)}
    print(json.dumps(info, indent=1, ensure_ascii=False))
    return hu, sem2, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="CoW completo")
    ap.add_argument("--artery", default=None)
    ap.add_argument("--frac", type=float, default=None,
                    help="posicion del trombo en el segmento (0=proximal, 1=distal)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=1.3,
                    help="amplifica la condicion en el muestreo -> intensidad del "
                         "vaso. 1.0=normal (~66%% del real), 1.3=iguala el real. "
                         "Ver model.sample")
    ap.add_argument("--denoise", type=float, default=0.5,
                    help="sigma del suavizado del parenquima (protege vaso/hueso). "
                         "0.5 iguala el grano al real, 0=desactivado")
    ap.add_argument("--deform", action="store_true")
    ap.add_argument("--chimeric", action="store_true",
                    help="recombina ramas distales de varios donantes -> arbol de "
                         "ningun paciente (solo TopAneu). Fase 0 de vasos sinteticos")
    ap.add_argument("--synthetic", action="store_true",
                    help="geometria del vaso del modelo estadistico (arbol_ssm) + "
                         "craneo plantilla -> ni imagen ni arbol de un paciente. "
                         "Requiere haber corrido: python arbol_ssm.py fit")
    ap.add_argument("--pac", default="plano",
                    help="variacion de paciente (atrofia, leucoaraiosis, calcio, "
                         "contraste gris-blanca, nivel/grano del escaner): "
                         "plano (por defecto) = la anatomia la pinta el modelo | "
                         "auto = ademas modula el HU con las etiquetas, que tras el "
                         "fine-tune la cuenta DOS VECES (medido: +22.8 HU de "
                         "gris-blanca en vez de +12/+16) | off = ninguna (v1)")
    ap.add_argument("--gb", type=float, default=11.0,
                    help="contraste gris-blanca objetivo en HU. El pintor tiende a "
                         "+15/+19 y se ve a rayas; los donantes reales estan en "
                         "+12/+16 y por debajo queda mas homogeneo. 0 = plano")
    ap.add_argument("--atrofia", type=int, default=None, help="0-3, fuerza el valor")
    ap.add_argument("--leuco", type=int, default=None, help="Fazekas 0-3")
    ap.add_argument("--calcio", type=int, default=None, help="focos extra de calcio")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default="gen_best.pt")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        ds = donors()
        print(f"{len(ds)} donantes\n\nvariantes:")
        for v in E.VARIANTS:
            n = sum(1 for p in ds if v in E.available_variants(load_donor(p)[1]))
            print(f"  {v:28s} ({n} donantes)")
        print("\narterias ocluibles:")
        for x in C.OCCLUDABLE:
            print(f"  {x}")
        return

    # el paciente se sortea AQUI y no dentro de `generate`, para que dos corridas con
    # el mismo seed tengan el mismo paciente y solo cambie lo que se quiere comparar
    pac = {} if a.pac == "off" else paciente_aleatorio(np.random.default_rng(a.seed))
    if a.pac == "plano":       # la anatomia la pinta el modelo; el HU no se modula.
        pac["gb"] = 0.0        # el aplanado de manchas (`plano`) SI se mantiene
    if pac:
        pac["gb_obj"] = a.gb
    for k, v in (("atrofia", a.atrofia), ("leuco", a.leuco), ("calcio", a.calcio)):
        if v is not None:
            pac[k] = v

    generate(a.variant, a.artery, a.frac, a.seed, a.steps, a.deform, a.out,
             ckpt=a.ckpt, guidance=a.guidance, denoise=a.denoise, chimeric=a.chimeric,
             synthetic=a.synthetic, pac=pac)


if __name__ == "__main__":
    main()
