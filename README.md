# Pythia

Synthetic stroke case generator. From a **clinical request** (circle-of-Willis variant,
occlusion site, occlusion extent and infarct phase) it produces two volumes of the **same
synthetic patient**: a **CT angiography with the occlusion** and a **non-contrast CT with the
infarct** in the territory that the occlusion leaves without flow.

No patient voxel or label map enters a case. The head and brain come from a generative
anatomy model (VAE + latent diffusion), the arterial tree from a parametric model, and the two
images are painted from Gaussian noise by two diffusion networks. A case is fully reproducible
from `(seed, parameters)`.

```
python genera.py --out case1 --variante "Acom ausente" --arteria R-ICA-C6-C7 --fase 4
```

This is the configuration used in the article (learned anatomy, parametric tree, no distal
branches, recalibrated NCCT guidance).

---

## What this repository contains

Code (generation, training and evaluation), plus the territory atlas. No network weights, no imaging
data, no generated cases.

To paint you need four weight files that are not in the repository:

| what | where it goes |
|---|---|
| CTA painter | `cta_gen/ckpt/gen_best.pt` |
| NCCT painter | `ncct_gen/ckpt/ncct_best.pt` |
| Anatomy VAE | `anatomia_aprendida/ckpt/vae.pt` |
| Anatomy latent diffusion | `anatomia_aprendida/ckpt/ldm_elegido.pt` |

With the two anatomy files only, `--solo_mapa` assembles the full label map (head, tree,
variant, occlusion, infarct) without painting.

**Territory atlas.** `lesion2ncct_bundle/atlas/atlas_territories.nii.gz` is level 2 of the
arterial territory atlas of Liu et al. (2023, Sci Data 10:74), redistributed under CC BY-SA 4.0
(see `lesion2ncct_bundle/atlas/LEEME.md`).

**Infarct seed.** In the article the starting point of the infarct inside its territory was
drawn from a lesion-frequency map derived from institutional data. That map is not distributed:
without it the code draws the starting point uniformly inside the territory. `info.json`
records which one was used (`lesion.prior`).

---

## Install

```cmd
git clone https://github.com/lucixia3/pythia.git
cd pythia
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Check the anatomy side (about a minute):

```cmd
python genera.py --out test --solo_mapa --seed 6001
```

---

## Usage

A full case takes about **27 minutes** on an RTX 6000 Ada and peaks at **38 GB of VRAM**.
Do not run two at once.

```cmd
python genera.py --out case1                                   # everything random
python genera.py --out case2 --sano --seed 5                   # healthy, no infarct
python genera.py --out case3 --arteria L-ICA-C6-C7 --fase 4    # marked carotid infarct
```

Without `--seed` every call draws its own patient. The seed is written to `info.json`, so
passing it back reproduces the case exactly.

### Options

| option | what it does |
|---|---|
| `--variante` | circle-of-Willis variant, 12 of them: `CoW completo`, `Acom ausente`, `PCA fetal derecha`, `A1 izquierda ausente`… If not given, it is drawn with the weights of `synthetic_anatomy/configs/cow_variants.yaml` |
| `--arteria` | occlusion site, 22 of them: `R-M1`, `L-ICA-C6-C7`, `R-ICA-C1-C5`, `BA`, `R-VA`, `R-P1P2`, `L-M2`… Drawn if not given |
| `--frac` | position of the thrombus along the segment, 0 to 1. Drawn from 0.20–0.80 by default |
| `--fase` | infarct phase: `1` occult · `2` subtle · `3` evident · `4` marked |
| `--sano` | no occlusion, no infarct |
| `--seed` | drawn per call unless given; written to `info.json` |
| `--anatomia` | `aprendida` (default, the article's) or `sintetica` (parametric head) |
| `--pasos` | diffusion steps, 25 by default |
| `--solo_mapa` | assemble and stop: writes the label map without painting |
| `--sin_barra` | no progress bar, plain log lines instead |

### Output

| file | what it is |
|---|---|
| `cta.nii.gz` | the CT angiography |
| `ncct.nii.gz` | the non-contrast CT of the same patient |
| `les.nii.gz` | infarct mask; its value is the phase (1–4) |
| `ves.nii.gz` | the occluded arterial tree |
| `ves_int.nii.gz` | the intact tree. Subtracting the previous one gives what the occlusion switched off |
| `S.npz` | the full semantic map |
| `info.json` | variant, occlusion, switched-off segments, territories, ml, phase |

Volumes carry their affine and read in radiological convention.

---

## How it works

```
seed ──> anatomia_aprendida      head and tissues: VAE + latent diffusion
     ──> synthetic_anatomy/arbol parametric 36-segment arterial tree
             │
             v
        ensambla.py    CoW variant -> occlusion -> flow graph -> dead territories -> infarct
             │
             v
          S.npz        semantic label map
             │
             v
         pinta.py      two SPADE diffusion painters -> CTA + NCCT
```

The variant and the occlusion are **edits of the label map**, not model inputs.

The circle of Willis is a **flow graph** (`cta_gen/cow_edit.py`). Sources are the two cervical
ICAs and the two vertebrals; a segment opacifies only if it is still reachable from a source.
Communicating arteries (Acom, Pcom) carry flow both ways; the rest only antegrade.

### Change on 30-12-2026: absent A1 and fetal PCA in the flow graph

`apply_variant` removes the voxels of an absent A1 or of the P1 of a fetal PCA, but the segment
label (A1A2, P1P2) stays present, and the flow graph kept the ICA→A1A2 and BA→P1P2 edges. An
occlusion could therefore be compensated through a connection that the variant had removed
(for example, an ICA occlusion with a fetal PCA rescued from the basilar). `cortes_variante()`
now removes those edges, so the ACA of an absent A1 fills only through the Acom and a fetal PCA
only through its Pcom. On the parametric trees 6 of 73 variant × site combinations change
territory; none of the 46 cases of the article does.

### NCCT guidance by phase

| phase | guidance |
|---|---|
| 1 occult | 0.84 |
| 2 subtle | 1.24 |
| 3 evident | 2.13 |
| 4 marked | 2.8 |

Recalibrated so that the median infarct contrast of each phase falls in the centre of its class.
Override with `--guidance_fases`.

### Layout

| | |
|---|---|
| `genera.py` | the only entry point: seed → complete case |
| `anatomia_aprendida/modelo.py` | anatomy VAE and latent diffusion (training and sampling) |
| `synthetic_anatomy/cabeza_aprendida.py` | samples a head and its tissues from the anatomy model |
| `synthetic_anatomy/arbol.py` | parametric arterial tree |
| `synthetic_anatomy/cabeza.py`, `ventriculos.py` | parametric head (`--anatomia sintetica`) |
| `synthetic_anatomy/ensambla.py` | head + tree + variant + occlusion + infarct → label map |
| `synthetic_anatomy/pinta.py` | runs the two painters |
| `cta_gen/cow_edit.py` | variant and occlusion on the vessel map, as a flow graph |
| `cta_gen/territorios.py` | switched-off segments → parenchymal territories |
| `cta_gen/` | label space, tissues, CTA network |
| `ncct_gen/` | NCCT label space, infarct mask, NCCT network |
| `lesion2ncct_bundle/` | territory atlas and shape helpers used by `territorios.py` |
| `lib/` | mask export, progress bar, post-processing, AISD preparation and viewing helpers |
| `segmentador_tejidos/` | tissue segmenter used to label the training data |
| `evaluacion/` | scripts behind the results of the article |
| `rutas.py` | data and model locations (`PYTHIA_DATOS`, `PYTHIA_MODELOS`) |

---

## Training

Data and weights are found through two environment variables (`rutas.py`):
`PYTHIA_DATOS` (public datasets, default `datos/`) and `PYTHIA_MODELOS` (external models, default
`modelos/`).

| step | script |
|---|---|
| tissue segmenter used to label the training maps | `segmentador_tejidos/prep.py`, `train_seg.py`, `prep_cq500.py` |
| CTA corpus (TopCoW, TopAneu, ISLES'24) | `cta_gen/prep.py`, `cta_gen/train_seg.py`, `cta_gen/pseudolabel.py` |
| occlusion recipes for augmentation | `cta_gen/oclusiones.py` |
| CTA painter | `cta_gen/train_gen.py` |
| NCCT corpus (ISLES'24 pairs) | `ncct_gen/datos.py`, `ncct_gen/qc_datos.py` |
| NCCT painter (warm start from the CTA painter) | `ncct_gen/train_ncct.py` |
| anatomy model (VAE + latent diffusion) | `anatomia_aprendida/prep.py`, `modelo.py`, `elige_ckpt.py` |

## Evaluation

`evaluacion/` holds the scripts behind the results of the article. They expect the generated cases in
`casos_aprendida/` and write to `validacion_v28/`.

| result | scripts |
|---|---|
| intensity, anatomy and vessel fidelity | `valida_fidelidad.py`, `valida_lote.py`, `valida_v28b.py`, `anatomia_lote.py`, `densidad_cruda.py`, `validacion_v28/contraste_vaso_unico.py` |
| FID / KID (Inception, RadImageNet) | `fid_medico.py`, `fid_cerebro.py`, `fid_mismo_n.py`, `validacion_v28/revision_media/reconcilia/` |
| NCCT guidance by phase | `valida_guidance.py`, `guidance_pareado.py`, `calibra_infarto.py` |
| memorization against all training data | `memorizacion_entrenamiento.py`, `figura_memorizacion_entrenamiento.py` (helpers in `figura_memorizacion.py`, `memorizacion_publica.py`, `memorizacion_mapas_lote.py`) |
| downstream segmentation (nnU-Net) | `nnunet_util.py`, `nnunet_aprendida.py`, `nnunet_subconjuntos.py`, `nnunet_controles.py`, `recalibra_aisd.py`, `utilidad_estadistica.py`, `precision_f1.py`, `compara_controles.py`, `validacion_v28/utilidad_estadistica/`, `validacion_v28/aisd_calibracion_23.py` |
| consistency of generated images | `segmenta_generados.py`, `analisis_fallos.py`, `control_oclusion.py`, `control_oclusion_distal.py` (occlusion visibility as absent distal filling, with the false-absence control on patent segments) |
| baselines (SPADE GAN, intensity, MAISI) | `baseline_gan/`, `baseline_gan_cta/`, `baseline_intensidad.py`, `maisi_baseline.py`, `maisi_propias.py` |
| variant × occlusion combinations | `validacion_v28/combinaciones.py` |
| territory model against registry infarcts | `ablacion_grafo.py`, `ablacion_grafo_v2.py`, `ablacion_grafo_lsa.py`, `ablacion_grafo_a1.py` (the registry data are not distributed) |

## Known limitations

The brain is cut at the top of the 192-slice grid (10–15 mm of vertex missing). In the NCCT the
skull base, where bone and air meet, comes out mottled. See the article for the full evaluation.

---

## Note

Everything this repository produces is synthetic. The outputs are not real patient images and
must not be used for clinical decisions.
