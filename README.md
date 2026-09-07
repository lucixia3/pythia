# Pythia

Synthetic stroke case generator. From **(circle-of-Willis variant + occlusion site
+ clinical phase)** it produces two volumes of the **same patient**: a **CT
angiography with the occlusion** and a **non-contrast CT with the infarct** in the
matching territory.

Nothing is inherited from a scan. Skull, parenchyma and arterial tree are carved
from a seed; the two images are painted by two diffusion models from Gaussian
noise. A case is fully reproducible from `(seed, parameters)`.

```
python genera.py --out case1 --variante "Acom ausente" --arteria R-M1 --frac 0.6 --fase 3
```

---

## What this repository contains

**Code only** — 29 files, ~300 KB. No weights, no atlases, no imaging data, no
generated cases.

To actually run the generator you need three things that live outside the repo:

| what | where it goes | required |
|---|---|---|
| CTA painter | `cta_gen/ckpt/gen_best.pt` | yes, to paint |
| NCCT painter | `ncct_gen/ckpt/ncct_best.pt` | yes, to paint |
| Territory atlas | `lesion2ncct_bundle/atlas/*.nii.gz`, or `PYTHIA_ATLAS` | yes, always |
| Ventricle model | `modelos/10_anatomia`, or `PYTHIA_MODELOS` | no — falls back to ellipsoids |

Without the painters, `--solo_mapa` still assembles the full label map on CPU in
about a minute. Without the ventricle model the run continues, but the ventricular
fraction drops from ~0.09 to ~0.02 of the intracranial compartment; `info.json`
records which path was taken.

### Environment variables

| variable | default | what it points at |
|---|---|---|
| `PYTHIA_ATLAS` | `<repo>/lesion2ncct_bundle` | territory and lesion-frequency atlases |
| `PYTHIA_MODELOS` | `<repo>/modelos` | external shape models (`10_anatomia`, `02_parenquima`) |
| `PYTHIA_CORPUS` | `<repo>/datos` | reference corpus, only for `lib/realismo_ncct.py` |
| `CONTROL_NCCT_DIR` | `<atlas>/control_ncct` | control NCCT pool, optional |

---

## Install

```cmd
git clone https://github.com/lucixia3/pythia.git
cd pythia
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Check it, without a GPU, in about a minute:

```cmd
python genera.py --out test --solo_mapa
```

If it prints `-> test (solo el mapa, ...s)` the anatomy side is in place.

---

## Usage

A full case takes about **27 minutes** on an RTX 6000 Ada and peaks at **38 GB of
VRAM**. Do not run two at once: two painters need 76 GB, and on Windows the driver
spills CUDA into system RAM instead of failing cleanly — the process starts, runs
about 68x slower, and can take the machine down.

```cmd
python genera.py --out case1                                   # everything random
python genera.py --out case2 --sano --seed 5                   # healthy, no infarct
python genera.py --out case3 --arteria L-ICA-C6-C7 --fase 4    # marked carotid infarct
```

Without `--seed` every call draws its own patient — skull, arterial tree and
infarct shape. The seed is printed on the first line and written to `info.json`,
so passing it back reproduces the case exactly.

A batch, in PowerShell:

```powershell
1..20 | ForEach-Object { python genera.py --out "batch\case$_" --seed $_ }
```

Roughly 9 hours in series. Resumable by hand: finished cases have an `img.npz`, so
skip the ones that already exist.

### Options

| option | what it does |
|---|---|
| `--variante` | circle-of-Willis variant, 12 of them: `CoW completo`, `Acom ausente`, `PCA fetal derecha`, `A1 hipoplasica izquierda`… The tree is always generated complete, so all 12 are reachable |
| `--arteria` | where to occlude: `R-M1`, `L-ICA-C6-C7`, `BA`, `R-P1P2`, `L-M2`… 18 sites |
| `--frac` | occlusion grade, 0 to 1. Drawn from 0.20–0.80 by default |
| `--fase` | how visible the infarct is: `1` hidden · `2` subtle · `3` evident · `4` marked |
| `--sano` | no occlusion, no infarct |
| `--seed` | drawn per call unless given; written to `info.json` |
| `--pasos` | diffusion steps, 25 by default. 50 measures the same and takes twice as long |
| `--solo_mapa` | assemble and stop: writes `S.npz` without painting. Seconds, CPU only |
| `--sin_barra` | no progress bar, plain log lines instead |

### Output

| file | what it is |
|---|---|
| `cta.nii.gz` | the CT angiography |
| `ncct.nii.gz` | the non-contrast CT of the same patient, straight from the painter |
| `les.nii.gz` | infarct mask; its value is the phase (1–4) |
| `ves.nii.gz` | the occluded arterial tree |
| `ves_int.nii.gz` | the intact tree. Subtracting the previous one gives what the occlusion switched off |
| `S.npz` | the full semantic map |
| `info.json` | variant, occlusion, switched-off segments, territories, ml, phase, skull and tree parameters |

Every volume carries its affine, so they overlay in any viewer with no
registration. They read in **radiological convention**: patient right on the left
of the screen.

---

## How it works

```
seed ──> arbol.py      polyline arterial tree, spheres swept along each segment
     ──> cabeza.py     skull + parenchyma, degree-6 spherical harmonics on PCA modes
             │
             v
        ensambla.py    CoW variant -> occlusion -> dead territories -> infarct
             │
             v
          S.npz        semantic label map (41 sem + 4 tis + 4 par + 4 lesion channels)
             │
             v
         pinta.py      two frozen SPADE diffusion painters -> CTA + NCCT
```

**The variant and the occlusion are not model inputs.** They are edits of the label
map that goes into SPADE. That is why variant × occlusion combinations absent from
the training data still work.

**Occluding means removing contrast, not painting a clot.** Where an M2 is occluded
the generator sees *parenchyma* — which is what a real angiogram shows: the vessel
stops existing past the occlusion point.

The circle of Willis is treated as a **flow graph**. Sources are the two cervical
ICAs and the two vertebrals; a segment only opacifies if it is still reachable from
a source. So an occluded ICA infarcts the ACA territory when the Acom is absent,
and does not when it is patent.

### Layout

| | |
|---|---|
| `genera.py` | the only entry point: seed → complete case |
| `synthetic_anatomy/arbol.py` | arterial tree: seed → graph + labelled vessel volume |
| `synthetic_anatomy/cabeza.py` | skull and parenchyma: seed → `sem` / `tis` / `par` |
| `synthetic_anatomy/ventriculos.py` | ventricle shape model used by `cabeza.py` |
| `synthetic_anatomy/ensambla.py` | tree + head + variant + occlusion + infarct → full label map |
| `synthetic_anatomy/pinta.py` | runs the two frozen painters → CTA and NCCT |
| `cta_gen/common.py` | canonical grid (0.6 mm, 256×256×192), label space, NIfTI I/O |
| `cta_gen/cow_edit.py` | vessel map editing: variant and occlusion, as a flow graph |
| `cta_gen/tejidos.py` | splits SOFT into brain / extracranial / CSF and grey / white |
| `cta_gen/territorios.py` | switched-off segments → parenchymal territories |
| `cta_gen/model.py` | CTA diffusion network and sampler |
| `cta_gen/generate.py` | tissue filling, HU styling, painter loading |
| `ncct_gen/common_ncct.py` | NCCT label vocabulary; extends the CTA one, which is what makes both images the same patient |
| `ncct_gen/infarto.py` | occlusion → infarct mask in the patient slab |
| `ncct_gen/model_ncct.py` | NCCT network: same architecture, 53 label channels |
| `ncct_gen/generate_ncct.py` | paints the NCCT |
| `lib/` | mask export, progress bar, optional post-processing, viewing and measurement helpers |

`synthetic_anatomy/configs/` holds aggregate statistics only — means, standard
deviations and PCA modes. No subject-level content.

---

## Calibration

The head is **not calibrated against anatomical truth but against the distribution
each painter was trained on**, which is the only thing the painter can notice. Grey
mantle thickness and sulcal threshold are solved by bisection until the measured
fractions are hit; ventricles are fitted to a volume target and the result is
recorded in `info.json`.

As a fraction of the intracranial compartment:

| | ventricles | total CSF | grey matter |
|---|---|---|---|
| real NCCT reference | 0.088 | 0.206 | — |
| **synthetic** | **0.115** | 0.143 | 0.610 |

Ventricles reach 99.9 % of the requested target.

**The head comes out truncated at the top, and that is not a bug.** The canonical
grid is 154×154×115 mm and a whole head does not fit. It is generated complete in
continuous space and the grid is cropped — which is exactly how the training
volumes were truncated, so the painter sees the same distribution.

### Clinical phase

The phase controls infarct conspicuity through the NCCT painter's guidance:

| phase | guidance | resulting lesion | percentile in real infarcts |
|---|---|---|---|
| 1 hidden | 1.4 | ≈ −1 HU | p90 |
| 2 subtle | 1.8 | ≈ −2.5 HU | p50 |
| 3 evident | 2.4 | ≈ −4 HU | p25 |
| 4 marked | 2.8 | ≈ −5.5 HU | p10 |

Reference: acute infarcts measured against their contralateral mirror — median
**−2.4 HU**, p25 −3.7, p10 −5.2. An acute stroke on non-contrast CT really is
faint; that is why CTA and perfusion exist. Guidance above 2.8 produces infarcts
more marked than 90 % of real ones.

---

## Known limitations

**The brain is cut off at the top.** The slab is 192 slices and there is still
brain in the last one: the vertex is missing, some 10–15 mm. `ncct.nii.gz` is
written exactly as the painter produces it. If the correction is wanted — level the
top 10 slices, drop the last one, pull CSF down to 8 HU — run it afterwards on the
finished case and it leaves a separate `ncct_post.nii.gz`:

```cmd
python lib\postproceso.py --caso case1 --escribe
```

**White matter does not darken inside the infarct.** Grey drops about 5 HU and
white does not move, when it should drop somewhat. Cortical infarcts read well;
deep ones read fainter than they should.

**`lib/infarto_real.py` and `lib/realismo_ncct.py` are measurement tools**, not part
of the generator, and they need a reference corpus that is not distributed here.

---

## Performance

| stage | time | resource |
|---|---|---|
| assemble the map | ~60 s | CPU |
| paint the CTA | ~13 min | 38 GB VRAM |
| paint the NCCT | ~13 min | 38 GB VRAM |
| export masks | ~15 s | CPU |

25 diffusion steps were measured against 50 on the same case: +290 vs +295 HU of
vessel contrast, +4.4 vs +4.4 of grey–white. Indistinguishable, half the time.
Below 15 steps grey–white differentiation starts to fall.

---

## Note

Everything this repository produces is synthetic. The outputs are not real patient
images and must not be used for clinical decisions.
