"""Slice helpers in radiological convention."""
import numpy as np


def _comprueba(affine):
    if affine is None:
        return
    try:
        import nibabel as nib
        cod = nib.aff2axcodes(affine)
    except Exception:
        return
    if cod[0] not in ("R", "L"):
        raise ValueError(f"el eje 0 no es izquierda-derecha: {cod}")
    return cod[0]


def axial(vol, z, affine=None):
    lado = _comprueba(affine)
    m = np.rot90(vol[:, :, z])
    return np.fliplr(m) if lado != "L" else m


def coronal(vol, y, affine=None):
    lado = _comprueba(affine)
    m = np.rot90(vol[:, y, :])
    return np.fliplr(m) if lado != "L" else m


def sagital(vol, x):
    return np.rot90(vol[x, :, :])


def marca_lado(ax, texto=("D", "I"), color="#ffd24a", fontsize=9):
    ax.text(0.02, 0.5, texto[0], transform=ax.transAxes, color=color,
            fontsize=fontsize, va="center", ha="left", fontweight="bold")
    ax.text(0.98, 0.5, texto[1], transform=ax.transAxes, color=color,
            fontsize=fontsize, va="center", ha="right", fontweight="bold")
