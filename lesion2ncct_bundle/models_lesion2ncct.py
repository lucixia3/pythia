r"""
Modelos del modelo inverso (lesion2ncct): (base + máscara + COW) -> NCCT con lesión.

Generador RESIDUAL: parte de la `base` (NCCT con la lesión rellenada por el
contralateral sano) y aprende el RESIDUO que inserta la lesión. Así el parénquima
sano se hereda de la base y la red solo modela la lesión (hipodensidad + efecto masa).
  NCCT_sint = clamp(base + residuo)

Entrada (5 canales): [base, máscara, COW one-hot(3)].  Salida: 1 canal (NCCT [0,1]).
Discriminador: PatchGAN 3D COW-aware.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import UNet

N_COW = 3


class Gen3D(nn.Module):
    def __init__(self, n_cow=N_COW, res_scale=1.0):
        super().__init__()
        self.n_cow = n_cow
        self.res_scale = res_scale
        self.unet = UNet(
            spatial_dims=3,
            in_channels=2 + n_cow,            # base + máscara + COW one-hot
            out_channels=1,                   # residuo
            channels=(32, 64, 128, 256, 320),
            strides=(2, 2, 2, 2),
            num_res_units=2,
            dropout=0.1,
        )

    def _cond(self, base, mask, cow):
        b = base.shape[0]
        oh = F.one_hot(cow.view(b), self.n_cow).float()[:, :, None, None, None]
        oh = oh.expand(b, self.n_cow, *base.shape[2:])
        return torch.cat([base, mask, oh], dim=1)

    def forward(self, base, mask, cow):
        x = self._cond(base, mask, cow)
        res = torch.tanh(self.unet(x)) * self.res_scale     # residuo acotado
        return torch.clamp(base + res, 0.0, 1.0)


class PatchD3D(nn.Module):
    """PatchGAN 3D COW-aware: ve [ncct, máscara, COW one-hot]."""
    def __init__(self, n_cow=N_COW, ndf=32, n_layers=3):
        super().__init__()
        self.n_cow = n_cow
        c = 1 + 1 + n_cow
        layers = [nn.Conv3d(c, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        nf = ndf
        for n in range(1, n_layers):
            nf_prev, nf = nf, min(ndf * 2 ** n, ndf * 8)
            layers += [nn.Conv3d(nf_prev, nf, 4, 2, 1),
                       nn.InstanceNorm3d(nf, affine=True), nn.LeakyReLU(0.2, True)]
        nf_prev, nf = nf, min(ndf * 2 ** n_layers, ndf * 8)
        layers += [nn.Conv3d(nf_prev, nf, 4, 1, 1),
                   nn.InstanceNorm3d(nf, affine=True), nn.LeakyReLU(0.2, True)]
        layers += [nn.Conv3d(nf, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)

    def forward(self, ncct, mask, cow):
        b = ncct.shape[0]
        oh = F.one_hot(cow.view(b), self.n_cow).float()[:, :, None, None, None]
        oh = oh.expand(b, self.n_cow, *ncct.shape[2:])
        return self.model(torch.cat([ncct, mask, oh], dim=1))
