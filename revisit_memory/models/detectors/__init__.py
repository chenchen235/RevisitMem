"""Four bi-temporal change detectors of ContUrbanCD's comparison table, behind one interface.

  siamdiff       FC-Siam-diff, Daudt et al., ICIP 2018
  snunet         SNUNet-CD with ECAM, Fang et al., GRSL 2021
  bit            Bitemporal Image Transformer, Chen et al., TGRS 2021
  scratchformer  ScratchFormer, Noman et al., TGRS 2024

The model code is the official code: see the header of every vendored file and SOURCES.json.
Constructor arguments, initialisation, optimiser and initial learning rate are those of the
official training scripts, with one difference that favours BIT: its official script draws the
ResNet-18 weights anew after loading the ImageNet ones; here the ImageNet weights stay.

build(name) returns a network that takes the older and the newer image (uint8 RGB, B x 3 x H x W)
and returns the logit of "changed" (B x 1 x H x W, float32): the difference of the two class
outputs of the official network.
"""
import torch
from torch import nn

NAMES = ("siamdiff", "snunet", "bit", "scratchformer")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class TwoDates(nn.Module):
    def __init__(self, body, last):
        super().__init__()
        self.body, self.last = body, last
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, old, now):
        a, b = ((x.float() / 255 - self.mean) / self.std for x in (old, now))
        out = self.body(a, b)
        if self.last:               # the final prediction of a tuple or list of outputs
            out = out[-1]
        return (out[:, 1:2] - out[:, 0:1]).float()


def build(name, imagenet_resnet18=None):
    if name == "siamdiff":
        from .fc_siam_diff import SiamUnet_diff
        return TwoDates(SiamUnet_diff(3, 2), False)
    if name == "snunet":
        from .snunet import SNUNet_ECAM
        return TwoDates(SNUNet_ECAM(3, 2), True)
    if name == "bit":           # net_G=base_transformer_pos_s4_dd8 of scripts/run_cd.sh
        from . import bit_networks as bit
        body = bit.BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
                                    with_pos='learned', enc_depth=1, dec_depth=8)
        bit.init_weights(body, 'normal', 0.02)
        body.resnet.load_state_dict(torch.load(imagenet_resnet18, map_location="cpu"))
        return TwoDates(body, False)
    if name == "scratchformer":
        from .scratch_former import ScratchFormer
        from .bit_networks import init_weights      # models/networks.py of ScratchFormer has the same function
        body = ScratchFormer(embed_dim=256)
        init_weights(body, 'normal', 0.02)
        return TwoDates(body, True)
    raise KeyError(name)


def optimizer(name, net):
    """Optimiser and initial learning rate of the official training script."""
    params = net.body.parameters()
    if name == "siamdiff":
        return torch.optim.Adam(params, weight_decay=1e-4)
    if name == "snunet":
        return torch.optim.AdamW(params, lr=1e-3)
    if name == "bit":
        return torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=5e-4)
    if name == "scratchformer":
        return torch.optim.AdamW(params, lr=0.00041, betas=(0.9, 0.999), weight_decay=0.01)
    raise KeyError(name)
