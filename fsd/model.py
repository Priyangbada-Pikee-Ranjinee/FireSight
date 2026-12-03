"""MobileNetV3-Small (ImageNet-pretrained) with a stem inflated to C input channels + Grad-CAM."""
import os
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from .mobilenetv3 import mobilenetv3_small

WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights', 'mobilenetv3-small-55df8e1f.pth')


class FireNetT(nn.Module):
    """Early-fusion temporal classifier. channels: list of window channel indices (see window.CHANNELS)."""
    def __init__(self, channels, n_classes=2, pretrained=True, cam_layer=10):
        super().__init__()
        self.channels = list(channels)
        net = mobilenetv3_small()
        if pretrained and os.path.exists(WEIGHTS):
            net.load_state_dict(torch.load(WEIGHTS, map_location='cpu'))
        old = net.features[0][0]                       # Conv2d(3,16,3,2,1)
        new = nn.Conv2d(len(self.channels), old.out_channels, 3, 2, 1, bias=False)
        with torch.no_grad():
            w = old.weight                              # 16x3x3x3
            nw = torch.zeros(old.out_channels, len(self.channels), 3, 3)
            for j, c in enumerate(self.channels):
                nw[:, j] = w[:, c] if c < 3 else w.mean(1)   # motion channels start from mean RGB filter
            new.weight.copy_(nw)
        net.features[0][0] = new
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, n_classes)
        self.net = net
        self.cam_layer = cam_layer
        self._act = None

    def forward(self, x, keep_act=False):
        x = x[:, self.channels]
        for i, f in enumerate(self.net.features):
            x = f(x)
            if keep_act and i == self.cam_layer:
                x.retain_grad(); self._act = x
        x = self.net.conv(x)
        x = self.net.avgpool(x).flatten(1)
        return self.net.classifier(x)

    def gradcam(self, x, cls=1):
        """Grad-CAM (Selvaraju'17): L = ReLU(sum_k a_k A^k), a_k = GAP(dy/dA^k). Returns HxW in [0,1] + prob."""
        self.eval(); x = x.clone().requires_grad_(False)
        with torch.enable_grad():
            logits = self.forward(x, keep_act=True)
            self.zero_grad(); logits[:, cls].sum().backward()
            A, G = self._act, self._act.grad
            cam = Fn.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
            cam = Fn.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
            cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
        return cam.detach(), torch.softmax(logits, 1)[:, cls].detach()


def count_params(m):  return sum(p.numel() for p in m.parameters())
