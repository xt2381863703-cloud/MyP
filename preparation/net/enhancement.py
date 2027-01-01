import torch
from torch import nn

from ..radar.scattering import SCATTER_FEATURES


class EchoEnhancer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv2d(channels + len(SCATTER_FEATURES), 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )
        nn.init.zeros_(self.filters[-1].weight)
        nn.init.zeros_(self.filters[-1].bias)

    def forward(self, echo, scattering):
        bins = torch.fft.fft(echo)
        magnitude = torch.log1p(1000 * bins.abs().flatten(1, 2) / echo.shape[-1])
        fields = torch.cat((magnitude, scattering.transpose(1, 2)), dim=1)
        features = fields.permute(1, 0, 2).unsqueeze(0)
        log_gain = self.filters(features)[0, 0].tanh() * 0.7
        # A common real gain per frame and range bin preserves the measured TX/RX phases.
        positive_range = (torch.arange(echo.shape[-1], device=echo.device) > 0) & (
            torch.arange(echo.shape[-1], device=echo.device) < echo.shape[-1] // 2
        )
        log_gain = log_gain * positive_range
        enhanced = torch.fft.ifft(bins * log_gain.exp()[:, None, None])
        return enhanced, log_gain
