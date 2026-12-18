import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, grid_size: int = 5,
                 spline_order: int = 2, scale_noise: float = 0.1,
                 scale_base: float = 1.0, scale_spline: float = 1.0,
                 base_activation=nn.SiLU, grid_range=(-1, 1)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.base_activation = base_activation()

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0])
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features * (grid_size + spline_order))
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (torch.rand(self.grid_size + self.spline_order, self.in_features, self.out_features) - 0.5)
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline * torch.ones_like(noise) + noise)
                .permute(2, 1, 0)
                .contiguous()
                .view(self.out_features, -1)
            )

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)] + 1e-8) * bases[:, :, :-1]
                + (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k] + 1e-8) * bases[:, :, 1:]
            )
        return bases.contiguous().view(x.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(self.b_splines(x), self.spline_weight)
        return base_output + spline_output


class _BaseKANClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden_dims, grid_size: int, spline_order: int):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        dims = [in_dim] + list(hidden_dims)
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            self.layers.append(KANLinear(d_in, d_out, grid_size=grid_size, spline_order=spline_order))
            self.norms.append(nn.LayerNorm(d_out))
        self.output_layer = KANLinear(dims[-1], num_classes, grid_size=grid_size, spline_order=spline_order)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        for layer, norm in zip(self.layers, self.norms):
            x = norm(layer(x))
        return self.output_layer(x)


class KANStaticClassifier(_BaseKANClassifier):
    def __init__(self, input_dim: int, num_classes: int, hidden_dims=(64, 32),
                 grid_size: int = 5, spline_order: int = 2):
        super().__init__(input_dim, num_classes, hidden_dims, grid_size, spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x[:, -1, :]
        return self._forward_features(x)


class KANWindowClassifier(_BaseKANClassifier):
    def __init__(self, input_dim: int, num_classes: int, window_size: int = 10,
                 hidden_dims=(32, 16), grid_size: int = 3, spline_order: int = 2):
        super().__init__(input_dim * window_size, num_classes, hidden_dims, grid_size, spline_order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.contiguous().view(x.size(0), -1)
        return self._forward_features(x)
