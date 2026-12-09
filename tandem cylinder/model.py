import csv
import json
import math

import torch
from torch import nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    def __init__(self, width, modes_y, modes_x):
        super().__init__()
        self.my, self.mx = modes_y, modes_x
        shape = (width, width, modes_y, modes_x)
        self.positive = nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) / width)
        self.negative = nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) / width)

    def forward(self, x):
        z = torch.fft.rfft2(x, norm="ortho")
        my = min(self.my, x.shape[-2] // 2)
        mx = min(self.mx, z.shape[-1])
        out = z.new_zeros(z.shape)
        out[:, :, :my, :mx] = torch.einsum(
            "bihw,iohw->bohw", z[:, :, :my, :mx], self.positive[:, :, :my, :mx])
        out[:, :, -my:, :mx] = torch.einsum(
            "bihw,iohw->bohw", z[:, :, -my:, :mx], self.negative[:, :, :my, :mx])
        return torch.fft.irfft2(out, s=x.shape[-2:], norm="ortho")


class FNO(nn.Module):
    def __init__(self, width=32, layers=4, modes_y=20, modes_x=32, padding=12, in_channels=24):
        super().__init__()
        self.padding = padding

        self.lift = nn.Conv2d(in_channels, width, 1)
        self.spectral = nn.ModuleList([
            SpectralConv2d(width, modes_y, modes_x) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.head = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, 3, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.lift(x)
        if self.padding:
            x = F.pad(x, (0, self.padding, 0, self.padding))
        for spectral, local in zip(self.spectral, self.local):
            x = F.gelu(spectral(x) + local(x))
        return self.head(x[:, :, :h, :w])


def dx(q, h):
    return torch.cat(((q[..., 1:2] - q[..., :1]) / h,
                      (q[..., 2:] - q[..., :-2]) / (2 * h),
                      (q[..., -1:] - q[..., -2:-1]) / h), dim=-1)


def dy(q, h):
    return torch.cat(((q[..., 1:2, :] - q[..., :1, :]) / h,
                      (q[..., 2:, :] - q[..., :-2, :]) / (2 * h),
                      (q[..., -1:, :] - q[..., -2:-1, :]) / h), dim=-2)


def lap(q, hx, hy):

    return ((q[..., 1:-1, 2:] - 2*q[..., 1:-1, 1:-1] + q[..., 1:-1, :-2]) / hx**2
            + (q[..., 2:, 1:-1] - 2*q[..., 1:-1, 1:-1] + q[..., :-2, 1:-1]) / hy**2)


def velocity_derivatives(velocity, hx, hy):
    u, v = velocity[:, :1], velocity[:, 1:2]
    ux, uy = dx(u, hx), dy(u, hy)
    vx, vy = dx(v, hx), dy(v, hy)
    return ux + vy, torch.cat((u*ux + v*uy, u*vx + v*vy), dim=1)


def get_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA-enabled PyTorch build and check the NVIDIA driver. No automatic CPU fallback.")
    return device


def validate_discretization(c):
    g, p, tr = c["grid"], c["physics"], c["training"]
    if min(g["nx"], g["ny"]) < 17 or not (g["xmin"] < -1 and g["xmax"] > 3 and g["ymin"] < -1 and g["ymax"] > 1):
        raise ValueError("Domain must contain both cylinders and downstream perturbations; each grid dimension >=17.")
    if min(p["dt"], p["eta"], p["interface_cells"]) <= 0:
        raise ValueError("Physical scale parameters must be positive.")
    if min(tr["steps"], tr["iterations_per_step"], tr["check_every"], tr["save_every"]) < 1:
        raise ValueError("Invalid training counts.")
    for k in ("momentum", "divergence", "outlet", "solid"):
        if c["tolerances"][k] <= 0 or c["loss"][k] <= 0:
            raise ValueError("Loss weights and tolerances must be positive.")
    width = p.get("interface_width")
    if width is not None and (not math.isfinite(width) or width <= 0):
        raise ValueError("interface_width must be positive or None.")
    d = c.get("diagnostics", {})
    points = d.get("surface_points", 512)
    if not isinstance(points, int) or points < 32 or points % 8:
        raise ValueError("surface_points must be a multiple of eight >=32 for circular quadrature.")
    if min(d.get("fluid_offset_widths", 3.0), d.get("radial_spacing_cells", 1.0)) <= 0:
        raise ValueError("Positive force sampling offsets required.")


def append_csv(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def surface_ring_spacing(physics):
    d = physics.c.get("diagnostics", {})
    cell = max(physics.hx, physics.hy)
    spacing = d.get("radial_spacing_cells", 1.0)*cell
    offset = max(d.get("fluid_offset_widths", 3.0)*physics.interface_width, 2*cell)
    return spacing, offset
