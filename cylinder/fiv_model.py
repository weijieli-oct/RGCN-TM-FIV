import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from model import (CylinderPhysics, cylinder_ring_grid, dx, dy, lap, surface_force_diagnostics,
                   surface_ring_spacing, validate_discretization, velocity_derivatives)


class FIVState(NamedTuple):
    velocity: torch.Tensor
    pressure: torch.Tensor
    body: torch.Tensor  # y/D, dy*/dt*, d²y*/dt*²


def newmark(body, acceleration, dt):
    """Newmark average acceleration (beta=1/4, gamma=1/2)."""
    y, speed, previous_acceleration = body.unbind(dim=1)
    next_speed = speed + 0.5*dt*(previous_acceleration + acceleration)
    next_y = y + 0.5*dt*(speed + next_speed)
    return torch.stack((next_y, next_speed, acceleration), dim=1)


FLUID_GATES = ("momentum", "divergence", "outlet", "solid", "body_momentum")


def gate_keys(config):
    if config["motion"]["kind"] == "prescribed":
        return (*FLUID_GATES, "interface")
    return {
        "M1": (),
        "M2": ("structure", "kinematics", "coupling"),
        "M3": (*FLUID_GATES, "coupling"),
        "M4": (*FLUID_GATES, "interface", "structure", "kinematics", "coupling"),
        "M5": (*FLUID_GATES, "interface", "structure", "kinematics", "coupling"),
    }[config["method"]]


def coupling_change(before, after, before_force, after_force):
    """Maximum update of (y*, v*, a*, F_L*) between iterates at the same time."""
    body_update = (after.body-before.body).abs().amax(dim=1)
    return torch.maximum(body_update, (after_force[:, 1]-before_force[:, 1]).abs())


def validate_fiv(c):
    validate_discretization(c)
    cases, tr = c["cases"], c["training"]
    ur = cases["reduced_velocities"]
    positives = [cases["re"], cases["mass_ratio"], tr["lr"], tr["structure_lr"], tr["clip_grad"], *ur]
    if not ur or len(set(ur)) != len(ur) or not all(math.isfinite(x) and x > 0 for x in positives):
        raise ValueError("Use a fixed positive Re, positive mass ratio and distinct positive reduced velocities.")
    nonnegative = [cases["damping_ratio"], cases["amplitude"], c["summary_start"]]
    if not all(math.isfinite(x) and x >= 0 for x in nonnegative):
        raise ValueError("Damping, perturbation amplitude and statistics start must be finite and nonnegative.")
    if not isinstance(tr["batch_size"], int) or tr["batch_size"] < 1:
        raise ValueError("FIV batch_size must be a positive integer.")
    for group, terms in (("loss", ("body_momentum", "structure", "interface")),
                         ("tolerances", ("body_momentum", "structure", "interface", "kinematics", "coupling"))):
        for term in terms:
            value = c[group][term]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{group}.{term} must be finite and positive.")
    motion, coupling = c["motion"], c["coupling"]
    if c["method"] not in {"M1", "M2", "M3", "M4", "M5"} or c["load_model"] not in {"surface", "volume"}:
        raise ValueError("Unknown method or load model.")
    if motion["kind"] not in {"free", "prescribed"} or not all(
            math.isfinite(motion[key]) and motion[key] > 0 for key in ("amplitude", "frequency")):
        raise ValueError("Use free motion or a prescribed harmonic motion with positive amplitude and frequency.")
    if motion["kind"] == "prescribed" and c["method"] != "M4":
        raise ValueError("Prescribed-motion verification uses M4 fluid/interface gates only.")
    if (not isinstance(coupling["max_iterations"], int) or coupling["max_iterations"] < 2
            or not 0 < coupling["relaxation"] <= 1):
        raise ValueError("Coupling needs at least two iterations and relaxation in (0, 1].")
    if (not isinstance(tr["replay_capacity"], int) or tr["replay_capacity"] < 1
            or not math.isfinite(tr["replay_weight"]) or tr["replay_weight"] <= 0):
        raise ValueError("Replay capacity and weight must be positive.")


class FIVPhysics(CylinderPhysics):
    input_channels = 17

    def __init__(self, config, device):
        super().__init__(config, device)
        cases = config["cases"]
        self.gates = gate_keys(config)
        self.prescribed = config["motion"]["kind"] == "prescribed"
        self.dt = config["physics"]["dt"]
        self.ur = torch.tensor(cases["reduced_velocities"], device=device)
        self.re = torch.full_like(self.ur, cases["re"])

        self.mass = cases["mass_ratio"]*math.pi/4
        self.omega_n = 2*math.pi/self.ur
        self.stiffness = self.mass*self.omega_n.square()
        self.damping = 2*cases["damping_ratio"]*self.mass*self.omega_n
        self.freestream = torch.cat((torch.full_like(self.x, self.inlet(0.0)), torch.zeros_like(self.x)), dim=1)
        self.weights = self.x.new_ones(self.x.shape) * (self.hx*self.hy)
        self.weights[..., [0, -1], :] *= 0.5
        self.weights[..., :, [0, -1]] *= 0.5
        self.area = math.pi/4
        spacing, offset = surface_ring_spacing(self)
        clearance = 0.5 + max(offset + 2*spacing + max(self.hx, self.hy), 6*self.interface_width)
        g = config["grid"]
        self.y_limits = (g["ymin"] + clearance, g["ymax"] - clearance)
        if min(-g["xmin"], g["xmax"]) <= clearance or not self.y_limits[0] < 0 < self.y_limits[1]:
            raise ValueError("Domain is too small for the immersed cylinder and force sampling rings.")
        if self.prescribed and config["motion"]["amplitude"] >= min(-self.y_limits[0], self.y_limits[1]):
            raise ValueError("Prescribed motion exceeds the available clearance.")
        self.coords = torch.cat((2*(self.x-g["xmin"])/(g["xmax"]-g["xmin"])-1,
                                 2*(self.y-g["ymin"])/(g["ymax"]-g["ymin"])-1), dim=1)

    def geometry(self, body):
        y_relative = self.y - body[:, 0, None, None, None]
        radius = (self.x.square() + y_relative.square()).clamp_min(1e-12).sqrt()
        chi = 0.5*(1 - torch.tanh((radius - 0.5)/self.interface_width))
        wall_y = body[:, 1, None, None, None]
        wall_velocity = torch.cat((torch.zeros_like(wall_y), wall_y), dim=1)
        return radius, chi, wall_velocity

    def inlet(self, time):
        return 1.0

    def prescribed_body(self, time, case_slice):
        motion = self.c["motion"]
        omega = 2*math.pi*motion["frequency"]
        y = motion["amplitude"]*math.cos(omega*time)
        speed = -omega*motion["amplitude"]*math.sin(omega*time)
        return self.ur.new_tensor([y, speed, -omega**2*y]).expand(len(self.ur[case_slice]), -1)

    def initial_state(self):

        body = (self.prescribed_body(0.0, slice(None)) if self.prescribed
                else self.ur.new_zeros((len(self.ur), 3)))
        radius, _, _ = self.geometry(body)
        s = ((radius - 0.5)/0.65).clamp(0, 1)
        psi = (self.y-body[:, 0, None, None, None])*s.pow(3)*(10 - 15*s + 6*s.square())
        base = torch.cat((dy(psi, self.hy), -dx(psi, self.hx)), dim=1)
        perturbation = super().initial(torch.full_like(self.ur, self.c["cases"]["amplitude"]))
        velocity = (base + perturbation)*self.free + self.freestream*(1-self.free)
        return FIVState(velocity, torch.zeros_like(velocity[:, :1]), body)

    def acceleration_from_load(self, previous_body, force_y, case_slice):
        y0, v0, _ = newmark(previous_body, torch.zeros_like(force_y), self.dt).unbind(dim=1)
        k, c = self.stiffness[case_slice], self.damping[case_slice]
        effective_mass = self.mass + 0.5*self.dt*c + 0.25*self.dt**2*k
        return (force_y-c*v0-k*y0)/effective_mass

    def step(self, model, previous, acceleration, case_slice, body=None):
        if body is None:
            body = newmark(previous.body, acceleration, self.dt)
        radius, chi, wall_velocity = self.geometry(body)
        _, old_mask, _ = self.geometry(previous.body)
        b, _, ny, nx = previous.velocity.shape
        conditions = torch.stack((self.re[case_slice]/100, torch.ones_like(acceleration),
                                  torch.full_like(acceleration, self.dt), body[:, 1], self.ur[case_slice]/10), dim=1)
        extra = torch.stack((previous.body[:, 0], previous.body[:, 1], body[:, 0],
                             torch.full_like(acceleration, self.c["cases"]["mass_ratio"]/10),
                             torch.full_like(acceleration, self.c["cases"]["damping_ratio"])), dim=1)
        inputs = torch.cat((previous.velocity, self.coords.expand(b, -1, -1, -1), chi, previous.pressure,
                            conditions[..., None, None].expand(-1, -1, ny, nx), old_mask,
                            extra[..., None, None].expand(-1, -1, ny, nx)), dim=1)
        raw = model(inputs)
        pressure = raw[:, 2:3] - raw[:, 2:3, :, -1:]
        gradient = torch.cat((dx(pressure, self.hx), dy(pressure, self.hy)), dim=1)

        _, advection = velocity_derivatives(previous.velocity, self.hx, self.hy)
        diffusion = lap(previous.velocity, self.hx, self.hy)/self.re[case_slice, None, None, None]
        rhs = raw[:, :2] - advection + F.pad(diffusion, (1, 1, 1, 1), mode="replicate") - gradient
        factor = self.dt*chi/self.eta
        velocity = (previous.velocity + self.dt*rhs + factor*wall_velocity)/(1 + factor)
        velocity = velocity*self.free + self.freestream*(1-self.free)
        current = FIVState(velocity, pressure, body)
        return current, self.balance(previous, current, case_slice, radius, chi, wall_velocity)

    def balance(self, previous, current, case_slice, radius, chi, wall_velocity):
        velocity, pressure, body = current
        divergence, advection = velocity_derivatives(velocity, self.hx, self.hy)
        material_acceleration = (velocity-previous.velocity)/self.dt + advection
        slip = velocity - wall_velocity
        penalty = chi/self.eta*slip

        weights = chi*self.weights
        interior_weights = weights * (self.area/weights.sum((-2, -1), keepdim=True).clamp_min(1e-12))
        reaction = (penalty*self.weights).sum((-2, -1))
        fluid_inertia = (interior_weights*material_acceleration).sum((-2, -1))
        volume_force = reaction + fluid_inertia
        force = (surface_force_diagnostics(self, velocity, pressure, self.re[case_slice], body[:, 0], primary_only=True)
                 if self.c["load_model"] == "surface" else volume_force)

        spring = -self.stiffness[case_slice]*body[:, 0]
        damper = -self.damping[case_slice]*body[:, 1]
        inertia = self.mass*body[:, 2]
        imbalance = inertia - (force[:, 1] + spring + damper)
        interior = (..., slice(1, -1), slice(1, -1))
        gradient = torch.cat((dx(pressure, self.hx), dy(pressure, self.hy)), dim=1)
        momentum = (material_acceleration + gradient + penalty)[interior]
        momentum = momentum - lap(velocity, self.hx, self.hy)/self.re[case_slice, None, None, None]
        solid = (radius < 0.4).to(velocity.dtype)
        outlet = (velocity[..., 1:-1, -1] - velocity[..., 1:-1, -2])/self.hx
        wake = 1 + self.c["physics"]["wake_weight"] * ((self.x > 0.5) & (self.x < 10) &
                                                        ((self.y - body[:, 0, None, None, None]).abs() < 2))
        body_band = (radius[interior] < 0.5 + 4*self.interface_width).to(velocity.dtype)

        def mse(values):
            return values.square().flatten(1).mean(1)

        def local_mse(values, mask):
            return (values.square()*mask).flatten(1).sum(1)/(2*mask.flatten(1).sum(1)).clamp_min(1)

        surface, _, _ = cylinder_ring_grid(self, velocity.new_tensor([0.5]), body[:, 0])
        trace = F.grid_sample(velocity, surface, mode="bilinear", padding_mode="border", align_corners=True)
        interface_slip = trace-wall_velocity
        kinematics = (body[:, :2] - newmark(previous.body, body[:, 2], self.dt)[:, :2]).abs().amax(dim=1)
        terms = {"momentum": mse(momentum), "divergence": mse(divergence[interior]), "outlet": mse(outlet),
                 "solid": local_mse(slip, solid), "body_momentum": local_mse(momentum, body_band),
                 "interface": interface_slip.square().sum(dim=1).flatten(1).mean(dim=1),
                 "structure": imbalance.square(), "kinematics": kinematics.square()}
        active = FLUID_GATES if self.c["method"] == "M3" else self.gates
        loss_terms = {key: terms[key] for key in active if key in self.c["loss"]}
        if "momentum" in loss_terms:
            loss_terms["momentum"] = mse(momentum*wake[interior].sqrt())
        loss = sum(self.c["loss"][key]*value.mean() for key, value in loss_terms.items())
        loads = {"force": force, "penalty": reaction, "fluid_inertia": fluid_inertia,
                 "volume_force": volume_force, "spring": spring, "damper": damper,
                 "inertia": inertia, "imbalance": imbalance}
        return loss, terms, loads
