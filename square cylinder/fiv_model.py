import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from model import dx, dy, lap, surface_ring_spacing, validate_discretization, velocity_derivatives


class FIVState(NamedTuple):
    velocity: torch.Tensor
    pressure: torch.Tensor
    body: torch.Tensor


FLUID_DENSITY_ND = 1.0
SQUARE_SIDE_ND = 1.0
DISPLACED_FLUID_MASS_ND = FLUID_DENSITY_ND*SQUARE_SIDE_ND**2


def newmark(body, acceleration, dt):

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

    body_update = (after.body-before.body).abs().flatten(1).amax(dim=1)
    return torch.maximum(body_update, (after_force-before_force).abs().amax(dim=1))


def square_distance(x, y):
    qx, qy = x.abs()-0.5, y.abs()-0.5
    outside = (qx.clamp_min(0).square()+qy.clamp_min(0).square()).clamp_min(1e-16).sqrt()
    return outside + torch.maximum(qx, qy).clamp_max(0)


def square_surface_grid(physics, offsets, centers, points=None):

    points = points or physics.c["diagnostics"]["surface_points"]
    per_face = points//4
    tangent = (torch.arange(per_face, device=centers.device, dtype=centers.dtype)+0.5)/per_face-0.5
    half = torch.full_like(tangent, 0.5)
    xx = torch.cat((-half, half, tangent, tangent))
    yy = torch.cat((tangent, tangent, -half, half))
    nx = torch.cat((-torch.ones_like(tangent), torch.ones_like(tangent),
                    torch.zeros_like(tangent), torch.zeros_like(tangent)))
    ny = torch.cat((torch.zeros_like(tangent), torch.zeros_like(tangent),
                    -torch.ones_like(tangent), torch.ones_like(tangent)))
    x = centers[:, 0, None, None]+xx+offsets[:, None]*nx
    y = centers[:, 1, None, None]+yy+offsets[:, None]*ny
    g = physics.c["grid"]
    grid = torch.stack((2*(x-g["xmin"])/(g["xmax"]-g["xmin"])-1,
                        2*(y-g["ymin"])/(g["ymax"]-g["ymin"])-1), dim=-1)
    return grid, nx, ny, 1/per_face


def surface_force_diagnostics(physics, velocity, pressure, reynolds, centers, primary_only=False):

    v, p = (velocity, pressure) if primary_only else (velocity.double(), pressure.double())
    centers = centers.to(v.dtype)
    spacing, offset = surface_ring_spacing(physics)
    rings = 2 if primary_only else 3
    offsets = offset+spacing*torch.arange(rings, device=v.device, dtype=v.dtype)
    grid, nx, ny, ds = square_surface_grid(physics, offsets, centers)
    fields = torch.cat((p, dx(v[:, :1], physics.hx), dy(v[:, :1], physics.hy),
                        dx(v[:, 1:2], physics.hx), dy(v[:, 1:2], physics.hy)), dim=1)
    sampled = F.grid_sample(fields, grid, mode="bilinear", padding_mode="border", align_corners=True)
    primary = sampled[:, :, 0]-offset/spacing*(sampled[:, :, 1]-sampled[:, :, 0])
    viscosity = 1/reynolds.to(v.dtype)[:, None]

    def integrate(values, normal_x, normal_y, length):
        pp, ux, uy, vx, vy = values.unbind(dim=1)
        pressure_force = torch.stack(((-pp*normal_x).sum(-1), (-pp*normal_y).sum(-1)), dim=1)*length
        viscous_force = torch.stack(((viscosity*(2*ux*normal_x+(uy+vx)*normal_y)).sum(-1),
                                     (viscosity*((uy+vx)*normal_x+2*vy*normal_y)).sum(-1)), dim=1)*length
        return pressure_force, viscous_force

    fp, fv = integrate(primary, nx, ny, ds)
    total = fp+fv
    if primary_only:
        return total
    shifted = sampled[:, :, 1]-(offset+spacing)/spacing*(sampled[:, :, 2]-sampled[:, :, 1])
    sp, sv = integrate(shifted, nx, ny, ds)

    coarse_grid, cnx, cny, cds = square_surface_grid(physics, offsets[:2], centers, len(nx)//2)
    coarse = F.grid_sample(fields, coarse_grid, mode="bilinear", padding_mode="border", align_corners=True)
    coarse = coarse[:, :, 0]-offset/spacing*(coarse[:, :, 1]-coarse[:, :, 0])
    cp, cv = integrate(coarse, cnx, cny, cds)
    return {"Cd_pressure": 2*fp[:, 0], "Cl_pressure": 2*fp[:, 1],
            "Cd_viscous": 2*fv[:, 0], "Cl_viscous": 2*fv[:, 1],
            "Cd_total": 2*total[:, 0], "Cl_total": 2*total[:, 1],
            "Cd_shifted_estimate": 2*(sp+sv)[:, 0], "Cl_shifted_estimate": 2*(sp+sv)[:, 1],
            "Cd_ring_sensitivity": 2*(total-sp-sv)[:, 0].abs(),
            "Cl_ring_sensitivity": 2*(total-sp-sv)[:, 1].abs(),
            "Cd_quadrature_difference": 2*(total-cp-cv)[:, 0].abs(),
            "Cl_quadrature_difference": 2*(total-cp-cv)[:, 1].abs()}


def stiffness_from_ur(reduced_velocities, mass_nd, frequency_ratio=1.0):

    ur = [float(value) for value in reduced_velocities]
    values = [mass_nd, frequency_ratio, *ur]
    if not ur or not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("Mass, target reduced velocities and the frequency ratio must be positive and finite.")
    ky = [mass_nd*(2*math.pi/value)**2 for value in ur]
    return [[value*frequency_ratio**2, value] for value in ky]


def configure_support(cases):

    mass_ratio = cases["mass_ratio"]
    if not math.isfinite(mass_ratio) or mass_ratio <= 0:
        raise ValueError("The square-cylinder mass ratio must be positive and finite.")
    mass_nd = mass_ratio*DISPLACED_FLUID_MASS_ND
    if "stiffness_nd" not in cases:
        cases["stiffness_nd"] = stiffness_from_ur(
            cases.get("reduced_velocities", []), mass_nd, cases.get("frequency_ratio_x_y", 1.0))
    pairs = cases["stiffness_nd"]
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("stiffness_nd needs at least one [kx_nd, ky_nd] pair.")
    pairs = [[float(value) for value in pair] for pair in pairs]
    if not all(math.isfinite(value) and value > 0 for pair in pairs for value in pair):
        raise ValueError("Both support stiffnesses must be positive and finite.")
    if len(set(map(tuple, pairs))) != len(pairs):
        raise ValueError("Each [kx_nd, ky_nd] support case must be distinct.")
    cases["stiffness_nd"] = pairs
    cases["reduced_velocities"] = [2*math.pi/math.sqrt(ky/mass_nd) for _, ky in pairs]
    limits = cases.get("reduced_velocity_range")
    if limits is not None:
        if (len(limits) != 2 or not all(math.isfinite(value) and value > 0 for value in limits)
                or limits[0] > limits[1]):
            raise ValueError("reduced_velocity_range must be [positive_min, positive_max].")
        outside = [ur for ur in cases["reduced_velocities"]
                   if (ur < limits[0] and not math.isclose(ur, limits[0], rel_tol=1e-10))
                   or (ur > limits[1] and not math.isclose(ur, limits[1], rel_tol=1e-10))]
        if outside:
            raise ValueError(f"Calculated transverse reduced velocities {outside} exceed {limits}. Adjust ky_nd.")
    cases.pop("frequency_ratio_x_y", None)


def validate_fiv(c):
    validate_discretization(c)
    cases, tr = c["cases"], c["training"]
    configure_support(cases)
    positives = [cases["re"], tr["lr"], tr["structure_lr"], tr["clip_grad"]]
    if not all(math.isfinite(x) and x > 0 for x in positives):
        raise ValueError("Reynolds number and optimization scales must be positive and finite.")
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
    if motion["kind"] not in {"free", "prescribed"}:
        raise ValueError("Use free or prescribed motion.")
    for key in ("amplitude", "frequency"):
        pair = motion[key]
        if len(pair) != 2 or not all(math.isfinite(value) and value >= 0 for value in pair):
            raise ValueError("Prescribed motion needs two finite nonnegative amplitudes and frequencies.")
    if any(value <= 0 for value in motion["frequency"]):
        raise ValueError("Prescribed motion frequencies must be positive.")
    if motion["kind"] == "prescribed" and c["method"] != "M4":
        raise ValueError("Prescribed-motion verification uses M4 fluid/interface gates only.")
    if (not isinstance(coupling["max_iterations"], int) or coupling["max_iterations"] < 2
            or not 0 < coupling["relaxation"] <= 1):
        raise ValueError("Coupling needs at least two iterations and relaxation in (0, 1].")
    if (not isinstance(tr["replay_capacity"], int) or tr["replay_capacity"] < 1
            or not math.isfinite(tr["replay_weight"]) or tr["replay_weight"] <= 0):
        raise ValueError("Replay capacity and weight must be positive.")


class FIVPhysics:
    input_channels = 24

    def __init__(self, config, device):
        self.c, self.device = config, device
        g, p = config["grid"], config["physics"]
        x = torch.linspace(g["xmin"], g["xmax"], g["nx"], device=device)
        y = torch.linspace(g["ymin"], g["ymax"], g["ny"], device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        self.x, self.y = xx[None, None], yy[None, None]
        self.hx = (g["xmax"]-g["xmin"])/(g["nx"]-1)
        self.hy = (g["ymax"]-g["ymin"])/(g["ny"]-1)
        self.interface_width = p["interface_width"] or p["interface_cells"]*max(self.hx, self.hy)
        self.eta = p["eta"]
        self.free = torch.ones_like(self.x)
        self.free[..., 0, :] = 0
        self.free[..., -1, :] = 0
        self.free[..., :, 0] = 0
        cases = config["cases"]
        self.gates = gate_keys(config)
        self.prescribed = config["motion"]["kind"] == "prescribed"
        self.dt = config["physics"]["dt"]
        configure_support(cases)

        self.displaced_mass_nd = DISPLACED_FLUID_MASS_ND
        self.mass_nd = cases["mass_ratio"]*self.displaced_mass_nd
        self.stiffness = torch.tensor(cases["stiffness_nd"], device=device, dtype=torch.float32)
        self.omega_n = (self.stiffness/self.mass_nd).sqrt()
        self.ur = self.stiffness.new_tensor(cases["reduced_velocities"])
        self.frequency_ratio = self.omega_n[:, 0]/self.omega_n[:, 1]
        self.re = torch.full_like(self.ur, cases["re"])
        self.damping = 2*cases["damping_ratio"]*self.mass_nd*self.omega_n
        self.freestream = torch.cat((torch.full_like(self.x, self.inlet(0.0)), torch.zeros_like(self.x)), dim=1)
        self.weights = self.x.new_ones(self.x.shape) * (self.hx*self.hy)
        self.weights[..., [0, -1], :] *= 0.5
        self.weights[..., :, [0, -1]] *= 0.5
        self.area = 1.0
        spacing, offset = surface_ring_spacing(self)
        clearance = 0.5 + max(offset + 2*spacing + max(self.hx, self.hy), 6*self.interface_width)
        self.position_lower = self.ur.new_tensor([g["xmin"]+clearance, g["ymin"]+clearance])
        self.position_upper = self.ur.new_tensor([g["xmax"]-clearance, g["ymax"]-clearance])
        if not ((self.position_lower < 0) & (self.position_upper > 0)).all():
            raise ValueError("Domain is too small for the immersed square and face sampling stencils.")
        amplitudes = self.ur.new_tensor(config["motion"]["amplitude"])
        if self.prescribed and (amplitudes >= torch.minimum(-self.position_lower, self.position_upper)).any():
            raise ValueError("Prescribed motion exceeds the available clearance.")
        self.coords = torch.cat((2*(self.x-g["xmin"])/(g["xmax"]-g["xmin"])-1,
                                 2*(self.y-g["ymin"])/(g["ymax"]-g["ymin"])-1), dim=1)

    def geometry(self, body):
        x_relative = self.x - body[:, 0, 0, None, None, None]
        y_relative = self.y - body[:, 0, 1, None, None, None]
        distance = square_distance(x_relative, y_relative)
        chi = 0.5*(1 - torch.tanh(distance/self.interface_width))
        wall_velocity = body[:, 1, :, None, None]
        return distance, chi, wall_velocity

    def within_domain(self, body):
        return ((body[:, 0] > self.position_lower) & (body[:, 0] < self.position_upper)).all(dim=1)

    def inlet(self, time):
        return 1.0

    def prescribed_body(self, time, case_slice):
        motion = self.c["motion"]
        omega = 2*math.pi*self.ur.new_tensor(motion["frequency"])
        amplitude = self.ur.new_tensor(motion["amplitude"])
        position = amplitude*torch.cos(omega*time)
        speed = -omega*amplitude*torch.sin(omega*time)
        return torch.stack((position, speed, -omega.square()*position)).expand(len(self.ur[case_slice]), -1, -1)

    def initial_state(self):

        body = (self.prescribed_body(0.0, slice(None)) if self.prescribed
                else self.ur.new_zeros((len(self.ur), 3, 2)))
        distance, _, _ = self.geometry(body)
        s = (distance/0.65).clamp(0, 1)
        psi = (self.y-body[:, 0, 1, None, None, None])*s.pow(3)*(10 - 15*s + 6*s.square())
        base = torch.cat((dy(psi, self.hy), -dx(psi, self.hx)), dim=1)
        r2 = ((self.x-2)/0.65).square()+(self.y/0.65).square()
        bump = (1-r2).clamp_min(0).pow(4)
        perturbation = self.c["cases"]["amplitude"]*torch.cat((dy(bump, self.hy), -dx(bump, self.hx)), dim=1)
        velocity = (base + perturbation)*self.free + self.freestream*(1-self.free)
        return FIVState(velocity, torch.zeros_like(velocity[:, :1]), body)

    def acceleration_from_load(self, previous_body, force, case_slice):
        y0, v0, _ = newmark(previous_body, torch.zeros_like(force), self.dt).unbind(dim=1)
        k, c = self.stiffness[case_slice], self.damping[case_slice]
        effective_mass = self.mass_nd + 0.5*self.dt*c + 0.25*self.dt**2*k
        return (force-c*v0-k*y0)/effective_mass

    def step(self, model, previous, acceleration, case_slice, body=None):
        if body is None:
            body = newmark(previous.body, acceleration, self.dt)
        distance, chi, wall_velocity = self.geometry(body)
        _, old_mask, _ = self.geometry(previous.body)
        b, _, ny, nx = previous.velocity.shape
        scalar = self.ur[case_slice]
        constants = torch.stack((self.re[case_slice]/100, torch.ones_like(scalar),
                                 torch.full_like(scalar, self.dt), scalar/10,
                                 torch.full_like(scalar, self.c["cases"]["mass_ratio"]/10),
                                 torch.full_like(scalar, self.c["cases"]["damping_ratio"]),
                                 self.frequency_ratio[case_slice]), dim=1)
        conditions = torch.cat((constants, previous.body.flatten(1), body[:, :2].flatten(1)), dim=1)
        inputs = torch.cat((previous.velocity, self.coords.expand(b, -1, -1, -1), chi, previous.pressure,
                            old_mask, conditions[..., None, None].expand(-1, -1, ny, nx)), dim=1)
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
        return current, self.balance(previous, current, case_slice, distance, chi, wall_velocity)

    def balance(self, previous, current, case_slice, distance, chi, wall_velocity):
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
        inertia = self.mass_nd*body[:, 2]
        imbalance = inertia - (force + spring + damper)
        interior = (..., slice(1, -1), slice(1, -1))
        gradient = torch.cat((dx(pressure, self.hx), dy(pressure, self.hy)), dim=1)
        momentum = (material_acceleration + gradient + penalty)[interior]
        momentum = momentum - lap(velocity, self.hx, self.hy)/self.re[case_slice, None, None, None]
        solid = (distance < -0.1).to(velocity.dtype)
        outlet = (velocity[..., 1:-1, -1] - velocity[..., 1:-1, -2])/self.hx
        relative_x = self.x-body[:, 0, 0, None, None, None]
        relative_y = self.y-body[:, 0, 1, None, None, None]
        wake = 1 + self.c["physics"]["wake_weight"]*((relative_x > 0.5) & (relative_x < 10) & (relative_y.abs() < 2))
        body_band = (distance[interior] < 4*self.interface_width).to(velocity.dtype)

        def mse(values):
            return values.square().flatten(1).mean(1)

        def local_mse(values, mask):
            return (values.square()*mask).flatten(1).sum(1)/(2*mask.flatten(1).sum(1)).clamp_min(1)

        surface, _, _, _ = square_surface_grid(self, velocity.new_tensor([0.0]), body[:, 0])
        trace = F.grid_sample(velocity, surface, mode="bilinear", padding_mode="border", align_corners=True)
        interface_slip = trace-wall_velocity
        kinematics = (body[:, :2] - newmark(previous.body, body[:, 2], self.dt)[:, :2]).abs().flatten(1).amax(dim=1)
        terms = {"momentum": mse(momentum), "divergence": mse(divergence[interior]), "outlet": mse(outlet),
                 "solid": local_mse(slip, solid), "body_momentum": local_mse(momentum, body_band),
                 "interface": interface_slip.square().sum(dim=1).flatten(1).mean(dim=1),
                 "structure": imbalance.square().amax(dim=1), "kinematics": kinematics.square()}
        active = FLUID_GATES if self.c["method"] == "M3" else self.gates
        loss_terms = {key: terms[key] for key in active if key in self.c["loss"]}
        if "momentum" in loss_terms:
            loss_terms["momentum"] = mse(momentum*wake[interior].sqrt())
        loss = sum(self.c["loss"][key]*value.mean() for key, value in loss_terms.items())
        loads = {"force": force, "penalty": reaction, "fluid_inertia": fluid_inertia,
                 "volume_force": volume_force, "spring": spring, "damper": damper,
                 "inertia": inertia, "imbalance": imbalance}
        return loss, terms, loads
