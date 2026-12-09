
import math
from typing import NamedTuple
import torch
import torch.nn.functional as F
from model import dx, dy, lap, surface_ring_spacing, validate_discretization, velocity_derivatives

BODY_COUNT = 2
DISPLACED_FLUID_MASS_ND = math.pi/4
FLUID_GATES = ("momentum", "divergence", "outlet", "solid", "body_momentum")


class FIVState(NamedTuple):
    velocity: torch.Tensor
    pressure: torch.Tensor
    body: torch.Tensor


def newmark(body, acceleration, dt):
    position, speed, old_acceleration = body.unbind(dim=1)
    next_speed = speed+0.5*dt*(old_acceleration+acceleration)
    return torch.stack((position+0.5*dt*(speed+next_speed), next_speed, acceleration), dim=1)


def gate_keys(config):
    if config["motion"]["kind"] == "prescribed":
        return (*FLUID_GATES, "interface")
    return {"M1": (), "M2": ("structure", "kinematics", "coupling"),
            "M3": (*FLUID_GATES, "coupling"),
            "M4": (*FLUID_GATES, "interface", "structure", "kinematics", "coupling"),
            "M5": (*FLUID_GATES, "interface", "structure", "kinematics", "coupling")}[config["method"]]


def coupling_change(before, after, before_force, after_force):
    return torch.maximum((after.body-before.body).abs().flatten(1).amax(dim=1),
                         (after_force-before_force).abs().flatten(1).amax(dim=1))


def body_values(value, name, positive=True):
    values = list(value) if isinstance(value, (list, tuple)) else [value]*BODY_COUNT
    if len(values) != BODY_COUNT:
        raise ValueError(f"{name} needs one value or two cylinder values.")
    values = [float(x) for x in values]
    if any(not math.isfinite(x) or (x <= 0 if positive else x < 0) for x in values):
        raise ValueError(f"{name} requires finite {'positive' if positive else 'nonnegative'} values.")
    return values


def stiffness_from_ur(reduced_velocities, mass_ratios, frequency_ratios=1.0):
    masses = [m*DISPLACED_FLUID_MASS_ND for m in body_values(mass_ratios, "mass_ratio")]
    ratios = body_values(frequency_ratios, "frequency_ratio_x_y")
    result = []
    for value in reduced_velocities:
        ur = float(value)
        if not math.isfinite(ur) or ur <= 0:
            raise ValueError("Target reduced velocities must be positive and finite.")
        result.append([[mass*(2*math.pi/ur)**2*ratio**2, mass*(2*math.pi/ur)**2]
                       for mass, ratio in zip(masses, ratios)])
    if not result:
        raise ValueError("At least one support case is required.")
    return result


def configure_support(cases):
    cases["mass_ratio"] = body_values(cases["mass_ratio"], "mass_ratio")
    cases["damping_ratio"] = body_values(cases["damping_ratio"], "damping_ratio", positive=False)
    supports = cases["stiffness_nd"]
    if not supports or any(len(case) != 2 or any(len(pair) != 2 for pair in case) for case in supports):
        raise ValueError("Each stiffness_nd case must be [[kx1,ky1],[kx2,ky2]].")
    supports = [[[float(k) for k in pair] for pair in case] for case in supports]
    if any(not math.isfinite(k) or k <= 0 for case in supports for pair in case for k in pair):
        raise ValueError("All four support stiffnesses must be positive and finite.")
    identities = [tuple(k for pair in case for k in pair) for case in supports]
    if len(set(identities)) != len(identities):
        raise ValueError("Coupled support cases must be distinct.")
    masses = [m*DISPLACED_FLUID_MASS_ND for m in cases["mass_ratio"]]
    cases["stiffness_nd"] = supports
    cases["reduced_velocities_by_body"] = [
        [2*math.pi/math.sqrt(pair[1]/mass) for pair, mass in zip(case, masses)] for case in supports]
    cases["reduced_velocities"] = [case[0] for case in cases["reduced_velocities_by_body"]]
    limits = cases.get("reduced_velocity_range")
    if limits is not None:
        if len(limits) != 2 or not all(math.isfinite(x) and x > 0 for x in limits) or limits[0] > limits[1]:
            raise ValueError("reduced_velocity_range must be [positive_min,positive_max] or None.")
        outside = [ur for case in cases["reduced_velocities_by_body"] for ur in case
                   if (ur < limits[0] and not math.isclose(ur, limits[0], rel_tol=1e-10))
                   or (ur > limits[1] and not math.isclose(ur, limits[1], rel_tol=1e-10))]
        if outside:
            raise ValueError(f"Calculated transverse reduced velocities {outside} exceed {limits}.")


def validate_fiv(c):
    validate_discretization(c)
    configure_support(c["cases"])
    cases, tr, geometry = c["cases"], c["training"], c["geometry"]
    centers = geometry["centers"]
    if len(centers) != 2 or any(len(p) != 2 for p in centers) or not all(math.isfinite(x) for p in centers for x in p):
        raise ValueError("geometry.centers must contain two finite rest centers.")
    if not math.isclose(geometry["diameter"], 1.):
        raise ValueError("This nondimensional solver uses two equal cylinders with D*=1.")
    if not math.isfinite(geometry["minimum_surface_gap"]) or geometry["minimum_surface_gap"] < 0:
        raise ValueError("minimum_surface_gap must be finite and nonnegative.")
    if math.dist(*centers) <= 1+geometry["minimum_surface_gap"]:
        raise ValueError("Initial cylinders overlap or violate the surface gap.")
    if not all(math.isfinite(x) and x > 0 for x in (cases["re"], tr["lr"], tr["structure_lr"], tr["clip_grad"])):
        raise ValueError("Reynolds number and optimization scales must be positive and finite.")
    if not all(math.isfinite(x) and x >= 0 for x in (cases["amplitude"], c["summary_start"])):
        raise ValueError("Perturbation amplitude and statistics start must be finite and nonnegative.")
    if type(tr["batch_size"]) is not int or tr["batch_size"] < 1:
        raise ValueError("batch_size must be a positive integer.")
    for group, terms in (("loss", ("body_momentum", "structure", "interface")),
                         ("tolerances", ("body_momentum", "structure", "interface", "kinematics", "coupling"))):
        if any(not math.isfinite(c[group][key]) or c[group][key] <= 0 for key in terms):
            raise ValueError(f"{group} requires finite positive scales.")
    if c["method"] not in {"M1", "M2", "M3", "M4", "M5"} or c["load_model"] not in {"surface", "volume"}:
        raise ValueError("Unknown method or load model.")
    motion, coupling = c["motion"], c["coupling"]
    if motion["kind"] not in {"free", "prescribed"}:
        raise ValueError("Use free or prescribed motion.")
    for key in ("amplitude", "frequency"):
        array = motion[key]
        if len(array) != 2 or any(len(pair) != 2 for pair in array) or any(not math.isfinite(x) or x < 0 for pair in array for x in pair):
            raise ValueError("Prescribed motion requires [cylinder,axis] arrays.")
    if any(x <= 0 for pair in motion["frequency"] for x in pair):
        raise ValueError("Prescribed frequencies must be positive.")
    if motion["kind"] == "prescribed" and c["method"] != "M4":
        raise ValueError("Prescribed-motion verification uses M4.")
    if type(coupling["max_iterations"]) is not int or coupling["max_iterations"] < 2 or not 0 < coupling["relaxation"] <= 1:
        raise ValueError("Invalid strong-coupling settings.")
    if type(tr["replay_capacity"]) is not int or tr["replay_capacity"] < 1 or not math.isfinite(tr["replay_weight"]) or tr["replay_weight"] <= 0:
        raise ValueError("Replay capacity and weight must be positive.")


def circle_surface_grid(physics, offsets, centers, points=None):
    """Both circular boundaries, for a single grid_sample call per fluid field."""
    points = points or physics.c["diagnostics"]["surface_points"]
    theta = 2*math.pi*(torch.arange(points, device=centers.device, dtype=centers.dtype)+0.5)/points
    nx, ny = theta.cos(), theta.sin()
    radius = 0.5+offsets
    x = centers[:, :, 0, None, None]+radius[None, None, :, None]*nx
    y = centers[:, :, 1, None, None]+radius[None, None, :, None]*ny
    g = physics.c["grid"]
    grid = torch.stack((2*(x-g["xmin"])/(g["xmax"]-g["xmin"])-1,
                        2*(y-g["ymin"])/(g["ymax"]-g["ymin"])-1), dim=-1)
    return grid.flatten(1, 2), nx, ny, math.pi/points


def surface_force_diagnostics(physics, velocity, pressure, reynolds, centers, primary_only=False):
    v, p = (velocity, pressure) if primary_only else (velocity.double(), pressure.double())
    centers = centers.to(v.dtype)
    spacing, offset = surface_ring_spacing(physics)
    offsets = offset+spacing*torch.arange(2 if primary_only else 3, device=v.device, dtype=v.dtype)
    fields = torch.cat((p, dx(v[:, :1], physics.hx), dy(v[:, :1], physics.hy),
                        dx(v[:, 1:2], physics.hx), dy(v[:, 1:2], physics.hy)), dim=1)

    def sample(offsets, points=None):
        grid, nx, ny, ds = circle_surface_grid(physics, offsets, centers, points)
        values = F.grid_sample(fields, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return values.reshape(len(v), 5, 2, len(offsets), -1), nx, ny, ds

    def integrate(values, nx, ny, ds):
        pp, ux, uy, vx, vy = values.unbind(dim=1)
        viscosity = 1/reynolds.to(v.dtype)[:, None, None]
        fp = torch.stack(((-pp*nx).sum(-1), (-pp*ny).sum(-1)), dim=-1)*ds
        fv = torch.stack(((viscosity*(2*ux*nx+(uy+vx)*ny)).sum(-1),
                          (viscosity*((uy+vx)*nx+2*vy*ny)).sum(-1)), dim=-1)*ds
        return fp, fv

    sampled, nx, ny, ds = sample(offsets)
    primary = sampled[:, :, :, 0]-offset/spacing*(sampled[:, :, :, 1]-sampled[:, :, :, 0])
    fp, fv = integrate(primary, nx, ny, ds)
    total = fp+fv
    if primary_only:
        return total
    shifted = sampled[:, :, :, 1]-(offset+spacing)/spacing*(sampled[:, :, :, 2]-sampled[:, :, :, 1])
    sp, sv = integrate(shifted, nx, ny, ds)
    coarse, cnx, cny, cds = sample(offsets[:2], len(nx)//2)
    coarse = coarse[:, :, :, 0]-offset/spacing*(coarse[:, :, :, 1]-coarse[:, :, :, 0])
    cp, cv = integrate(coarse, cnx, cny, cds)
    return {"Cd_pressure": 2*fp[:, :, 0], "Cl_pressure": 2*fp[:, :, 1],
            "Cd_viscous": 2*fv[:, :, 0], "Cl_viscous": 2*fv[:, :, 1],
            "Cd_total": 2*total[:, :, 0], "Cl_total": 2*total[:, :, 1],
            "Cd_shifted_estimate": 2*(sp+sv)[:, :, 0], "Cl_shifted_estimate": 2*(sp+sv)[:, :, 1],
            "Cd_ring_sensitivity": 2*(total-sp-sv)[:, :, 0].abs(),
            "Cl_ring_sensitivity": 2*(total-sp-sv)[:, :, 1].abs(),
            "Cd_quadrature_difference": 2*(total-cp-cv)[:, :, 0].abs(),
            "Cl_quadrature_difference": 2*(total-cp-cv)[:, :, 1].abs()}


class FIVPhysics:
    input_channels = 44

    def __init__(self, config, device):
        self.c, self.device = config, device
        g, p, cases = config["grid"], config["physics"], config["cases"]
        configure_support(cases)
        x = torch.linspace(g["xmin"], g["xmax"], g["nx"], device=device)
        y = torch.linspace(g["ymin"], g["ymax"], g["ny"], device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        self.x, self.y = xx[None, None], yy[None, None]
        self.hx, self.hy = (g["xmax"]-g["xmin"])/(g["nx"]-1), (g["ymax"]-g["ymin"])/(g["ny"]-1)
        self.interface_width = p["interface_width"] or p["interface_cells"]*max(self.hx, self.hy)
        self.dt, self.eta = p["dt"], p["eta"]
        self.gates, self.prescribed = gate_keys(config), config["motion"]["kind"] == "prescribed"
        self.ur_by_body = torch.tensor(cases["reduced_velocities_by_body"], device=device, dtype=torch.float32)
        self.ur, self.re = self.ur_by_body[:, 0], torch.full_like(self.ur_by_body[:, 0], cases["re"])
        self.rest_centers = self.ur.new_tensor(config["geometry"]["centers"])
        self.mass_ratios = self.ur.new_tensor(cases["mass_ratio"])
        self.mass_nd = self.mass_ratios*DISPLACED_FLUID_MASS_ND
        self.stiffness = self.ur.new_tensor(cases["stiffness_nd"])
        self.omega_n = (self.stiffness/self.mass_nd[None, :, None]).sqrt()
        self.frequency_ratio = self.omega_n[:, :, 0]/self.omega_n[:, :, 1]
        self.damping_ratios = self.ur.new_tensor(cases["damping_ratio"])
        self.damping = 2*self.damping_ratios[None, :, None]*self.mass_nd[None, :, None]*self.omega_n
        self.area = DISPLACED_FLUID_MASS_ND
        self.free = torch.ones_like(self.x)
        self.free[..., 0, :], self.free[..., -1, :], self.free[..., :, 0] = 0, 0, 0
        self.freestream = torch.cat((torch.ones_like(self.x), torch.zeros_like(self.x)), dim=1)
        self.weights = torch.ones_like(self.x)*(self.hx*self.hy)
        self.weights[..., [0, -1], :] *= 0.5
        self.weights[..., :, [0, -1]] *= 0.5
        spacing, offset = surface_ring_spacing(self)
        sampling_reach = offset+2*spacing+max(self.hx, self.hy)
        clearance = 0.5+max(sampling_reach, 6*self.interface_width)
        self.position_lower = self.ur.new_tensor([g["xmin"]+clearance, g["ymin"]+clearance])
        self.position_upper = self.ur.new_tensor([g["xmax"]-clearance, g["ymax"]-clearance])
        self.required_surface_gap = max(config["geometry"]["minimum_surface_gap"], sampling_reach+3*self.interface_width)
        self.coords = torch.cat((2*(self.x-g["xmin"])/(g["xmax"]-g["xmin"])-1,
                                 2*(self.y-g["ymin"])/(g["ymax"]-g["ymin"])-1), dim=1)
        self.center_conditions = self.ur.new_tensor([
            (2*(cx-g["xmin"])/(g["xmax"]-g["xmin"])-1, 2*(cy-g["ymin"])/(g["ymax"]-g["ymin"])-1)
            for cx, cy in config["geometry"]["centers"]]).flatten()
        if not self.within_domain(self.ur.new_zeros((len(self.ur), 3, 2, 2))).all():
            raise ValueError("Domain or cylinder spacing is too small for force reconstruction stencils.")
        if self.prescribed and not self.within_domain(self.prescribed_body(0., slice(None))).all():
            raise ValueError("Initial prescribed motion violates geometry limits.")

    def centers(self, body):
        return self.rest_centers[None]+body[:, 0]

    def body_geometry(self, body):
        centers = self.centers(body)
        xx = self.x-centers[:, :, 0, None, None]
        yy = self.y-centers[:, :, 1, None, None]
        distance = (xx.square()+yy.square()).clamp_min(1e-16).sqrt()-0.5
        return distance, 0.5*(1-torch.tanh(distance/self.interface_width))

    def geometry(self, body):
        distances, masks = self.body_geometry(body)

        wall_momentum = torch.einsum("bnhw,bnc->bchw", masks, body[:, 1])
        return distances.amin(dim=1, keepdim=True), masks.sum(dim=1, keepdim=True), wall_momentum

    def surface_gap(self, body):
        centers = self.centers(body)
        return (centers[:, 1]-centers[:, 0]).square().sum(dim=-1).sqrt()-1

    def within_domain(self, body):
        centers = self.centers(body)
        return (((centers > self.position_lower) & (centers < self.position_upper)).flatten(1).all(dim=1)
                & (self.surface_gap(body) > self.required_surface_gap) & torch.isfinite(body).flatten(1).all(dim=1))

    def inlet(self, time):
        return 1.0

    def prescribed_body(self, time, case_slice):
        omega = 2*math.pi*self.ur.new_tensor(self.c["motion"]["frequency"])
        amplitude = self.ur.new_tensor(self.c["motion"]["amplitude"])
        position, speed = amplitude*torch.cos(omega*time), -omega*amplitude*torch.sin(omega*time)
        return torch.stack((position, speed, -omega.square()*position), dim=0)[None].expand(len(self.ur[case_slice]), -1, -1, -1)

    def initial_state(self):
        body = self.prescribed_body(0., slice(None)) if self.prescribed else self.ur.new_zeros((len(self.ur), 3, 2, 2))
        distances, _ = self.body_geometry(body)
        s = (distances/0.65).clamp(0, 1)
        cutoff = s.pow(3)*(10-15*s+6*s.square())
        centers = self.centers(body)
        wall_psi = (body[:, 1, :, 0, None, None]*(self.y-centers[:, :, 1, None, None])
                    -body[:, 1, :, 1, None, None]*(self.x-centers[:, :, 0, None, None]))
        psi = self.y*cutoff.prod(dim=1, keepdim=True)+((1-cutoff)*wall_psi).sum(dim=1, keepdim=True)
        for center in self.rest_centers:
            r2 = ((self.x-center[0]-2)/0.65).square()+((self.y-center[1])/0.65).square()
            psi = psi+self.c["cases"]["amplitude"]*(1-r2).clamp_min(0).pow(4)
        velocity = torch.cat((dy(psi, self.hy), -dx(psi, self.hx)), dim=1)
        velocity = velocity*self.free+self.freestream*(1-self.free)
        return FIVState(velocity, torch.zeros_like(velocity[:, :1]), body)

    def acceleration_from_load(self, previous_body, force, case_slice):
        position, speed, _ = newmark(previous_body, torch.zeros_like(force), self.dt).unbind(dim=1)
        k, c = self.stiffness[case_slice], self.damping[case_slice]
        effective_mass = self.mass_nd[None, :, None]+0.5*self.dt*c+0.25*self.dt**2*k
        return (force-c*speed-k*position)/effective_mass

    def step(self, model, previous, acceleration, case_slice, body=None):
        body = newmark(previous.body, acceleration, self.dt) if body is None else body
        distance, chi, wall_momentum = self.geometry(body)
        _, masks = self.body_geometry(body)
        _, old_masks = self.body_geometry(previous.body)
        b, _, ny, nx = previous.velocity.shape
        scalar = self.ur[case_slice]
        globals_ = torch.stack((self.re[case_slice]/100, torch.ones_like(scalar), torch.full_like(scalar, self.dt)), dim=1)
        supports = torch.cat((self.ur_by_body[case_slice]/10, self.mass_ratios[None].expand(b, -1)/10,
                              self.damping_ratios[None].expand(b, -1), self.frequency_ratio[case_slice]), dim=1)
        conditions = torch.cat((globals_, supports, self.center_conditions[None].expand(b, -1),
                                previous.body.flatten(1), body[:, :2].flatten(1)), dim=1)
        inputs = torch.cat((previous.velocity, self.coords.expand(b, -1, -1, -1), masks, previous.pressure,
                            old_masks, conditions[..., None, None].expand(-1, -1, ny, nx)), dim=1)
        raw = model(inputs)
        pressure = raw[:, 2:3]-raw[:, 2:3, :, -1:]
        gradient = torch.cat((dx(pressure, self.hx), dy(pressure, self.hy)), dim=1)
        _, advection = velocity_derivatives(previous.velocity, self.hx, self.hy)
        diffusion = lap(previous.velocity, self.hx, self.hy)/self.re[case_slice, None, None, None]
        rhs = raw[:, :2]-advection+F.pad(diffusion, (1, 1, 1, 1), mode="replicate")-gradient
        velocity = (previous.velocity+self.dt*rhs+self.dt/self.eta*wall_momentum)/(1+self.dt/self.eta*chi)
        velocity = velocity*self.free+self.freestream*(1-self.free)
        current = FIVState(velocity, pressure, body)
        return current, self.balance(previous, current, case_slice, distance, chi, wall_momentum)

    def balance(self, previous, current, case_slice, distance, chi, wall_momentum):
        velocity, pressure, body = current
        divergence, advection = velocity_derivatives(velocity, self.hx, self.hy)
        material_acceleration = (velocity-previous.velocity)/self.dt+advection
        distances, masks = self.body_geometry(body)
        slip_by_body = velocity[:, None]-body[:, 1, :, :, None, None]
        penalty_by_body = masks[:, :, None]*slip_by_body/self.eta
        penalty = (chi*velocity-wall_momentum)/self.eta
        reaction = (penalty_by_body*self.weights[:, None]).sum((-2, -1))
        weights = masks[:, :, None]*self.weights[:, None]
        weights = weights*(self.area/weights.sum((-2, -1), keepdim=True).clamp_min(1e-12))
        fluid_inertia = (weights*material_acceleration[:, None]).sum((-2, -1))
        volume_force = reaction+fluid_inertia
        centers = self.centers(body)
        force = (surface_force_diagnostics(self, velocity, pressure, self.re[case_slice], centers, primary_only=True)
                 if self.c["load_model"] == "surface" else volume_force)
        spring, damper = -self.stiffness[case_slice]*body[:, 0], -self.damping[case_slice]*body[:, 1]
        inertia = self.mass_nd[None, :, None]*body[:, 2]
        imbalance = inertia-(force+spring+damper)
        gradient = torch.cat((dx(pressure, self.hx), dy(pressure, self.hy)), dim=1)
        momentum = (material_acceleration+gradient+penalty)[..., 1:-1, 1:-1]
        momentum = momentum-lap(velocity, self.hx, self.hy)/self.re[case_slice, None, None, None]
        outlet = (velocity[..., 1:-1, -1]-velocity[..., 1:-1, -2])/self.hx

        def masked_mse(vectors, mask):
            return (vectors.square()*mask[:, :, None]).sum((2, 3, 4))/(2*mask.sum((2, 3))).clamp_min(1)

        solid_error = masked_mse(slip_by_body, (distances < -0.1).to(velocity.dtype))
        body_error = masked_mse(momentum[:, None], (distances[..., 1:-1, 1:-1] < 4*self.interface_width).to(velocity.dtype))
        surface, _, _, _ = circle_surface_grid(self, velocity.new_tensor([0.]), centers)
        trace = F.grid_sample(velocity, surface, mode="bilinear", padding_mode="border", align_corners=True)
        trace = trace.reshape(len(body), 2, 2, -1).permute(0, 2, 1, 3)
        interface_error = (trace-body[:, 1, :, :, None]).square().sum(dim=2).mean(dim=-1)
        kinematics = (body[:, :2]-newmark(previous.body, body[:, 2], self.dt)[:, :2]).abs().flatten(1).amax(dim=1)
        mse = lambda value: value.square().flatten(1).mean(dim=1)
        terms = {"momentum": mse(momentum), "divergence": mse(divergence[..., 1:-1, 1:-1]), "outlet": mse(outlet),
                 "solid": solid_error.amax(dim=1), "body_momentum": body_error.amax(dim=1),
                 "interface": interface_error.amax(dim=1), "structure": imbalance.square().flatten(1).amax(dim=1),
                 "kinematics": kinematics.square()}
        active = FLUID_GATES if self.c["method"] == "M3" else self.gates
        loss = sum(self.c["loss"][key]*terms[key].mean() for key in active if key in self.c["loss"]) if active else velocity.sum()*0
        loads = {"force": force, "penalty": reaction, "fluid_inertia": fluid_inertia, "volume_force": volume_force,
                 "spring": spring, "damper": damper, "inertia": inertia, "imbalance": imbalance,
                 "body_solid_rms": solid_error.sqrt(), "body_momentum_rms": body_error.sqrt(),
                 "body_interface_rms": interface_error.sqrt(), "body_structure_rms": imbalance.square().amax(dim=-1).sqrt(),
                 "surface_gap": self.surface_gap(body)}
        return loss, terms, loads
