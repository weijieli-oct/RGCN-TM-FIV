
import math

import torch
import torch.nn.functional as F

from fiv_model import FIVState, coupling_change, newmark


DEFAULT_CORRECTION_AFTER = 25
DEFAULT_CORRECTION_ITERATIONS = 120


def correct_case(physics, previous, proposal, proposal_force, subset, budget):

    tolerances = physics.c["tolerances"]
    seed = proposal.body[:, 2]
    velocity_delta = torch.zeros_like(proposal.velocity[..., 1:-1, 1:-1], requires_grad=True)
    pressure_delta = torch.zeros_like(proposal.pressure[..., :-1], requires_grad=True)
    acceleration_delta = torch.zeros_like(seed, requires_grad=not physics.prescribed)
    ny, nx = proposal.pressure.shape[-2:]

    coarse_pressure = [proposal.pressure.new_zeros((1, 1, 1 + math.ceil((ny-1)/stride),
                                                    math.ceil((nx-1)/stride)), requires_grad=True)
                       for stride in (8, 32)]
    _, chi, _ = physics.geometry(proposal.body)
    dt = physics.dt
    viscosity = 1/physics.re[subset, None, None, None]
    diffusion_diagonal = 2*viscosity*(physics.hx**-2 + physics.hy**-2)
    velocity_scale = 1/(1/dt + chi[..., 1:-1, 1:-1]/physics.eta + diffusion_diagonal)
    pressure_scale = min(physics.hx, physics.hy)
    points = proposal.velocity.shape[-2]*proposal.velocity.shape[-1]
    objective = [key for key in physics.gates if key != "coupling"]
    if not physics.prescribed and "structure" not in objective:
        objective.append("structure")

    acceleration_scale = tolerances["structure"]/(tolerances["momentum"]*physics.mass_nd[None, :, None]*math.sqrt(points))

    def state_and_balance():
        body = (proposal.body if physics.prescribed else
                newmark(previous.body, seed + acceleration_scale*acceleration_delta, dt))
        distance, mask, wall_momentum = physics.geometry(body)
        interior = proposal.velocity[..., 1:-1, 1:-1] + velocity_scale*velocity_delta

        velocity = F.pad(torch.cat((interior, interior[..., -1:]), dim=-1), (1, 0, 1, 1))
        velocity = velocity*physics.free + physics.freestream*(1-physics.free)
        pressure_update = F.pad(pressure_delta, (0, 1))
        for coarse in coarse_pressure:
            pressure_update = pressure_update + F.interpolate(F.pad(coarse, (0, 1)), size=(ny, nx),
                                                               mode="bilinear", align_corners=True)
        pressure = proposal.pressure + pressure_scale*pressure_update
        current = FIVState(velocity, pressure, body)
        _, terms, loads = physics.balance(previous, current, subset, distance, mask, wall_momentum)
        return current, terms, loads

    def closure():
        optimizer.zero_grad(set_to_none=True)
        _, terms, _ = state_and_balance()
        loss = correction_loss(terms)
        loss.backward()
        return loss

    def correction_loss(terms):

        ratios = [terms[key].mean()/tolerances[key]**2 for key in objective]
        return points*tolerances["momentum"]**2*sum(
            ratio+100*F.relu(ratio-0.64).square() for ratio in ratios)

    variables = [velocity_delta, pressure_delta, *coarse_pressure]
    if not physics.prescribed:
        variables.append(acceleration_delta)
    optimizer = torch.optim.LBFGS(variables, history_size=8, line_search_fn="strong_wolfe")
    used = 0
    last, last_force = proposal, proposal_force
    while used < budget:
        block = min(8, budget - used)
        optimizer.param_groups[0]["max_iter"] = block
        optimizer.param_groups[0]["max_eval"] = 2*block
        start = optimizer.state[velocity_delta].get("n_iter", 0)
        loss = optimizer.step(closure)
        taken = optimizer.state[velocity_delta].get("n_iter", 0) - start
        used += taken
        with torch.no_grad():
            current, terms, loads = state_and_balance()
            metrics = {key: float(value.sqrt().item()) for key, value in terms.items()}
            force = loads["force"]
            target = physics.acceleration_from_load(previous.body, force, subset)
            change = coupling_change(last, current, last_force, force)
            change = torch.maximum(change, (target-current.body[:, 2]).abs().flatten(1).amax(dim=1))
            metrics["coupling"] = 0.0 if physics.prescribed else float(change.item())
            last, last_force = current, force
            within_domain = bool(physics.within_domain(current.body).all())
            loss_change = abs(float(correction_loss(terms))-float(loss))
            stalled = taken < block and loss_change <= 1e-9*max(1., abs(float(loss)))
        accepted = (within_domain and all(math.isfinite(value) for value in metrics.values())
                    and all(metrics[key] <= tolerances[key] for key in physics.gates))
        if accepted or not torch.isfinite(loss) or taken == 0 or stalled:
            return current, metrics, loads, used, accepted
    return current, metrics, loads, used, accepted
