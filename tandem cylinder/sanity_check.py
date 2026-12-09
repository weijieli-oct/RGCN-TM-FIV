
from copy import deepcopy
import math
import torch

import params
from fiv_model import (DISPLACED_FLUID_MASS_ND, FIVPhysics, newmark, stiffness_from_ur,
                       surface_force_diagnostics, validate_fiv)
from model import FNO
from train_fiv import CHECKPOINT_FORMAT, case_rows, smoke_config


def main():
    torch.set_num_threads(4)
    config = deepcopy(params.FIV_CONFIG)
    validate_fiv(config)
    assert config["grid"]["nx"]*config["grid"]["ny"] == 135751
    assert config["geometry"]["centers"] == [[0., 0.], [5., 0.]]
    assert config["cases"]["re"] == 150 and config["cases"]["mass_ratio"] == [2., 2.]
    physics = FIVPhysics(config, torch.device("cpu"))
    rows = case_rows(physics)
    assert len(rows) == 20
    assert torch.allclose(physics.ur_by_body, torch.arange(3., 13.)[:, None].expand(-1, 2))
    assert torch.allclose(physics.mass_nd, torch.full((2,), math.pi/2))
    assert torch.all(physics.damping == 0) and physics.inlet(0.) == physics.inlet(200.) == 1.
    for row in rows:
        assert math.isclose(row["mass_nd"], math.pi/2)
        assert math.isclose(row["ky_nd"], row["mass_nd"]*(2*math.pi/row["U_r"])**2, rel_tol=1e-12)
    print("Parameters, 135751 grid points, circular masses and all ten support cases passed")

    config["cases"]["stiffness_nd"] = stiffness_from_ur([6.], [2., 2.])
    physics = FIVPhysics(config, torch.device("cpu"))
    body = torch.zeros(1, 3, 2, 2)
    body[:, 0] = torch.tensor([[[.1, .2], [-.2, .1]]])
    body[:, 1] = torch.tensor([[[.3, -.2], [-.4, .5]]])
    distances, masks = physics.body_geometry(body)
    _, chi, wall = physics.geometry(body)
    velocity = torch.cat((.1*physics.x, -.05*physics.y), dim=1)
    direct = (masks[:, :, None]*(velocity[:, None]-body[:, 1, :, :, None, None])).sum(dim=1)/physics.eta
    assert torch.allclose(direct, (chi*velocity-wall)/physics.eta, atol=2e-5, rtol=2e-6)
    moved = body.clone(); moved[:, 0, 1, 1] += .4
    assert torch.equal(masks[:, 0], physics.body_geometry(moved)[1][:, 0])
    area = (masks*physics.weights).sum((-2, -1))
    assert torch.allclose(area, torch.full_like(area, DISPLACED_FLUID_MASS_ND), rtol=.03)
    assert physics.within_domain(body).all()
    overlap = torch.zeros_like(body); overlap[:, 0, 1, 0] = -5
    assert not physics.within_domain(overlap).any()
    escaped = body.clone(); escaped[:, 0, 1, 0] = 30
    assert not physics.within_domain(escaped).any()
    print("Moving masks, separate wall velocities, summed penalization, areas and geometry guards passed")

    centers = physics.centers(body)
    zero_velocity = torch.zeros(1, 2, *physics.x.shape[-2:])
    pressure = physics.x.square()+.7*physics.y
    force = surface_force_diagnostics(physics, zero_velocity, pressure, physics.re, centers, primary_only=True)
    expected = torch.stack((-2*centers[:, :, 0]*DISPLACED_FLUID_MASS_ND,
                            torch.full_like(centers[:, :, 1], -.7*DISPLACED_FLUID_MASS_ND)), dim=-1)
    assert torch.allclose(force, expected, atol=4e-4, rtol=1e-4), (force, expected)
    viscous = torch.cat((physics.x.square(), -2*physics.x*physics.y), dim=1)
    force = surface_force_diagnostics(physics, viscous, torch.zeros_like(pressure), physics.re, centers, primary_only=True)
    expected = torch.zeros_like(force); expected[:, :, 0] = 2*DISPLACED_FLUID_MASS_ND/150
    assert torch.allclose(force, expected, atol=2e-5, rtol=1e-3), (force, expected)
    print("Separate pressure and viscous circle integrals passed for both translated cylinders")

    independent = deepcopy(config)
    independent["cases"]["mass_ratio"] = [2., 3.]
    independent["cases"]["stiffness_nd"] = stiffness_from_ur([6.], [2., 3.], [1., 1.3])
    physics = FIVPhysics(independent, torch.device("cpu"))
    assert not torch.equal(physics.mass_nd[0], physics.mass_nd[1])
    old = torch.zeros_like(body)
    old[:, 0] = torch.tensor([[[.1, -.12], [.03, .06]]])
    old[:, 1] = torch.tensor([[[-.1, .03], [.05, -.04]]])
    old[:, 2] = -physics.stiffness*old[:, 0]/physics.mass_nd[None, :, None]
    acceleration = physics.acceleration_from_load(old, torch.zeros(1, 2, 2), slice(None))
    current = newmark(old, acceleration, physics.dt)
    energy = lambda state: .5*(physics.mass_nd[None, :, None]*state[:, 1].square()+physics.stiffness*state[:, 0].square())
    assert torch.allclose(energy(old), energy(current), atol=2e-8, rtol=1e-6)
    assert (physics.mass_nd[None, :, None]*current[:, 2]+physics.stiffness*current[:, 0]).abs().max() < 1e-6
    print("Independent four-DOF Newmark equilibrium and undamped energy checks passed")

    small = smoke_config(deepcopy(params.FIV_CONFIG))
    small["cases"]["stiffness_nd"] = small["cases"]["stiffness_nd"][:1]
    physics = FIVPhysics(small, torch.device("cpu"))
    state = physics.initial_state()
    model = FNO(**small["model"], in_channels=physics.input_channels)
    now, (loss, terms, loads) = physics.step(model, state, torch.zeros_like(state.body[:, 2]), slice(None))
    loss.backward()
    assert now.body.shape == (1, 3, 2, 2) and loads["force"].shape == (1, 2, 2)
    assert all(value.shape == (1,) and torch.isfinite(value).all() for value in terms.values())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    from predict_unseen import prediction_config
    saved = {"format": CHECKPOINT_FORMAT, "committed_steps": 1, "config": deepcopy(params.FIV_CONFIG)}
    _, cases, _ = prediction_config(saved, params.ROOT/"checkpoint.pt")
    assert all(case["prediction_class"] == "interpolation" for case in cases)
    print("44-channel FNO gradients, four-DOF state shape and unseen-case configuration passed")
    print("All analytic checks passed; no training or time advancement executed")


if __name__ == "__main__":
    main()
