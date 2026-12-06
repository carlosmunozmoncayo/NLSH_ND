#!/usr/bin/env python
# encoding: utf-8
r"""
Radially symmetric 1D reference for the radial DSW (Figure 9), computed with
the 1D PyClaw NLSH solver.

For q0 = q0(r,t) and q1 = q1_r(r,t) e_r the 2D NLSH reduces to the 1D system
in r, plus one geometric source term from div q1 = (q1_r)_r + q1_r/r:

    q0_t   = i (q1_r)_r + i a q0  +  i q1_r / r
    q1_r_t = -(i/tau) (q0)_r + (i/tau) q1_r

* Flux and NLSH source: the 1D Riemann solver (../pyclaw/src/rp1_nlsh.f90)
  with the default sts source step (../pyclaw/nlsh_sts.py), as in 2D.
* Geometric source i q1_r/r: one forward Euler step after each sts step
  (Godunov splitting).  The term only feeds q1 into q0, so forward Euler
  solves this substep exactly.
* r = 0: symmetry, q0 even (Neumann) and q1_r odd (q1_r = 0).
  r = 10 (radius of the disk in mapc2p.f90): extrapolation, as in 2D.
* tau, kappa, p, CFL and output times are those of the 2D run (setrun.py),
  so frame k here is at the same time as frame k of _output.
* Initial data: the profile of qinit.f90, rho = 2 inside r = 3 and 1
  outside, smoothed with tanh((r-3)/sigma), sigma = 0.1 by default.  The 2D
  run starts from the sharp step (sigma = 0 in qinit.f90), which its finest
  grid (dr ~ 0.025) cannot resolve.  From a sharp step the 1D solution has
  narrow fronts moving at 1/sqrt(tau), which focus at r = 0 (density ~ 3.3
  at t = 0.12) and which the 2D grid smears out.  sigma = 0.1, about four
  finest 2D cells, removes them.  sigma=0 gives the step.

Requires the f2py Riemann solvers (bash ../pyclaw/compile_f2py.sh).

    python radial_1d_pyclaw.py                  # writes _output_radial_1d
    python radial_1d_pyclaw.py sigma=0          # any argument of setup()

plot_density_slices.py overlays this solution on the 2D slices.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (HERE, os.path.join(HERE, '..', 'pyclaw')):
    if path not in sys.path:
        sys.path.insert(0, path)

R_DOMAIN = 10.0                          # rl in mapc2p.f90
RHO_IN, RHO_OUT, R_CAP = 2.0, 1.0, 3.0   # rhoL, rhoR, rCap in qinit.f90 (sigma = 0)


def symmetry_bc_lower(state, dim, t, qbc, auxbc, num_ghost):
    """r = 0: mirror every component and change the sign of q1_r (rows 1, 3)."""
    for i in range(num_ghost):
        qbc[:, i] = qbc[:, 2 * num_ghost - 1 - i]
    qbc[[1, 3], :num_ghost] *= -1.0


def geometric_source(solver, state, dt):
    """q0 <- q0 + i dt q1_r / r (forward Euler; exact, since q1 is unchanged)."""
    q = state.q
    r = state.grid.p_centers[0]
    q[0] -= dt * q[3] / r     # Re q0
    q[2] += dt * q[1] / r     # Im q0


def setup(num_cells=10000, sigma=0.1, outdir='_output_radial_1d',
          disable_output=False, use_petsc=False):
    if use_petsc:
        import clawpack.petclaw as pyclaw
    else:
        from clawpack import pyclaw
    from modules import rs_nlsh_1d
    from nlsh_sts import ClawSolver1D_STS
    import setrun as setrun_2d

    rundata = setrun_2d.setrun()
    probdata, clawdata = rundata.probdata, rundata.clawdata

    solver = ClawSolver1D_STS(rs_nlsh_1d, pyclaw)
    solver.num_eqn = 4
    solver.num_waves = 4
    solver.order = clawdata.order
    solver.limiters = 0                  # no limiter, as in setrun.py
    solver.fwave = False
    solver.cfl_desired = clawdata.cfl_desired
    solver.cfl_max = clawdata.cfl_max
    solver.step_source = geometric_source
    solver.source_split = 1              # Godunov splitting of i q1_r/r
    solver.bc_lower[0] = pyclaw.BC.custom
    solver.user_bc_lower = symmetry_bc_lower
    solver.bc_upper[0] = pyclaw.BC.extrap

    r = pyclaw.Dimension(0.0, R_DOMAIN, num_cells, name='r')
    domain = pyclaw.Domain([r])
    state = pyclaw.State(domain, solver.num_eqn, 0)
    state.problem_data['tau'] = probdata.tau
    state.problem_data['kappa'] = probdata.kappa
    state.problem_data['pnonlinear'] = probdata.pnonlinear
    state.problem_data['sigma'] = sigma      # only recorded, for plot labels
    solver.dt_initial = clawdata.cfl_desired * domain.grid.delta[0] * np.sqrt(probdata.tau)

    # Layout of rp1_nlsh: Re q0, Re q1_r, Im q0, Im q1_r.  q0 = sqrt(rho) is
    # sampled at the cell centres, with the profile of the mapped branch of
    # qinit.f90 (a step if sigma = 0).
    rc = state.grid.p_centers[0]
    if sigma > 0:
        rho0 = 0.5 * (RHO_IN + RHO_OUT) + 0.5 * (RHO_OUT - RHO_IN) * np.tanh((rc - R_CAP) / sigma)
    else:
        rho0 = np.where(rc < R_CAP, RHO_IN, RHO_OUT)
    state.q[:, :] = 0.0
    state.q[0, :] = np.sqrt(rho0)

    claw = pyclaw.Controller()
    claw.solution = pyclaw.Solution(state, domain)
    claw.solver = solver
    claw.outdir = outdir
    claw.tfinal = clawdata.tfinal
    claw.num_output_times = clawdata.num_output_times
    claw.keep_copy = False
    if disable_output:
        claw.output_format = None
    return claw


if __name__ == '__main__':
    from clawpack.pyclaw.util import run_app_from_main
    run_app_from_main(setup)
