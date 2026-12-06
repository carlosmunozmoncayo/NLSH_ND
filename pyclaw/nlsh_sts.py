r"""
Split trapezoidal Strang (sts) source treatment for the NLSH FV solver.

The NLSH source (q = z + i w)

    q0_t = i a q0,       a = kappa |q0|^{p-1}
    q1_t = (i/tau) q1

is combined with one unmodified Clawpack wave-propagation step W
(Riemann solvers, transverse corrections, CFL ~ 1) as

    predictor :  q1* = (1 + i h/(2 tau)) q1^n,       q0* = e^{i a h/2} q0^n
    flux step :  q** = W(q*)
    corrector :  q1^{n+1} = q1** / (1 - i h/(2 tau)), q0^{n+1} = e^{i a h/2} q0**

i.e. (I - h S/2) q^{n+1} = W((I + h S/2) q^n): the trapezoidal rule for the
stiff relaxation, split around the flux step, and exact half rotations for
the non-stiff rotation of q0.  Unlike Strang splitting with the exact
exponential, the discrete relaxation equilibrium is preserved for every
h/tau, so the error does not grow like dx^2/tau.  Second order, stable up
to CFL 1.  The AMRClaw version is src/2d/nlsh_sts.f90.

The Clawpack layout of q is read from its number of components:
    1D (4 components):  z0, z1, w0, w1                (src/rp1_nlsh.f90)
    2D (6 components):  z0, z1x, z1y, w0, w1x, w1y    (src/rpn2_nlsh.f90)
"""

# (Re, Im) row pairs of q0 and of each component of q1, by number of rows of q
_Q0 = {4: (0, 2), 6: (0, 3)}
_Q1 = {4: ((1, 3),), 6: ((1, 4), (2, 5))}


def _a_of(q, kappa, p):
    iz, iw = _Q0[q.shape[0]]
    r2 = q[iz]**2 + q[iw]**2
    return kappa * (r2 if p <= 3.0 else r2**((p - 1.0) / 2.0))


def _rotate_q0(q, ang):
    import numpy as np
    iz, iw = _Q0[q.shape[0]]
    c, s = np.cos(ang), np.sin(ang)
    z0, w0 = q[iz].copy(), q[iw].copy()
    q[iz] = c * z0 - s * w0
    q[iw] = s * z0 + c * w0


def _mult_q1(q, mult):
    """q1 <- mult * q1 (mult complex scalar) for every component of q1."""
    mr, mi = mult.real, mult.imag
    for iz, iw in _Q1[q.shape[0]]:
        z, w = q[iz].copy(), q[iw].copy()
        q[iz] = mr * z - mi * w
        q[iw] = mi * z + mr * w


def sts_predictor(q, h, tau, kappa, p=3.0):
    """Explicit half of the trapezoidal source step (in place)."""
    _rotate_q0(q, 0.5 * h * _a_of(q, kappa, p))
    _mult_q1(q, 1.0 + 0.5j * h / tau)


def sts_corrector(q, h, tau, kappa, p=3.0):
    """Implicit half of the trapezoidal source step (in place)."""
    _mult_q1(q, 1.0 / (1.0 - 0.5j * h / tau))
    _rotate_q0(q, 0.5 * h * _a_of(q, kappa, p))


def _sts_solver(base, riemann_solver, pyclaw):
    """Instance of a subclass of `base` (ClawSolver1D or ClawSolver2D of the
    package `pyclaw`, i.e. clawpack.pyclaw or clawpack.petclaw) whose step()
    is predictor -> W -> corrector.

    Only the source handling differs from the base class: the hyperbolic step
    (Riemann solvers, transverse terms, limiters, BCs) is untouched.  The
    predictor runs after dt has been chosen; if the step is rejected (CFL
    too large), PyClaw restores q from its backup, taken before the
    predictor.  Uses state.problem_data['tau'], ['kappa'], ['pnonlinear'].

    An additional (non-stiff) source can be given in solver.step_source, as
    for the base class; it is split around the whole sts step, by Godunov
    (source_split = 1, the default: full step after the corrector) or
    Strang (source_split = 2: half steps before the predictor and after
    the corrector) splitting.
    """

    class _ClawSolverSTS(base):
        def step(self, solution, take_one_step, tstart, tend):
            self.get_dt(solution.t, tstart, tend, take_one_step)
            self.cfl.set_global_max(0.)
            state = solution.states[0]
            pd = state.problem_data
            if self.step_source is not None and self.source_split == 2:
                self.step_source(self, state, self.dt / 2.0)
            sts_predictor(state.q, self.dt, pd['tau'], pd['kappa'], pd['pnonlinear'])
            self.step_hyperbolic(solution)
            if self.cfl.get_cached_max() >= self.cfl_max:
                return False
            sts_corrector(state.q, self.dt, pd['tau'], pd['kappa'], pd['pnonlinear'])
            if self.step_source is not None:
                self.step_source(self, state,
                                 self.dt if self.source_split == 1 else self.dt / 2.0)
            return True

    return _ClawSolverSTS(riemann_solver, claw_package=pyclaw.__name__)


def ClawSolver1D_STS(riemann_solver, pyclaw):
    """ClawSolver1D of `pyclaw` with the sts source step (see _sts_solver)."""
    return _sts_solver(pyclaw.ClawSolver1D, riemann_solver, pyclaw)


def ClawSolver2D_STS(riemann_solver, pyclaw):
    """ClawSolver2D of `pyclaw` with the sts source step (see _sts_solver)."""
    return _sts_solver(pyclaw.ClawSolver2D, riemann_solver, pyclaw)
