r"""
Split trapezoidal Strang (sts) source treatment for the NLSH FV solver.

The NLSH source (q = z + i w, Clawpack layout q[0..5] = z0, z1x, z1y, w0, w1x, w1y)

    q0_t = i a q0,       a = kappa |q0|^{p-1}
    q1_t = (i/tau) q1

is combined with one unmodified Clawpack wave-propagation step W
(Riemann solvers, transverse corrections, CFL ~ 1) as

    predictor :  q1* = (1 + i h/(2 tau)) q1^n,       q0* = e^{i a h/2} q0^n
    flux step :  q** = W(q*)
    corrector :  q1^{n+1} = q1** / (1 - i h/(2 tau)), q0^{n+1} = e^{i a h/2} q0**

i.e. (I - h S/2) q^{n+1} = W((I + h S/2) q^n): the trapezoidal rule for the
stiff relaxation, split around the flux step, and exact evolution of q0.
Second order, stable up to CFL 1.  The AMRClaw version is src/2d/nlsh_sts.f90.
"""


def _a_of(q, kappa, p):
    r2 = q[0]**2 + q[3]**2
    return kappa * (r2 if p <= 3.0 else r2**((p - 1.0) / 2.0))


def _rotate_q0(q, ang):
    import numpy as np
    c, s = np.cos(ang), np.sin(ang)
    z0, w0 = q[0].copy(), q[3].copy()
    q[0] = c * z0 - s * w0
    q[3] = s * z0 + c * w0


def _mult_q1(q, mult):
    """q1 <- mult * q1 (mult complex scalar) for both components of q1."""
    mr, mi = mult.real, mult.imag
    for iz, iw in ((1, 4), (2, 5)):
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


def ClawSolver2D_STS(riemann_solver, pyclaw):
    """Return a ClawSolver2D of the package `pyclaw` (clawpack.pyclaw or
    clawpack.petclaw) whose step() is predictor -> W -> corrector.

    Only the source handling differs from ClawSolver2D: the hyperbolic step
    (Riemann solvers, transverse terms, limiters, BCs) is untouched.  The
    predictor runs after dt has been chosen; if the step is rejected (CFL
    too large), PyClaw restores q from its backup, taken before the
    predictor.  Uses state.problem_data['tau'], ['kappa'], ['pnonlinear'].
    """

    class _ClawSolver2D_STS(pyclaw.ClawSolver2D):
        def step(self, solution, take_one_step, tstart, tend):
            self.get_dt(solution.t, tstart, tend, take_one_step)
            self.cfl.set_global_max(0.)
            state = solution.states[0]
            pd = state.problem_data
            sts_predictor(state.q, self.dt, pd['tau'], pd['kappa'], pd['pnonlinear'])
            self.step_hyperbolic(solution)
            if self.cfl.get_cached_max() >= self.cfl_max:
                return False
            sts_corrector(state.q, self.dt, pd['tau'], pd['kappa'], pd['pnonlinear'])
            return True

    return _ClawSolver2D_STS(riemann_solver, claw_package=pyclaw.__name__)
