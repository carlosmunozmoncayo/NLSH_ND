"""
Radial slices of the density for the radially symmetric DSW (Figure 9(f)).

Not part of the original repository: setplot.py only produces panels (a), (b),
(d) and (e) of Figure 9. Run after `make .output` and `make mapping`:

    python plot_density_slices.py      # writes density_slices.pdf

The plotted quantity is rho = |q0|^2 (inner density 2, outer density 1), which
is what the published panel shows even though its axis is labelled |q0|.

The slices are taken along y = 0, a grid line of the disk mapping, and along
the diagonal x = y, where the mapped cells are most distorted, so that the
figure shows how well the mapped grid preserves radial symmetry. (The
published panel used x = 0 and y = 0, which are both grid lines.) The disk
mapping is symmetric, so these lines are the images of the computational
lines yc = 0 and xc = yc; the radius is taken from mapc2p.

If the radially symmetric 1D reference of radial_1d_pyclaw.py has been
computed (in _output_radial_1d), it is plotted too, as thin black lines.
By default its initial step is smoothed over a width sigma = 0.1 (see that
script).
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from clawpack.pyclaw import Solution
from clawpack.visclaw import gridtools
from mapc2p import mapc2p

# font size knobs (points)
fs_title  = 18
fs_label  = 16
fs_tick   = 14
fs_legend = 12

frames = [1, 5, 10]              # t = 0.024, 0.12, 0.24 (output every 0.024)
color_list  = ['#6C8EBF',  # muted steel blue
               '#AE6B75',  # dusty muted salmon
               '#9C89B8']  # desaturated lavender
color_list2 = ['#2F4A6F',  # dark desaturated navy
               '#7A3E45',  # deep muted brick
               '#5B4A74']  # dark gray-purple
s = np.linspace(0.0, 0.999, 2000)   # computational coordinate along the slice
# (linestyle, (xc, yc), label, colors): solid lines use color_list,
# dotted lines use color_list2
slices = [('-', (s, 0 * s), 'y=0', color_list),
          (':', (s, s), 'x=y', color_list2)]
outdir_1d = '_output_radial_1d'


def density(q):
    return q[0] ** 2 + q[3] ** 2


fig, ax = plt.subplots(figsize=(6, 5.8))
have_1d = os.path.isdir(outdir_1d)
label_1d = '1D radial'
times = []
for i, frame in enumerate(frames):
    sol = Solution(frame, path='_output')
    times.append(sol.t)
    for ls, (xc, yc), name, cols in slices:
        rho = gridtools.grid_output_2d(sol, density, xc, yc)
        xp, yp = mapc2p(xc.reshape(-1, 1), yc.reshape(-1, 1))
        r = np.hypot(xp, yp).ravel()
        ax.plot(r, rho, ls, color=cols[i], lw=2)
    if have_1d:
        sol1 = Solution(frame, path=outdir_1d)
        assert abs(sol1.t - sol.t) < 1e-10, 'the 1D and 2D output times differ'
        q = sol1.state.q          # rp1_nlsh layout: Re q0, Re q1, Im q0, Im q1
        col1d = 'cyan'
        style1d = '-'
        ax.plot(sol1.state.grid.p_centers[0], q[0] ** 2 + q[2] ** 2, style1d, color=col1d, lw=0.6)
        if 'sigma' in sol1.state.problem_data:
            label_1d = rf'1D radial'

handles = [Line2D([], [], color=cols[i], ls=ls, lw=1.5, label=f't={t:.3f}, {name}')
           for i, t in enumerate(times)
           for ls, _, name, cols in slices]
if have_1d:
    handles.append(Line2D([], [], color=col1d, ls=style1d, lw=0.6, label=label_1d))
ax.set_xlim(0, 8)
ax.set_ylim(0.5, 3.5)
ax.set_xlabel(r'$r$', fontsize=fs_label)
ax.set_ylabel(r'$\rho=|q_0|^2$', fontsize=fs_label)
ax.set_title('Density slices', fontsize=fs_title)
ax.tick_params(labelsize=fs_tick)
ax.legend(handles=handles, fontsize=fs_legend)
fig.savefig('density_slices.pdf', bbox_inches='tight')