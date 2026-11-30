### Dispersive shock wave, NLSH in 2D
To reproduce Figure 9 in the paper, run the following command from this directory:
```bash
make data
make .output
make mapping
make plots #saved in _plots (panels a, b, d, e)
python plot_density_slices.py #panel f, saved as density_slices.pdf
```
Panel (c) is experimental data reproduced from Hoefer et al. (2006).