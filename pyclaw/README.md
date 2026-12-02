### FV scheme validation for the NLSH in 2D
The Python interface provided by Clawpack is used for simplicity (note that up to small differnces in handling the parameters, the source is identical to the one used by AMRClaw).
Compiling the source code with `f2py` is necessary. For this, run the following command in this directory:
```bash
bash compile_f2py.sh
```
To run the convergence tests for the NLSH FV solver in 2D, run the following command from this directory:
```bash
python convergence_FV_solver_test.py              #Figure 6 (split-trapezoidal Strang source treatment)
python convergence_FV_solver_test.py strang_exact #Figure 6 (operator splitting with the exact source exponential)
python convergence_sharpclaw_solver_test.py #Figure 12 (Appendix B)
```
To preview an example simulation of the NLSH FV solver in 2D, run the following command from this directory:
```bash
python plane_wave_rectangle_nlsh.py iplot=1
```