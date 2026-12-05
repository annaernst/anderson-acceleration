## Nonlinear 2D Bratu PETSc Example

Compile:

`mpicc ex5.c -o ex5 $(pkg-config --cflags --libs PETSc)`

Run (minimal):

`./ex5 -snes_type anderson -snes_anderson_m 1000 -snes_monitor > anderson.txt`

`./ex5 -snes_type ngmres -snes_monitor > ngmres.txt`

Run (same defaults, more nonlinear and larger problem, damping 1.0 or 0.1):
`./ex5 -da_grid_x 81 -da_grid_y 81 -snes_type anderson -snes_anderson_m 10000 -snes_linesearch_type basic -snes_linesearch_damping 0.1 -snes_monitor > anderson.txt`

`./ex5 -da_grid_x 81 -da_grid_y 81 -snes_type ngmres  -snes_ngmres_m 10000 -snes_ngmres_restart_type none -snes_ngmres_select_type none -snes_linesearch_type basic -snes_linesearch_damping 0.1 -snes_monitor > ngmres.txt`

`./ex5 -da_grid_x 81 -da_grid_y 81 -snes_type nrichardson -snes_linesearch_type basic -snes_linesearch_damping 0.1 -snes_max_it 10000 -snes_monitor > picard.txt`

Plot:

`python3 plot_petsc.py`