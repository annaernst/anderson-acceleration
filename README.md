To compile the nonlinear PETSc example:

`mpicc ex5.c -o ex5 $(pkg-config --cflags --libs PETSc)`

Run with:

`./ex5 -snes_type anderson -snes_anderson_m 1000 -snes_monitor`

`./ex5 -snes_type ngmres -snes_monitor`