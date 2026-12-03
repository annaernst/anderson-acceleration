import numpy as np
from scipy.io import mmread
from scipy.sparse import diags
import matplotlib.pyplot as plt
from jacobi import jacobi_anderson
from gmres import gmres

A = mmread("gr_30_30.mtx").tocsr()
D = A.diagonal()
D_inv = diags(1.0 / D)

rng = np.random.default_rng(42)
x_exact = rng.random(A.shape[0])
b = A @ x_exact

A_prec = D_inv @ A
b_prec = D_inv @ b

tol = 1e-8
max_iter = 10000
m = max_iter

x_list_jacobi = jacobi_anderson(A, b, m=m, tol=tol, max_iter=max_iter)
x_list_gmres = gmres(A_prec, b_prec, m=min(m, A.shape[0]), tol=tol, max_iter=1)
x_list_gmres2 = [x + D_inv @ (b - A @ x) for x in x_list_gmres]

errors_jacobi = [np.linalg.norm(b - A @ x) / np.linalg.norm(b) for x in x_list_jacobi]
errors_gmres = [np.linalg.norm(b - A @ x) / np.linalg.norm(b) for x in x_list_gmres]
errors_gmres2 = [np.linalg.norm(b - A @ x) / np.linalg.norm(b) for x in x_list_gmres2]

print("A.A.-Jacobi iterations:", len(x_list_jacobi) - 1)
print("Preconditioned GMRES iterations:", len(x_list_gmres) - 1)

# Plot 
plt.semilogy(
    errors_jacobi,
    label="Anderson-accelerated Jacobi",
    color="blue"
)
plt.semilogy(
    errors_gmres,
    label="Preconditioned GMRES",
    color="green",
    linestyle="--"
)
plt.semilogy(
    np.arange(1, len(errors_gmres2) + 1), #shift by 1
    errors_gmres2,
    label="Preconditioned GMRES + 1 more Jacobi step",
    color="red",
    linestyle=":",
    linewidth=2
)
plt.xlabel("Iteration")
plt.ylabel("Relative residual")
plt.grid(True)
plt.legend()
plt.show()