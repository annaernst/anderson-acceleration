import numpy as np
from scipy.io import mmread
from scipy.sparse import diags, eye
from scipy.sparse.linalg import eigs
import matplotlib.pyplot as plt


def gmres(A, b, m=1, tol=1e-8, max_iter=10000):
    x = np.zeros_like(b) # initial guess = 0
    x_list = [x.copy()]

    for k in range(max_iter):
        x_old = x.copy()
        r = b - A @ x 
        beta = np.linalg.norm(r)
        if beta == 0 or beta /  np.linalg.norm(b) < tol:
            return x_list
        
        # Initialize Arnoldi and Hessenberg matrices
        v1 = r / beta
        V = np.zeros((len(b), m + 1))
        V[:, 0] = v1
        H = np.zeros((m + 1, m))

        for j in range(m):
            # Arnoldi step
            w = A @ V[:, j]
            # make w orthogonal to previous basis vectors
            for i in range(j + 1):
                H[i, j] = np.dot(w, V[:, i])
                w = w - H[i, j] * V[:, i]
            H[j+1, j] = np.linalg.norm(w)

            # Solve the least-squares problem
            beta_e1 = np.insert(np.zeros(j + 1), 0, beta)
            y = np.linalg.lstsq(H[:j+2, :j+1], beta_e1, rcond=None)[0]

            # Update approximation
            x = x_old + V[:, :j+1] @ y
            x_list.append(x.copy())
            # Check tolerance
            r = b - A @ x 
            if np.linalg.norm(r) / np.linalg.norm(b) < tol:
                return x_list
            if H[j+1, j] == 0:
                return x_list
            V[:, j+1] = w / H[j+1, j]
            
    return x_list

if __name__ == "__main__":
    A = mmread("gr_30_30.mtx").tocsr() # compressed sparse row format: data, indices, index pointer

    # Calculate spectral radius of B := I-D^{-1}A, need < 1 to guarantee convergence
    D_inv = diags(1.0 / A.diagonal())
    B = eye(A.shape[0]) - D_inv @ A
    spec_rad = abs(eigs(B, k=1, which="LM", return_eigenvectors=False)[0])
    print("Spectral radius:", spec_rad)

    # Solve Ax = b
    rng = np.random.default_rng(42)
    x_exact = rng.random(A.shape[0])
    b = A @ x_exact

    for m in range(7):
        x_list = gmres(A, b, m)
        print("Iterations with m = ", m, ": ", len(x_list) - 1)
        errors = [
            np.linalg.norm(x - x_exact) / np.linalg.norm(x_exact)
            for x in x_list
        ]
        if m == 0:
            plt.semilogy(errors, label=f"m={m}", linestyle="--")
        else:
            plt.semilogy(errors, label=f"m={m}")

    plt.xlabel("Iteration")
    plt.ylabel("Relative solution error")
    plt.grid(True)
    plt.legend()
    plt.show()
