import numpy as np
import matplotlib.pyplot as plt
import re

def read_monitor(filename):
    iterations = []
    residuals = []

    with open(filename, "r") as file:
        for line in file:
            match = re.search(r"^\s*(\d+)\s+SNES Function norm\s+(\S+)", line)
            iterations.append(int(match.group(1)))
            residuals.append(float(match.group(2)))

    return np.array(iterations), np.array(residuals)

its_aa, res_aa = read_monitor("anderson.txt")
its_ngmres, res_ngmres = read_monitor("ngmres.txt")
# normalize residuals
res_aa = res_aa / res_aa[0]
res_ngmres = res_ngmres / res_ngmres[0]

print("Anderson iterations:", its_aa[-1])
print("NGMRES iterations:", its_ngmres[-1])

plt.semilogy(
    its_aa, res_aa,
    label="Anderson Acceleration",
    color="blue"
)
plt.semilogy(
    its_ngmres, res_ngmres,
    label="NGMRES",
    color="red",
    linestyle="--"
)

plt.xlabel("Iteration")
plt.ylabel("Relative residual")
plt.title("2D Bratu Anderson Acceleration vs. NGMRES")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()