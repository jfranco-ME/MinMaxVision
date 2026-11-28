import time
import numpy as np

from design import initial_design
from optimization_analysis import baseline_reference
from sensitivities import all_gradients_normalized


def main():
    ref = baseline_reference()
    a = ref["analysis"]
    d = initial_design()
    t0 = time.perf_counter()
    go, J = all_gradients_normalized(d, a, ref)
    dt = time.perf_counter() - t0

    print("ADJOINT / IMPLICIT SENSITIVITY SUMMARY AT BASELINE")
    print("="*80)
    print(f"Gradient evaluation time: {dt:.3f} s")
    print(f"Objective gradient norm  : {np.linalg.norm(go):.6e}")
    names = ["stress", "BB stiffness", "frequency", "buckling"]
    for name, row in zip(names, J):
        print(f"{name:14s} grad norm: {np.linalg.norm(row):.6e}   max |component|: {np.max(np.abs(row)):.6e}")

    print("\nSelected derivatives with respect to normalized variables:")
    idx = [0, 1, 4, 5, 12, 13, 16, 17, 18, 19]
    labels = ["D_top", "t_top", "D_seat", "t_seat", "D_Lseat", "t_Lseat", "x_S", "z_S", "x_HT", "z_HT"]
    for lab, j in zip(labels, idx):
        print(f"{lab:10s} obj={go[j]:+10.3e} stress={J[0,j]:+10.3e} stiff={J[1,j]:+10.3e} freq={J[2,j]:+10.3e} buck={J[3,j]:+10.3e}")


if __name__ == "__main__":
    main()
