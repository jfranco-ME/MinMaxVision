import numpy as np
from optimize_frame import run_optimization, print_final


def main():
    x0 = np.load("optimum_no_buckling.npy")
    r, p, dt, ref = run_optimization(x_start=x0, include_buckling=True, maxiter=20, verbose=True)
    print_final(r, p, dt, ref)
    np.save("optimum_with_buckling.npy", r.x)


if __name__ == "__main__":
    main()
