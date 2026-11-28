import numpy as np

from design import initial_design, normalized_initial_design
from optimization_analysis import baseline_reference, analyze_normalized_design, response_summary
from sensitivities import all_gradients_normalized


def response_vector(x, ref):
    a = analyze_normalized_design(x, include_buckling=True, n_modes=6, n_buckling_modes=3)
    s = response_summary(a, ref)
    return np.r_[s["objective"], s["g"]]


def run_direction(name, v, x0, ref, adj, eps_list):
    v = np.asarray(v, dtype=float)
    v /= np.linalg.norm(v)
    exact = adj @ v
    rows = []
    for eps in eps_list:
        fp = response_vector(x0 + eps*v, ref)
        fm = response_vector(x0 - eps*v, ref)
        fd = (fp - fm)/(2.0*eps)
        err = np.abs(fd - exact)
        rows.append({
            "eps": float(eps),
            "finite_difference": fd,
            "abs_error": err,
            "max_abs_error": float(np.max(err)),
        })
    return {"name": name, "direction": v, "adjoint": exact, "rows": rows}


def run_v6():
    ref = baseline_reference()
    a0 = ref["analysis"]
    d0 = initial_design()
    x0 = normalized_initial_design()

    go, J = all_gradients_normalized(d0, a0, ref)
    adj = np.vstack((go, J))

    rng = np.random.default_rng(417)
    v_size = np.zeros(20); v_size[:16] = rng.normal(size=16)
    v_shape = np.zeros(20); v_shape[16:] = rng.normal(size=4)
    eps_list = [1e-2, 3e-3, 1e-3, 3e-4]

    tests = [
        run_direction("sizing-only", v_size, x0, ref, adj, eps_list),
        run_direction("shape-only", v_shape, x0, ref, adj, eps_list),
    ]
    final_max = max(t["rows"][-1]["max_abs_error"] for t in tests)
    return {
        "labels": ["objective", "stress", "BB stiffness", "frequency", "buckling"],
        "eps_list": eps_list,
        "tests": tests,
        "final_max_abs_error": float(final_max),
        "pass": bool(final_max < 2e-4),
    }


def main():
    r = run_v6()
    print("V6 ADJOINT GRADIENT / CENTRAL-DIFFERENCE TAYLOR CHECK")
    print("="*108)
    for test in r["tests"]:
        print(f"\nDirection: {test['name']}")
        print("Adjoint directional derivatives:")
        for lab, val in zip(r["labels"], test["adjoint"]):
            print(f"  {lab:14s}: {val:+.9e}")
        print("\n  eps        max abs error     objective       stress        stiffness      frequency      buckling")
        for row in test["rows"]:
            err = row["abs_error"]
            print(f"{row['eps']:8.1e}   {row['max_abs_error']:13.4e}   " + "  ".join(f"{e:11.3e}" for e in err))
    print("\n" + "-"*108)
    print(f"Worst absolute directional-derivative error at eps={r['eps_list'][-1]:.1e}: {r['final_max_abs_error']:.4e}")
    print("STATUS:", "PASS" if r["pass"] else "CHECK")


if __name__ == "__main__":
    main()
