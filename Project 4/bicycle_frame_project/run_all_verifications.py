from verification_v1 import run_v1
from verification_v2 import run_v2
from verification_v3_modal import run_v3
from verification_v4_buckling import run_v4
from verification_v5_global import run_v5
from verification_v6_gradient import run_v6


def main():
    v1_results, v1_balance = run_v1()
    v2 = run_v2()
    f3, f3_exact, e3, _ = run_v3()
    v4 = run_v4()
    v5 = run_v5()
    v6 = run_v6()

    e1 = max(row[3] for row in v1_results)
    print("BICYCLE FRAME SOLVER VERIFICATION SUMMARY")
    print("=" * 96)
    print(f"V1 cantilever axial/bending/torsion max relative error : {e1:.3e}")
    print(f"V1 final global balance norm                           : {(sum(x*x for x in v1_balance))**0.5:.3e}")
    print(f"V2 simply-supported deflection relative error          : {v2['deflection_relerr']:.3e}")
    print(f"V2 simply-supported moment relative error              : {v2['moment_relerr']:.3e}")
    print(f"V3 first cantilever frequency relative error           : {e3:.3e}")
    print(f"V4 Euler buckling load-factor relative error            : {v4['relerr']:.3e}")
    print(f"V5 max free-free rigid-body frequency                   : {v5['max_rigid_abs_freq']:.3e} Hz")
    print(f"V5 max force/moment balance residual                    : {v5['max_force_residual']:.3e} N / {v5['max_moment_residual']:.3e} N*m")
    print(f"V6 worst adjoint directional-derivative error           : {v6['final_max_abs_error']:.3e}")
    print("-" * 96)
    passed = (
        e1 < 1e-8 and v2['deflection_relerr'] < 1e-8 and v2['moment_relerr'] < 1e-8
        and e3 < 1e-5 and v4['relerr'] < 1e-4
        and v5['max_rigid_abs_freq'] < 1e-2 and v5['max_force_residual'] < 1e-6
        and v5['max_moment_residual'] < 1e-6 and v6['pass']
    )
    print("STATUS:", "PASS" if passed else "CHECK RESULTS")


if __name__ == "__main__":
    main()
