from design import initial_design, normalized_initial_design, normalized_bounds, design_labels, print_design_table
from optimization_analysis import baseline_reference, response_summary


def main():
    d0 = initial_design()
    x0 = normalized_initial_design()
    lb, ub = normalized_bounds()
    ref = baseline_reference()
    s = response_summary(ref["analysis"], ref)

    print("20-VARIABLE BICYCLE DESIGN INTERFACE")
    print("=" * 78)
    print(f"Number of variables : {len(d0)}")
    print(f"Baseline mass       : {ref['mass0']:.6f} kg")
    print(f"Baseline |uy_BB|    : {1e3*ref['bb0']:.6f} mm")
    print(f"Stiffness limit     : {1e3*ref['bb_limit']:.6f} mm")
    print("\nBaseline smooth constraint values g <= 0:")
    names = ["stress", "BB stiffness", "frequency", "buckling"]
    for name, g in zip(names, s["g"]):
        print(f"  {name:14s}: {g:+.6f}")

    print("\nTube starting dimensions:")
    for name, Dmm, tmm in print_design_table(d0):
        print(f"  {name:20s} D={Dmm:7.3f} mm  t={tmm:6.3f} mm")

    print("\nNormalized bounds:")
    for lab, lo, x, hi in zip(design_labels(), lb, x0, ub):
        print(f"  {lab:24s}: {lo:9.5f} <= {x:7.4f} <= {hi:9.5f}")


if __name__ == "__main__":
    main()
