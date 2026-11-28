import json
from pathlib import Path
import numpy as np

from optimize_frame import run_optimization
from generate_results import main as generate_results


def main():
    root = Path(__file__).resolve().parent

    r0, p0, dt0, ref = run_optimization(include_buckling=False, maxiter=60, verbose=True)
    np.save(root / "optimum_no_buckling.npy", r0.x)

    r1, p1, dt1, ref = run_optimization(x_start=r0.x, include_buckling=True, maxiter=20, verbose=True)
    np.save(root / "optimum_with_buckling.npy", r1.x)

    history = {
        "without_buckling": p0.history,
        "with_buckling": p1.history,
    }
    (root / "optimization_history.json").write_text(json.dumps(history, indent=2))

    generate_results(
        history=history,
        multipliers_no_buck=getattr(r0, "multipliers", None),
        multipliers_with_buck=getattr(r1, "multipliers", None),
    )


if __name__ == "__main__":
    main()
