"""Generate verified S1-S4 simulation datasets for the Quarto + ObservableJS blog.

Outputs:
    site/data/model_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from econ_model import (
    CES,
    CobbDouglas,
    DemandParams,
    EquilibriumParams,
    FluidParams,
    Leontief,
    LinearSubstitutes,
    TaskBased,
    cdf_l1_distance,
    run_monte_carlo,
    solve_fluid_pde,
    solve_static_equilibrium,
    top_share,
    weighted_gini,
)


def _round_list(arr: np.ndarray | list[float], ndigits: int = 5) -> list[float]:
    return [round(float(v), ndigits) for v in arr]


def build_s1_data() -> dict:
    alphas = np.linspace(0.25, 10.0, 120)
    k_ref, x_ref = 19.0, 1.0
    models = {
        "cobb_douglas": CobbDouglas(A0=1.0, beta=0.65, nu=0.5),
        "ces": CES(A0=1.0, sigma=1.6, omega=0.35, nu=0.25, lambda_x=1.0, lambda_k=0.0),
        "leontief": Leontief(a0=22.0, b0=1.0, lambda_x=0.6, lambda_k=0.4),
        "linear": LinearSubstitutes(a0=1.0, b0=1.0, lambda_x=1.2, lambda_k=0.2),
        "task_based": TaskBased(A0=1.0, nu=0.65, sigma=1.4, phi0=0.70, alpha_star=2.5, m=2.5),
    }
    series = {}
    for name, fn in models.items():
        y = fn.output(k_ref, x_ref, alphas)
        mpl = fn.mpl(k_ref, x_ref, alphas)
        ls = fn.labor_share(k_ref, x_ref, alphas)
        series[name] = {
            "output": _round_list(y),
            "mpl": _round_list(mpl),
            "labor_share": _round_list(ls),
        }
    return {"alpha": _round_list(alphas), "k_ref": k_ref, "x_ref": x_ref, "series": series}


def build_s2_s3_data() -> dict:
    rng = np.random.default_rng(42)
    x = rng.lognormal(mean=0.0, sigma=0.65, size=1000)
    w = np.full(1000, 1.0 / 1000)
    alphas = np.linspace(0.5, 9.0, 35)
    gammas = [0.0, 0.25, 0.50]

    prod_sym = TaskBased(A0=1.0, nu=0.65, sigma=1.4, phi0=0.70, alpha_star=2.5, m=2.5)
    prod_n_asym = TaskBased(A0=1.0, nu=0.65, sigma=1.4, phi0=0.70, alpha_star=5.0, m=2.5)
    prod_l_asym = TaskBased(A0=1.0, nu=0.65, sigma=1.4, phi0=0.70, alpha_star=1.5, m=2.5)

    out: dict = {"alpha": _round_list(alphas), "gammas": gammas, "symmetric": {}, "asymmetric": {}}

    for g in gammas:
        key = f"{g:.2f}"
        for mode, (pn, pl) in [
            ("symmetric", (prod_sym, prod_sym)),
            ("asymmetric", (prod_n_asym, prod_l_asym)),
        ]:
            wages, ls_list, qn_cons, qn_int, qn_gross, qlux, gini_list = [], [], [], [], [], [], []
            for a in alphas:
                eq = solve_static_equilibrium(
                    x=x,
                    weights=w,
                    alpha=float(a),
                    prod_n=pn,
                    prod_l=pl,
                    capitalist_share=0.05,
                    params=EquilibriumParams(
                        gamma=g,
                        wage_closure="flexible",
                        demand=DemandParams(q_n_max=2.0, E_lux_min=3.5, eta=0.0, s_w=0.0, s_c=0.30),
                    ),
                )
                wages.append(eq.wage)
                ls_list.append(eq.labor_share)
                qn_cons.append(eq.Q_n_cons)
                qn_int.append(eq.Q_n_int)
                qn_gross.append(eq.Q_n_gross)
                qlux.append(eq.Q_lux)
                gini_list.append(weighted_gini(eq.incomes, w))

            out[mode][key] = {
                "wage": _round_list(wages),
                "labor_share": _round_list(ls_list),
                "Q_n_cons": _round_list(qn_cons),
                "Q_n_int": _round_list(qn_int),
                "Q_n_gross": _round_list(qn_gross),
                "Q_lux": _round_list(qlux),
                "gini": _round_list(gini_list),
            }
    return out


def build_s4_pde_mc_data() -> dict:
    fp = FluidParams(
        x_min=0.05,
        x_max=60.0,
        n_grid=180,
        sigma_w=0.12,
        sigma_c=0.22,
        delta=0.12,
        mu_base=0.08,
        g_growth=0.02,
    )
    eq_p = EquilibriumParams(
        gamma=0.25,
        wage_closure="flexible",
        demand=DemandParams(q_n_max=2.0, E_lux_min=3.5, eta=0.0, s_w=0.0, s_c=0.15),
    )

    models = {
        "task_based": TaskBased(A0=1.0, nu=0.25, sigma=1.4, phi0=0.70, alpha_star=2.0, m=2.5),
        "ces": CES(A0=1.0, sigma=1.6, omega=0.35, nu=0.20, lambda_x=1.0, lambda_k=0.0),
        "cobb_douglas": CobbDouglas(A0=1.0, beta=0.65, nu=0.35),
    }

    results = {}
    for name, prod in models.items():
        pde = solve_fluid_pde(
            prod_n=prod,
            alpha_0=1.0,
            g_alpha=0.03,
            t_max=35.0,
            dt=0.5,
            theta=2.0,
            eq_params=eq_p,
            fluid_params=fp,
        )
        mc = run_monte_carlo(
            prod_n=prod,
            n_agents=10_000,
            alpha_0=1.0,
            g_alpha=0.03,
            t_max=35.0,
            dt=0.5,
            substeps=8,
            theta=2.0,
            eq_params=eq_p,
            fluid_params=fp,
            seed=42,
        )

        # Histogram of final MC particles on the same log-spaced bins (downsampled to 45 bins)
        edges = np.geomspace(fp.x_min, fp.x_max, 46)
        hist_density, _ = np.histogram(mc.x_final, bins=edges, density=True)
        bin_centers = 0.5 * (edges[:-1] + edges[1:])

        ks = cdf_l1_distance(pde.x, pde.densities[-1], pde.dx, mc.x_final)
        gini_path = [
            weighted_gini(eq.incomes, pde.densities[i] * pde.dx)
            for i, eq in enumerate(pde.equilibria)
        ]
        top5_path = [
            top_share(eq.incomes, pde.densities[i] * pde.dx, top_frac=0.05)
            for i, eq in enumerate(pde.equilibria)
        ]

        results[name] = {
            "t": _round_list(pde.t, 3),
            "alpha": _round_list(pde.alpha_path, 4),
            "x_pde": _round_list(pde.x, 4),
            "g_init": _round_list(pde.densities[0], 5),
            "g_mid": _round_list(pde.densities[len(pde.t) // 2], 5),
            "g_final": _round_list(pde.densities[-1], 5),
            "mc_bins": _round_list(bin_centers, 4),
            "mc_density": _round_list(hist_density, 5),
            "ks_distance": round(float(ks), 5),
            "mass_error": float(pde.mass_error),
            "labor_share_pde": _round_list([e.labor_share for e in pde.equilibria], 4),
            "labor_share_mc": _round_list([e.labor_share for e in mc.equilibria], 4),
            "wage_pde": _round_list([e.wage for e in pde.equilibria], 4),
            "Q_n_cons_pde": _round_list([e.Q_n_cons for e in pde.equilibria], 4),
            "Q_lux_pde": _round_list([e.Q_lux for e in pde.equilibria], 4),
            "gini_pde": _round_list(gini_path, 4),
            "top5_pde": _round_list(top5_path, 4),
        }

    return results


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "site" / "data" / "model_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "s1": build_s1_data(),
        "s2_s3": build_s2_s3_data(),
        "s4": build_s4_pde_mc_data(),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote verified S1-S4 blog dataset to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
