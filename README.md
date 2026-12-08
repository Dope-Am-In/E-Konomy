# Papyrus Econ

A modular two-class heterogeneous-agent macroeconomic model featuring:
- **Layer S1 (`production.py`)**: 5 production function classes — **Cobb-Douglas, CES, Leontief, Linear, and Acemoglu–Restrepo Task-Based** (augmenting-then-eclipsing LAT $\alpha$).
- **Layer S2 (`demand.py`)**: Hierarchical (non-homothetic) Normal vs. Luxury baskets with a discrete expenditure jump ($E_{\ell,\min} > E_{n,\max}$) and buffer/spillover closure.
- **Layer S3 (`equilibrium.py`)**: Two-class general equilibrium (flexible vs. sticky wages) + **Sraffian input-output coupling ($\gamma$)** where luxury production depends on normal goods.
- **Layer S4 (`fluid_pde.py`, `monte_carlo.py`)**: 1D finite-volume Chang-Cooper **Fokker-Planck / Continuity PDE** solver validated against a vectorized **10,000-agent Monte Carlo** particle simulator.
- **Layer S5 (`site/`)**: Interactive **Quarto + ObservableJS / Plotly** academic blog deployable directly to **GitHub Pages**.

## Quickstart

```bash
# 1. Run the verification test suite (32 unit tests: derivatives, Euler, Walras's Law, PDE↔MC)
.venv/bin/pytest -v

# 2. Regenerate verified S1-S4 datasets for the interactive blog
.venv/bin/python experiments/generate_blog_data.py

# 3. Preview the interactive Quarto blog locally (requires Quarto CLI: brew install --cask quarto)
quarto preview site
```

## Deploying to GitHub Pages

Push this repository to GitHub, enable **Settings → Pages → Source: GitHub Actions**, and `.github/workflows/publish.yml` will automatically run `pytest`, regenerate the data, render the Quarto site, and deploy it live.
