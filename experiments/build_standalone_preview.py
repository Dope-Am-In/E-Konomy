"""Build a self-contained, zero-install interactive academic blog (site/preview.html).

Embeds site/data/model_results.json directly so it opens cleanly in any browser
with full narrative, physics/math rationale & alternatives, generalized closed-form
equations, real-world empirical data tie-backs, live-updating KaTeX, and Plotly charts.
"""

from __future__ import annotations

from pathlib import Path

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Papyrus Econ — Two-Class Fluid Macroeconomics</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="initMath();"></script>
  <style>
    :root {
      --bg: #ffffff;
      --panel: #f8fafc;
      --border: #e2e8f0;
      --text: #1e293b;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --amber-bg: #fffbeb;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: var(--text); background: var(--bg); line-height: 1.7; }
    .container { max-width: 1080px; margin: 0 auto; padding: 2.25rem 1.5rem 5rem; }
    .kicker { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent); margin-bottom: 0.4rem; }
    h1 { font-size: 2.15rem; line-height: 1.2; margin: 0 0 0.6rem; color: #0f172a; letter-spacing: -0.02em; }
    .subtitle { color: var(--muted); font-size: 1.05rem; margin-bottom: 1.75rem; max-width: 840px; }
    h2 { margin-top: 3rem; padding-top: 1.4rem; border-top: 2px solid var(--border); color: #0f172a; font-size: 1.48rem; }
    h3 { margin-top: 1.45rem; color: #0f172a; font-size: 1.08rem; }
    p { margin: 0.6rem 0 0.9rem; }
    ul, ol { margin: 0.4rem 0 1rem 1.2rem; }
    li { margin-bottom: 0.35rem; }
    .toc { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 1.75rem; }
    .toc a { text-decoration: none; font-size: 0.83rem; font-weight: 600; color: #334155; background: var(--panel); border: 1px solid var(--border); padding: 0.32rem 0.72rem; border-radius: 999px; }
    .toc a:hover { border-color: var(--accent); color: var(--accent); }
    .callout { background: var(--accent-soft); border-left: 4px solid var(--accent); border-radius: 0 8px 8px 0; padding: 0.95rem 1.15rem; margin: 1.1rem 0; }
    .callout-warn { background: var(--amber-bg); border-left: 4px solid #d97706; border-radius: 0 8px 8px 0; padding: 0.95rem 1.15rem; margin: 1.1rem 0; }
    .eq-box { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 0.9rem 1.15rem; margin: 0.9rem 0; overflow-x: auto; }
    .eq-title { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 0.35rem; }
    .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.25rem; margin: 1rem 0 1.25rem; }
    .controls-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.9rem 1.25rem; align-items: end; }
    label { display: block; font-size: 0.84rem; font-weight: 600; color: #334155; margin-bottom: 0.3rem; }
    select, input[type="range"] { width: 100%; }
    select { padding: 0.45rem 0.6rem; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; font-size: 0.9rem; }
    .val-badge { float: right; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; }
    .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    @media (max-width: 820px) { .two-col { grid-template-columns: 1fr; } }
    .chart-box { background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 0.5rem; }
    .metric-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin: 0.75rem 0 1.25rem; }
    .metric-card { background: #fff; border: 1px solid var(--border); border-radius: 8px; padding: 0.65rem 0.9rem; }
    .metric-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
    .metric-value { font-size: 1.22rem; font-weight: 700; color: #0f172a; font-variant-numeric: tabular-nums; }
    .pill-group { display: flex; gap: 0.5rem; flex-wrap: wrap; }
    .pill { border: 1px solid #cbd5e1; background: #fff; color: #334155; padding: 0.35rem 0.75rem; border-radius: 999px; font-size: 0.84rem; cursor: pointer; font-weight: 500; }
    .pill.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    .mode-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.75rem; background: #0f172a; color: #fff; padding: 0.75rem 1.1rem; border-radius: 10px; margin-bottom: 1.5rem; }
    .mode-bar span { font-size: 0.88rem; color: #cbd5e1; }
    .mode-btn { border: 1px solid #475569; background: transparent; color: #e2e8f0; padding: 0.32rem 0.75rem; border-radius: 6px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    .mode-btn.active { background: #2563eb; border-color: #2563eb; color: #fff; }
    .math-block { display: block; }
    body.hide-math .math-block { display: none; }
    .table-wrap { overflow-x: auto; margin: 1rem 0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.89rem; }
    th, td { text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { background: var(--panel); font-weight: 700; color: #0f172a; }
    .live-note { background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 0.75rem 1rem; margin-top: 0.85rem; font-size: 0.92rem; color: #14532d; }
    .card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin: 1rem 0; }
    .card { background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 1rem 1.15rem; }
    .card h4 { margin: 0 0 0.4rem; color: #0f172a; font-size: 1rem; }
    .tag { display: inline-block; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; padding: 0.15rem 0.5rem; border-radius: 999px; background: #e0e7ff; color: #3730a3; margin-bottom: 0.45rem; }
  </style>
</head>
<body>
  <div class="container">
    <div class="kicker">Papyrus Econ · Interactive Mathematical &amp; Empirical Monograph</div>
    <h1>Two-Class Fluid Macroeconomics: Eclipsing Technology, Luxury Demand &amp; Sraffian Floors</h1>
    <div class="subtitle">
      A complete model of an economy where technology first augments and then eclipses labor, consumption splits into normal vs. luxury baskets,
      and wealth evolves like a fluid—with explicit physics derivations, generalized closed-form state equations, and real-world US data checks.
    </div>

    <div class="mode-bar">
      <span><strong>Reading Depth:</strong> Toggle formal equations on or off across the whole page.</span>
      <div class="pill-group">
        <button class="mode-btn active" id="btn-full" onclick="setDepth('full')">Intuition + Formal Equations</button>
        <button class="mode-btn" id="btn-intuition" onclick="setDepth('intuition')">Intuition Only (Hide Heavy Math)</button>
      </div>
    </div>

    <div class="toc">
      <a href="#sec-overview">0. Overview &amp; Equilibrium</a>
      <a href="#sec-physics">1. Physics Models: Why &amp; Alternatives</a>
      <a href="#sec-general">2. Generalized Equations (Profits, Steady State, Labor)</a>
      <a href="#sec-s1">S1. Five Production Functions</a>
      <a href="#sec-s23">S2–S3. Demand Gap &amp; Sraffian γ</a>
      <a href="#sec-s4">S4. Fluid PDE vs. Monte Carlo</a>
      <a href="#sec-data">3. Real-World Data Tie-Back</a>
      <a href="#sec-s5">4. Where This Model Lies</a>
    </div>

    <!-- SECTION 0: OVERVIEW -->
    <h2 id="sec-overview">0. What Are We Modelling — And What Counts as Equilibrium?</h2>
    <p>
      Standard macro models assume a single "representative consumer" who buys one composite good and technology that lifts wages forever.
      We replace that with a <strong>two-class, two-good fluid economy</strong>: a population of mass $P$ spread over productive state $x \in [x_{\min}, x_{\max}]$
      with density $g(x, t)$, split at threshold $\theta$ into <strong>Workers ($x &lt; \theta$)</strong> who earn wages and buy <strong>Normal Goods</strong>,
      and <strong>Capital Owners ($x \ge \theta$)</strong> who hire $k$ workers alongside Labor-Augmenting Technology $\alpha(t)$, earn profits, and buy <strong>Luxury Goods</strong> above a discrete expenditure jump ($E_{\ell,\min} &gt; E_{n,\max}$).
    </p>

    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Equilibrium Concept</th><th>Plain-English Meaning</th><th>Exact Mathematical Criterion</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Static Market Clearing</strong></td>
            <td>All hired workers come from the worker pool; all goods produced are bought; profit per unit capital equalizes across sectors; zero money leaks (Walras's Law).</td>
            <td>$L_d \le L_s$, $Q_n^{\text{gross}} = Q_n^{\text{cons}} + I_n + \gamma Q_\ell$, $Q_\ell^{\text{gross}} = Q_\ell^{\text{cons}}$, $\pi_n/x = \pi_\ell/x$.</td>
          </tr>
          <tr>
            <td><strong>Stationary Steady State</strong></td>
            <td>The population distribution stops changing shape: upward savings drift exactly balances depreciation and random shocks, with zero net flow across any $x$.</td>
            <td>$\frac{\partial g}{\partial t} = 0$ and probability flux $J(x) = 0$ everywhere.</td>
          </tr>
          <tr>
            <td><strong>Steady-Growth State (BGP)</strong></td>
            <td>Output grows at constant rate $g^*$; in the co-moving frame $\tilde{x} = x/e^{g^* t}$, the <em>relative</em> distribution $\tilde{g}(\tilde{x})$ stabilizes (constant Gini &amp; Pareto tail $\mu_P &gt; 1$).</td>
            <td>$\frac{\partial \tilde{g}}{\partial t} = 0$ with drift $v_{\text{eff}} = v - g^* \tilde{x}$ and $s_c r &lt; \delta + g^*$.</td>
          </tr>
          <tr>
            <td><strong>Divergent / Eclipse Regime</strong></td>
            <td>Shared Balanced Growth breaks down: as $\alpha &gt; \alpha^*$, labor share $s_L \to 0$, capital return $s_c r$ exceeds $\delta + g^*$, the Pareto exponent $\mu_P \le 1$, and Gini $\to 1$.</td>
            <td>$s_L(t) \to 0$, $\mu_P \le 1$, mass piles up in a stretching upper tail.</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- SECTION 1: PHYSICS MODELS BREAKDOWN -->
    <h2 id="sec-physics">1. Physics &amp; Mathematical Tools: What Each Does, Why We Chose It &amp; Alternatives</h2>
    <p>
      Every mathematical tool in this model is borrowed from statistical physics or structural economics for a specific job.
      Here is what each engine actually does, what the equations mean, why we chose it, and what alternatives exist if you wanted to extend the model:
    </p>

    <div class="card-grid">
      <div class="card">
        <div class="tag">Engine 1 · Eulerian Fluid View</div>
        <h4>Fokker-Planck / Continuity PDE</h4>
        <p><strong>What it does:</strong> Treats the entire population as a continuous 1D fluid of density $g(x, t)$ flowing along wealth/state axis $x$.</p>
        <p><strong>What the math does:</strong> $\partial_t g + \partial_x J = 0$ enforces strict conservation of people. The flux $J = (v - D')g - D\partial_x g$ pits <em>advection</em> (deterministic savings/depreciation drift $v$) against <em>Fickian diffusion</em> (random shocks $D = \frac{1}{2}\sigma^2$). Discretized with a <strong>Chang-Cooper finite-volume scheme</strong> so $g \ge 0$ and mass error is $\sim 10^{-15}$.</p>
        <p><strong>Why this choice:</strong> Gives exact, noise-free steady states, closed-form tail exponents, and clean stability thresholds.</p>
        <p><strong>Alternatives:</strong> (a) <em>Boltzmann kinetic collision integrals</em> (pairwise trading; harder to solve directly); (b) <em>Navier-Stokes momentum equations</em> (adds physical inertia, unnecessary here); (c) <em>HJB + KF Mean-Field Games</em> (Achdou–Moll HACT, if agents optimize savings forward-lookingly instead of Kaldor–Pasinetti rules).</p>
      </div>

      <div class="card">
        <div class="tag">Engine 2 · Lagrangian Particle View</div>
        <h4>Langevin SDE / Monte Carlo Particles</h4>
        <p><strong>What it does:</strong> Simulates $N = 10{,}000$ individual agents moving stochastically through state space with reflecting walls at $[x_{\min}, x_{\max}]$.</p>
        <p><strong>What the math does:</strong> Integrates the Itô SDE $dx_i = v(x_i, t)\,dt + \sigma(x_i)\,dW_i$ via Euler-Maruyama substeps. By the Law of Large Numbers, its empirical histogram is the exact mathematical dual of the Fokker-Planck PDE.</p>
        <p><strong>Why this choice:</strong> Independently cross-verifies the PDE solver (via Kolmogorov-Smirnov distance $\approx 3\%$) and seamlessly handles discrete micro-rules (firm-worker matching, hard thresholds $\theta$, finite-population noise).</p>
        <p><strong>Alternatives:</strong> (a) <em>Network Agent-Based Models (ABMs)</em> with explicit firm-worker graphs (richer micro-detail, no closed-form PDE dual); (b) <em>Krusell-Smith discrete-time projection</em> (tracks only aggregate moments, misses fat tails).</p>
      </div>

      <div class="card">
        <div class="tag">Engine 3 · Self-Similar Scaling</div>
        <h4>Co-Moving BGP Frame ($\tilde{x} = x / e^{g^* t}$)</h4>
        <p><strong>What it does:</strong> Shifts coordinates to "ride alongside" the economy's long-run growth wave $e^{g^* t}$.</p>
        <p><strong>What the math does:</strong> Substituting $g(x, t) = e^{-g^* t}\tilde{g}(\tilde{x}, t)$ into the continuity PDE adds an effective drag term $-g^*\tilde{x}$ to drift, converting a growing wave into a stationary PDE $\partial_t \tilde{g} = 0$.</p>
        <p><strong>Why this choice:</strong> Without rescaling, any growing economy stretches rightward forever and never has $\partial_t g = 0$. The co-moving frame cleanly separates <em>growth</em> from <em>inequality</em>.</p>
        <p><strong>Alternatives:</strong> (a) <em>Log-state transform $z = \ln x$</em> (converts multiplicative capitalist noise into constant-coefficient advection-diffusion); (b) <em>Detrending by instantaneous GDP $Y(t)$</em>.</p>
      </div>

      <div class="card">
        <div class="tag">Engine 4 · Structural Supply Chain</div>
        <h4>Sraffian / Leontief Input-Output ($\gamma$)</h4>
        <p><strong>What it does:</strong> Requires $\gamma$ units of Normal goods as intermediate inputs per unit of Luxury output ($Q_n^{\text{int}} = \gamma Q_\ell$).</p>
        <p><strong>What the math does:</strong> Turns Normal goods into <em>basic commodities</em> (Sraffa, 1960). Free entry pins luxury price to $p_\ell = (1+\gamma)p_n$ (symmetric tech), and shifts capital share $\mu$ back toward the Normal sector.</p>
        <p><strong>Why this choice:</strong> Minimal 1-parameter test of whether upstream supply-chain dependence rescues normal-goods production and worker wages under automation.</p>
        <p><strong>Alternatives:</strong> (a) <em>Full $M \times M$ Leontief input-output matrix $A$</em> (Acemoglu et al. production networks); (b) <em>CES intermediate inputs</em> (lets luxury firms substitute away from basic goods when their price rises).</p>
      </div>
    </div>

    <!-- SECTION 2: GENERALIZED ANALYTICAL EQUATIONS -->
    <h2 id="sec-general">2. Generalized Equations: Profits, Exact Steady State &amp; Labor Participation</h2>
    <p>
      For <em>any</em> constant-returns-to-scale production function $F_j(k, x, \alpha)$ and <em>any</em> population density $g(x, t)$,
      the model yields compact generalized formulas for every state variable:
    </p>

    <div class="eq-box math-block">
      <div class="eq-title">A. Generalized State Income &amp; Profit Formulas (Worker State $x &lt; \theta$ vs. Capitalist State $x \ge \theta$)</div>
      $$\textbf{Worker State } (x &lt; \theta): \qquad y_W(x, t) = w(t)\,e(t), \qquad w(t) = \tilde{p}_j(t)\,\frac{\partial F_j(k_j^*, x, \alpha)}{\partial k}$$
      $$\textbf{Capital Owner State } (x \ge \theta): \qquad \pi(x, t) = \tilde{p}_j(t)\,F_j(k_j^*, x, \alpha) - w(t)\,k_j^* \;\overset{\text{Euler}}{=}\; \underbrace{\tilde{p}_j(t)\,\frac{\partial F_j}{\partial x}}_{r(t)\text{ (return on }x\text{)}}\,x = \big(1 - s_L(\alpha)\big)\,\tilde{p}_j(t)\,Y_j(k_j^*, x, \alpha)$$
      $$\textbf{Aggregate Factor Split:} \qquad W_{\text{tot}}(t) = s_L(\alpha)\,\text{GDP}(t), \qquad \Pi_{\text{tot}}(t) = \big(1 - s_L(\alpha)\big)\,\text{GDP}(t), \qquad s_L(\alpha) \equiv \frac{k^*\,\text{MPL}}{Y}$$
    </div>

    <div class="eq-box math-block">
      <div class="eq-title">B. Exact Generalized Steady-State / BGP Density $g^*(x)$ &amp; Stability Threshold</div>
      Setting zero flux $J(x) = \big(v(x) - g^* x - D'(x)\big)g^*(x) - D(x)\frac{dg^*}{dx} = 0$ integrates in closed form for <em>any</em> drift $v(x)$ and diffusion $D(x)$:
      $$g^*(x) = \frac{\mathcal{N}}{D(x)}\,\exp\!\left(\int_{x_{\min}}^{x} \frac{v(u) - g^* u}{D(u)}\,du\right)$$
      Evaluating this integral on the two sides of the class threshold $\theta$ gives the <strong>two-class Yakovenko/Pareto structure</strong> analytically:
      <ul>
        <li><strong>Workers ($x &lt; \theta$, additive noise $D_W = \frac{1}{2}\sigma_W^2$, drift $v_W = \mu_0 - (\delta+g^*)x$):</strong>
          $$g^*_W(x) \propto \exp\!\left(-\frac{(\delta + g^*)(x - x_0)^2}{\sigma_W^2}\right) \qquad \text{(Compressed Gaussian / Boltzmann-Gibbs bulk)}$$</li>
        <li><strong>Capital Owners ($x \ge \theta$, multiplicative noise $D_C(x) = \frac{1}{2}\sigma_C^2 x^2$, profit drift $v_C(x) = (s_c r - \delta - g^*)x$):</strong>
          $$g^*_C(x) \propto x^{-(1 + \mu_P)}, \qquad \boxed{\mu_P = 1 - \frac{2\big(s_c\, r(\alpha) - \delta - g^*\big)}{\sigma_C^2}} \qquad \text{(Exact Pareto power-law tail!)}$$</li>
      </ul>
      <strong>Exact Stability Condition for a Balanced Growth Path:</strong> A finite-mean steady-growth distribution exists <strong>if and only if $\mu_P &gt; 1$</strong>, which requires
      $$s_c\, r(\alpha) &lt; \delta + g^* \qquad (\text{Capitalist reinvestment rate } \times \text{ profit rate} &lt; \text{depreciation} + \text{growth rate}).$$
      The moment eclipsing technology pushes $r(\alpha)$ above $(\delta + g^*)/s_c$, the Pareto exponent drops to $\mu_P \le 1$, the mean diverges, and inequality explodes.
    </div>

    <div class="eq-box math-block">
      <div class="eq-title">C. What This Means for Labor Participation Over Time ($e(t)$ and $s_L(t)$)</div>
      <ol>
        <li><strong>Participation in Value Added (Labor Share $s_L(t)$):</strong> Even with 100% headcount employment ($e = 1$), labor's share of total output evolves as
          $$\frac{\dot{s}_L}{s_L} = \frac{\dot{w}}{w} + \frac{\dot{P}_W}{P_W} - \frac{\dot{Y}}{Y}.$$
          In the <em>augmenting</em> phase ($\alpha &lt; \alpha^*$), $\dot{w}/w \approx \dot{Y}/Y$ so $s_L$ holds steady. In the <em>eclipsing</em> phase ($\alpha &gt; \alpha^*$), $\dot{w}/w &lt; 0 &lt; \dot{Y}/Y$, so labor's economic participation collapses even if everyone still has a job.</li>
        <li><strong>Headcount Labor Participation ($e(t)$ under a Subsistence Wage Floor $w \ge w_{\min}$):</strong> Whenever competitive $\text{MPL}(\alpha)$ falls below $w_{\min}$, firms cut hiring to $k^*(w_{\min}, x, \alpha)$, and headcount labor participation drops strictly below 1:
          $$e(t) = \min\!\left(1,\; \frac{\int_{\theta}^{x_{\max}} k^*(w_{\min}, x, \alpha(t))\,g(x,t)\,dx}{\int_{x_{\min}}^{\theta} g(x,t)\,dx}\right), \qquad u(t) = 1 - e(t) &gt; 0.$$</li>
      </ol>
    </div>

    <!-- LAYER S1 -->
    <h2 id="sec-s1">Layer S1: Five Production Functions (Live Playground)</h2>
    <p>
      Toggle all <strong>5 classic production functions</strong> below and drag the sliders. Notice how <em>only</em>
      <strong>Task-Based</strong> produces a true augmenting-then-eclipsing hump in $\text{MPL}(\alpha)$, while <strong>CES ($\sigma &gt; 1$)</strong>
      erodes labor share monotonically and <strong>Cobb-Douglas</strong> freezes labor share forever.
    </p>

    <div class="panel">
      <div class="controls-grid">
        <div>
          <label for="s1-prod">Production Function</label>
          <select id="s1-prod">
            <option value="task_based" selected>5. Task-Based (Acemoglu–Restrepo: Augmenting → Eclipsing)</option>
            <option value="ces">2. CES (Constant Elasticity of Substitution)</option>
            <option value="cobb_douglas">1. Cobb-Douglas (σ = 1 Baseline)</option>
            <option value="leontief">3. Leontief (σ → 0 Fixed Proportions)</option>
            <option value="linear">4. Linear (σ → ∞ Perfect Substitutes)</option>
          </select>
        </div>
        <div>
          <label for="s1-sigma">Elasticity $\sigma$ <span class="val-badge" id="v-sigma">1.50</span></label>
          <input id="s1-sigma" type="range" min="0.4" max="3.0" step="0.05" value="1.5" />
        </div>
        <div>
          <label for="s1-astar">Eclipse Threshold $\alpha^*$ <span class="val-badge" id="v-astar">2.5</span></label>
          <input id="s1-astar" type="range" min="1.0" max="6.0" step="0.1" value="2.5" />
        </div>
        <div>
          <label for="s1-m">Displacement Steepness $m$ <span class="val-badge" id="v-m">2.5</span></label>
          <input id="s1-m" type="range" min="1.0" max="5.0" step="0.1" value="2.5" />
        </div>
        <div>
          <label for="s1-k">Workers per Capitalist $k$ <span class="val-badge" id="v-k">19</span></label>
          <input id="s1-k" type="range" min="5" max="40" step="1" value="19" />
        </div>
      </div>
    </div>

    <div class="eq-box math-block">
      <div class="eq-title">Active Layer S1 Equation (Updates Live)</div>
      <div id="s1-live-eq"></div>
    </div>
    <div class="chart-box"><div id="chart-s1" style="height:400px;"></div></div>
    <div class="live-note" id="s1-interpretation"></div>

    <!-- LAYERS S2 & S3 -->
    <h2 id="sec-s23">Layers S2 &amp; S3: Non-Homothetic Demand &amp; The Sraffian $\gamma$-Floor</h2>
    <p>
      Embed production into a 1,000-agent two-class equilibrium with a consumption jump ($E_{n,\max} = 2.0 &lt; E_{\ell,\min} = 3.5$)
      and toggle whether luxury production requires $\gamma$ units of normal goods as upstream inputs.
    </p>

    <div class="panel">
      <div class="controls-grid">
        <div>
          <label>Sectoral Automation Regime</label>
          <div class="pill-group" id="s3-mode-group">
            <button class="pill active" data-val="asymmetric">Asymmetric Baumol Bottleneck (α*_n = 5.0 &gt; α*_l = 1.5)</button>
            <button class="pill" data-val="symmetric">Symmetric Automation (α*_n = α*_l = 2.5)</button>
          </div>
        </div>
        <div>
          <label>Sraffian Input-Output Coupling $\gamma$</label>
          <div class="pill-group" id="s3-gamma-group">
            <button class="pill" data-val="0.00">γ = 0.00 (Independent)</button>
            <button class="pill active" data-val="0.25">γ = 0.25 (Moderate)</button>
            <button class="pill" data-val="0.50">γ = 0.50 (Strong Basic Goods)</button>
          </div>
        </div>
      </div>
    </div>
    <div class="two-col">
      <div class="chart-box"><div id="chart-s3-goods" style="height:365px;"></div></div>
      <div class="chart-box"><div id="chart-s3-wages" style="height:365px;"></div></div>
    </div>
    <div class="live-note" id="s3-interpretation"></div>

    <!-- LAYER S4 -->
    <h2 id="sec-s4">Layer S4: Fluid Dynamics (Fokker-Planck PDE) vs. 10,000-Agent Monte Carlo</h2>
    <p>
      35-year coupled evolution ($g_\alpha = 3\%/\text{yr}$, co-moving BGP frame $g^* = 2\%/\text{yr}$).
      Verify directly that the deterministic PDE (blue curve) and the 10,000-agent Monte Carlo histogram (red dots) agree to within ~3% KS distance.
    </p>

    <div class="panel">
      <div class="controls-grid">
        <div>
          <label for="s4-model">Dynamic Economy Model</label>
          <select id="s4-model">
            <option value="task_based" selected>Task-Based (Augmenting → Eclipsing: Divergent Inequality)</option>
            <option value="ces">CES (σ = 1.6 Gross Substitutes)</option>
            <option value="cobb_douglas">Cobb-Douglas (Constant 65% Labor Share BGP)</option>
          </select>
        </div>
      </div>
    </div>

    <div class="metric-strip" id="s4-metrics"></div>
    <div class="two-col">
      <div class="chart-box"><div id="chart-s4-dist" style="height:385px;"></div></div>
      <div class="chart-box"><div id="chart-s4-traj" style="height:385px;"></div></div>
    </div>
    <div class="live-note" id="s4-interpretation"></div>

    <!-- SECTION 3: REAL-WORLD DATA TIE-BACK -->
    <h2 id="sec-data">3. Real-World Empirical Tie-Back: Does Any of This Match Reality?</h2>
    <p>
      A theoretical model is only useful if it speaks to real data. Below we benchmark our model's outputs against four well-documented
      <strong>US macroeconomic stylized facts</strong> (BEA/FRED, IRS/Yakovenko, World Inequality Database, and BEA Input-Output tables):
    </p>

    <div class="chart-box"><div id="chart-empirical" style="height:370px;"></div></div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Empirical Stylized Fact (Real Data)</th><th>Observed US Range</th><th>What Our Model Predicts</th><th>Takeaway / Verdict</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Labor Share of GDP</strong><br/><span style="color:var(--muted);font-size:0.82rem;">BEA / FRED (1950–2024)</span></td>
            <td>Fell from <strong>~65%</strong> (1950–80) to <strong>~56–59%</strong> (2015–24)</td>
            <td>Cobb-Douglas: frozen at <strong>65%</strong>.<br/>CES ($\sigma=1.6$): drifts down.<br/>Task-Based: <strong>65% → 14%</strong> (unregulated eclipse).</td>
            <td><strong>Validates non-Cobb-Douglas:</strong> Real data already shows the early displacement drift; Task-Based shows the extreme unregulated AI-eclipse limit.</td>
          </tr>
          <tr>
            <td><strong>Two-Class Wealth/Income Shape</strong><br/><span style="color:var(--muted);font-size:0.82rem;">US IRS Data (Yakovenko &amp; Ludwig)</span></td>
            <td>Bottom <strong>93–96%</strong> exponential; Top <strong>4–7%</strong> Pareto tail ($\mu_P \approx 1.4\text{--}1.8$)</td>
            <td>Exact Fokker-Planck solution yields Gaussian/exponential bulk ($x&lt;\theta$) + Pareto power law ($x\ge\theta$).</td>
            <td><strong>Strong structural match:</strong> Additive worker shocks + multiplicative capital returns naturally reproduce the empirical two-class kink.</td>
          </tr>
          <tr>
            <td><strong>Top-5% Income Share &amp; Gini</strong><br/><span style="color:var(--muted);font-size:0.82rem;">US Census / WID / Piketty-Saez</span></td>
            <td>Pre-tax Top-5%: <strong>22% (1980) → ~38% (2022)</strong>; Income Gini <strong>~0.49</strong>; Wealth Gini <strong>~0.83</strong></td>
            <td>CES (35y): Top-5% <strong>37%</strong>, Gini <strong>0.33</strong>.<br/>Task-Based (35y): Top-5% <strong>86%</strong>, Gini <strong>0.83</strong>.</td>
            <td><strong>Reality sits between CES and early Task-Based:</strong> Real-world taxes, transfers, and hybrid pensions prevent the full unregulated 0.83 income Gini (though US <em>wealth</em> Gini is already ~0.83!).</td>
          </tr>
          <tr>
            <td><strong>Intermediate Input Share ($\gamma$)</strong><br/><span style="color:var(--muted);font-size:0.82rem;">BEA Input-Output Tables</span></td>
            <td>Intermediate inputs are <strong>~40–45%</strong> of gross output; luxury/services draw <strong>~0.25–0.40</strong> from basic sectors</td>
            <td>$\gamma \in [0.25, 0.50]$ under Asymmetric Baumol bottleneck props up real wages &amp; normal output.</td>
            <td><strong>Explains real-world resilience:</strong> Hard-to-automate physical/service bottlenecks (Baumol cost disease) act as a natural Sraffian stabilizer for labor.</td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- SECTION 4: WHERE THIS MODEL LIES -->
    <h2 id="sec-s5">4. Where This Model Lies (Explicit Assumptions &amp; Boundaries)</h2>
    <div class="callout-warn">
      <strong>Five deliberate simplifications to keep in mind:</strong>
      <ol style="margin-bottom:0;">
        <li><strong>Exogenous LAT Growth:</strong> $\alpha(t)$ grows at fixed rate $g_\alpha$ rather than via an explicit R&amp;D sector funded by profits.</li>
        <li><strong>Sharp Class Split ($\theta$):</strong> Agents below $\theta$ earn strictly wages and agents above $\theta$ earn strictly profits; real economies include hybrid middle-class households holding pensions/equities.</li>
        <li><strong>No Government or Transfers:</strong> No taxes, UBIs, or safety nets — so the Task-Based Gini surge represents an <em>unregulated pure-market baseline</em>.</li>
        <li><strong>Closed Economy:</strong> No international trade or offshoring of normal vs. luxury production.</li>
        <li><strong>No Endogenous New-Task Reinstatement:</strong> Acemoglu–Restrepo's creation of <em>new</em> human-centric tasks is left as the natural next extension.</li>
      </ol>
    </div>
  </div>

  <script>
    const MODEL_DATA = __MODEL_DATA_JSON__;

    function setDepth(mode) {
      document.body.classList.toggle("hide-math", mode === "intuition");
      document.getElementById("btn-full").classList.toggle("active", mode === "full");
      document.getElementById("btn-intuition").classList.toggle("active", mode === "intuition");
    }

    function renderKaTeXElement(el, tex) {
      if (window.katex) {
        katex.render(tex, el, {displayMode: true, throwOnError: false});
      } else {
        el.textContent = tex;
      }
    }

    const S1_FORMULAS = {
      task_based: String.raw`Y = A_0 \alpha^{\nu}\Big[\phi(\alpha)\,k^{\rho} + \big(1-\phi(\alpha)\big)(\alpha x)^{\rho}\Big]^{1/\rho}, \qquad \phi(\alpha) = \frac{\phi_0}{1+(\alpha/\alpha^*)^m}, \qquad \rho = \frac{\sigma-1}{\sigma}`,
      ces: String.raw`Y = A_0 \alpha^{\nu}\Big[\omega\,(\alpha x)^{\rho} + (1-\omega)\,k^{\rho}\Big]^{1/\rho}, \qquad \text{MPL} = (1-\omega)\frac{Y}{Z}k^{\rho-1}, \qquad \rho = \frac{\sigma-1}{\sigma}`,
      cobb_douglas: String.raw`Y = A_0 \alpha^{\nu}\,x^{1-\beta}\,k^{\beta}, \qquad \text{MPL} = \beta\frac{Y}{k}, \qquad s_L \equiv \frac{k\,\text{MPL}}{Y} = \beta = 0.65 \text{ (constant)}`,
      leontief: String.raw`Y = \min\!\big(a_0 \alpha^{0.6} x,\; b_0 \alpha^{0.4} k\big), \qquad \text{MPL} = \begin{cases} b_0 \alpha^{0.4} &amp; \text{labor-constrained} \\ 0 &amp; \text{capital-constrained} \end{cases}`,
      linear: String.raw`Y = a_0 \alpha^{1.2} x + b_0 \alpha^{0.2} k, \qquad \text{MPL} = b_0 \alpha^{0.2}, \qquad s_L(\alpha) = \frac{b_0 \alpha^{0.2} k}{a_0 \alpha^{1.2} x + b_0 \alpha^{0.2} k} \to 0`
    };

    function renderS1() {
      const prod = document.getElementById("s1-prod").value;
      const sigmaVal = parseFloat(document.getElementById("s1-sigma").value);
      const alphaStar = parseFloat(document.getElementById("s1-astar").value);
      const mVal = parseFloat(document.getElementById("s1-m").value);
      const k = parseFloat(document.getElementById("s1-k").value);

      document.getElementById("v-sigma").textContent = sigmaVal.toFixed(2);
      document.getElementById("v-astar").textContent = alphaStar.toFixed(1);
      document.getElementById("v-m").textContent = mVal.toFixed(1);
      document.getElementById("v-k").textContent = k.toFixed(0);
      renderKaTeXElement(document.getElementById("s1-live-eq"), S1_FORMULAS[prod]);

      const alphas = Array.from({length: 140}, (_, i) => 0.25 + (9.75 * i) / 139);
      const x = 1.0;
      const sig = Math.abs(sigmaVal - 1.0) < 0.03 ? 1.03 : sigmaVal;
      const rho = (sig - 1.0) / sig;

      const Ys = [], mpls = [], lss = [];
      for (const a of alphas) {
        let Y, mpl, ls;
        if (prod === "cobb_douglas") {
          const beta = 0.65, nu = 0.5;
          Y = Math.pow(a, nu) * Math.pow(x, 1 - beta) * Math.pow(k, beta);
          mpl = beta * Y / k; ls = beta;
        } else if (prod === "ces") {
          const omega = 0.35, nu = 0.25;
          const z = omega * Math.pow(a * x, rho) + (1 - omega) * Math.pow(k, rho);
          Y = Math.pow(a, nu) * Math.pow(z, 1 / rho);
          mpl = (1 - omega) * (Y / z) * Math.pow(k, rho - 1); ls = (k * mpl) / Y;
        } else if (prod === "leontief") {
          const cap = 22.0 * Math.pow(a, 0.6) * x;
          const lab = 1.0 * Math.pow(a, 0.4) * k;
          Y = Math.min(cap, lab); mpl = lab <= cap ? Math.pow(a, 0.4) : 0.0;
          ls = Y > 0 ? (k * mpl) / Y : 0;
        } else if (prod === "linear") {
          Y = Math.pow(a, 1.2) * x + Math.pow(a, 0.2) * k;
          mpl = Math.pow(a, 0.2); ls = (k * mpl) / Y;
        } else {
          const nu = 0.65, phi0 = 0.70;
          const phi = phi0 / (1.0 + Math.pow(a / alphaStar, mVal));
          const z = phi * Math.pow(k, rho) + (1 - phi) * Math.pow(a * x, rho);
          Y = Math.pow(a, nu) * Math.pow(z, 1 / rho);
          mpl = phi * (Y / z) * Math.pow(k, rho - 1); ls = (k * mpl) / Y;
        }
        Ys.push(Y); mpls.push(mpl); lss.push(ls);
      }
      const maxY = Math.max(...Ys);
      const peakAlpha = alphas[mpls.indexOf(Math.max(...mpls))].toFixed(2);

      Plotly.react("chart-s1", [
        {x: alphas, y: mpls, name: "MPL (Worker Productivity / Wage)", line: {color: "#2563eb", width: 3}},
        {x: alphas, y: lss, name: "Labor Share (s_L)", yaxis: "y2", line: {color: "#dc2626", width: 3, dash: "dash"}},
        {x: alphas, y: Ys.map(v => v / maxY), name: "Total Output Y (normalized)", yaxis: "y2", line: {color: "#16a34a", width: 2, dash: "dot"}}
      ], {
        title: `Layer S1: ${prod.replace("_", " ").toUpperCase()}`,
        xaxis: {title: "Technology Level (α)"},
        yaxis: {title: "Marginal Product of Labor (MPL)", rangemode: "tozero"},
        yaxis2: {title: "Labor Share / Normalized Output", overlaying: "y", side: "right", range: [0, 1.05]},
        legend: {orientation: "h", y: -0.22},
        margin: {t: 45, r: 65, b: 75, l: 65}
      }, {responsive: true});

      const notes = {
        task_based: `<strong>What you're seeing:</strong> Worker productivity (blue MPL) rises up to <strong>α ≈ ${peakAlpha}</strong> (<em>augmenting</em>), then peaks and falls as human task share φ(α) decays (<em>eclipsing</em>) while output keeps growing and labor share collapses.`,
        ces: sigmaVal > 1.0
          ? `<strong>What you're seeing (σ = ${sigmaVal.toFixed(2)} &gt; 1):</strong> Gross substitutes. Rising α steadily erodes labor share without a sharp task-displacement hump.`
          : `<strong>What you're seeing (σ = ${sigmaVal.toFixed(2)} &lt; 1):</strong> Gross complements. Rising α makes scarce human labor more valuable, lifting labor share.`,
        cobb_douglas: `<strong>What you're seeing:</strong> Knife-edge σ = 1. Labor share is frozen at 65% forever — Cobb-Douglas cannot generate eclipsing technology.`,
        leontief: `<strong>What you're seeing:</strong> Hard fixed-proportions complements (σ → 0). Whichever factor is scarce captures 100% of marginal value; the surplus factor has MPL = 0.`,
        linear: `<strong>What you're seeing:</strong> Perfect substitutes (σ → ∞). Capital output scales faster than labor, driving labor share smoothly to zero.`
      };
      document.getElementById("s1-interpretation").innerHTML = notes[prod];
    }

    let s3Mode = "asymmetric";
    let s3Gamma = "0.25";
    function renderS3() {
      const a = MODEL_DATA.s2_s3.alpha;
      const d = MODEL_DATA.s2_s3[s3Mode][s3Gamma];
      const d0 = MODEL_DATA.s2_s3[s3Mode]["0.00"];

      Plotly.react("chart-s3-goods", [
        {x: a, y: d.Q_n_cons, name: "Normal (Worker Consumption)", line: {color: "#2563eb", width: 2.5}},
        {x: a, y: d.Q_n_int, name: "Normal (Luxury B2B Input γ·Q_l)", line: {color: "#f59e0b", width: 2.5, dash: "dash"}},
        {x: a, y: d.Q_lux, name: "Luxury Output (Q_l)", line: {color: "#9333ea", width: 3}}
      ], {
        title: `Goods Baskets Sold (γ = ${s3Gamma})`,
        xaxis: {title: "Technology (α)"},
        yaxis: {title: "Real Volume"},
        legend: {orientation: "h", y: -0.28},
        margin: {t: 45, b: 90, l: 55, r: 20}
      }, {responsive: true});

      Plotly.react("chart-s3-wages", [
        {x: a, y: d.wage, name: `Wage w (γ = ${s3Gamma})`, line: {color: "#0f766e", width: 3}},
        {x: a, y: d0.wage, name: "Wage w (γ = 0.00 baseline)", line: {color: "#94a3b8", width: 2, dash: "dot"}},
        {x: a, y: d.gini, name: "Income Gini", yaxis: "y2", line: {color: "#dc2626", width: 2.5, dash: "dash"}}
      ], {
        title: "Real Wages & Income Gini",
        xaxis: {title: "Technology (α)"},
        yaxis: {title: "Real Wage w"},
        yaxis2: {title: "Gini Coefficient", overlaying: "y", side: "right", range: [0, 1]},
        legend: {orientation: "h", y: -0.28},
        margin: {t: 45, b: 90, l: 55, r: 55}
      }, {responsive: true});

      const lastW = d.wage[d.wage.length - 1];
      const lastW0 = d0.wage[d0.wage.length - 1];
      const pctDiff = lastW0 > 0 ? (((lastW - lastW0) / lastW0) * 100).toFixed(1) : "0.0";
      document.getElementById("s3-interpretation").innerHTML = s3Mode === "asymmetric"
        ? `<strong>Sraffian Baumol-Bottleneck Result:</strong> Because Normal goods are harder to automate (α*_n = 5.0 &gt; α*_l = 1.5), turning on γ = ${s3Gamma} pulls labor demand into upstream Normal production and lifts real wages by <strong>+${pctDiff}%</strong> at α = 9 vs. γ = 0.`
        : `<strong>Symmetric Automation Result:</strong> When both sectors automate equally, γ = ${s3Gamma} sustains physical B2B Normal output (orange dashed), but wages barely move (${pctDiff}% vs. γ = 0) because upstream Normal goods are automated too.`;
    }

    function renderS4() {
      const m = document.getElementById("s4-model").value;
      const s = MODEL_DATA.s4[m];
      const lastGini = s.gini_pde[s.gini_pde.length - 1];
      const lastTop5 = s.top5_pde[s.top5_pde.length - 1];
      const lastLS = s.labor_share_pde[s.labor_share_pde.length - 1];

      document.getElementById("s4-metrics").innerHTML = `
        <div class="metric-card"><div class="metric-label">PDE ↔ MC KS Distance</div><div class="metric-value">${(s.ks_distance * 100).toFixed(2)}%</div></div>
        <div class="metric-card"><div class="metric-label">PDE Mass Error</div><div class="metric-value">${s.mass_error.toExponential(1)}</div></div>
        <div class="metric-card"><div class="metric-label">Final Labor Share</div><div class="metric-value">${(lastLS * 100).toFixed(1)}%</div></div>
        <div class="metric-card"><div class="metric-label">Final Top-5% Share</div><div class="metric-value">${(lastTop5 * 100).toFixed(1)}%</div></div>
        <div class="metric-card"><div class="metric-label">Final Gini</div><div class="metric-value">${lastGini.toFixed(3)}</div></div>
      `;

      Plotly.react("chart-s4-dist", [
        {x: s.x_pde, y: s.g_init, name: "PDE Density (t = 0)", line: {color: "#94a3b8", width: 2, dash: "dot"}},
        {x: s.x_pde, y: s.g_final, name: "PDE Density (t = 35)", line: {color: "#2563eb", width: 3}},
        {x: s.mc_bins, y: s.mc_density, name: "Monte Carlo (10,000 agents, t = 35)", mode: "markers", marker: {color: "#dc2626", size: 6, opacity: 0.85}}
      ], {
        title: "Population State Density: Fluid PDE vs. Monte Carlo (Log-Log)",
        xaxis: {title: "Agent State x (vertical dashed line = class cutoff θ = 2.0)", type: "log"},
        yaxis: {title: "Density g(x, t)", type: "log", range: [-4.5, 0.5]},
        shapes: [{type: "line", x0: 2.0, x1: 2.0, y0: 1e-5, y1: 3, line: {color: "#0f172a", width: 1.5, dash: "dash"}}],
        legend: {orientation: "h", y: -0.28},
        margin: {t: 45, b: 90, l: 60, r: 20}
      }, {responsive: true});

      Plotly.react("chart-s4-traj", [
        {x: s.t, y: s.labor_share_pde, name: "Labor Share (PDE)", line: {color: "#2563eb", width: 3}},
        {x: s.t, y: s.labor_share_mc, name: "Labor Share (Monte Carlo)", line: {color: "#dc2626", width: 2, dash: "dot"}},
        {x: s.t, y: s.gini_pde, name: "Income Gini (PDE)", line: {color: "#9333ea", width: 2.5, dash: "dash"}}
      ], {
        title: "35-Year Trajectory: Labor Share & Inequality",
        xaxis: {title: "Time t (years)"},
        yaxis: {title: "Share / Gini Index", range: [0, 1]},
        legend: {orientation: "h", y: -0.28},
        margin: {t: 45, b: 90, l: 55, r: 20}
      }, {responsive: true});

      const s4Notes = {
        task_based: `<strong>Divergent / Eclipse Regime:</strong> PDE and Monte Carlo agree to <strong>${(s.ks_distance * 100).toFixed(2)}% KS</strong>. Labor share plunges to <strong>${(lastLS * 100).toFixed(1)}%</strong> and Gini hits <strong>${lastGini.toFixed(3)}</strong> as capital returns breach the BGP stability threshold.`,
        ces: `<strong>Gradual-Drift Regime (CES σ = 1.6):</strong> Maintains a realistic two-class structure (Top-5% share ${(lastTop5*100).toFixed(1)}%, matching modern US pre-tax income concentration) with slow labor-share erosion.`,
        cobb_douglas: `<strong>Stable Balanced Growth Path:</strong> Labor share stays frozen at 65.0%, Gini stabilizes at <strong>${lastGini.toFixed(3)}</strong>, and the co-moving fluid density settles into a stationary two-class equilibrium.`
      };
      document.getElementById("s4-interpretation").innerHTML = s4Notes[m];
    }

    function renderEmpirical() {
      const tb = MODEL_DATA.s4.task_based;
      const ces = MODEL_DATA.s4.ces;
      const cd = MODEL_DATA.s4.cobb_douglas;

      const metrics = ["Labor Share (%)", "Top-5% Income Share (%)", "Income Gini (×100)"];
      Plotly.react("chart-empirical", [
        {
          x: metrics,
          y: [65.0, 22.0, 39.0],
          name: "US Data ~1980 (BEA / WID)",
          type: "bar",
          marker: {color: "#94a3b8"}
        },
        {
          x: metrics,
          y: [58.0, 38.0, 49.0],
          name: "US Data ~2022 (BEA / WID)",
          type: "bar",
          marker: {color: "#0f172a"}
        },
        {
          x: metrics,
          y: [
            cd.labor_share_pde[cd.labor_share_pde.length - 1] * 100,
            cd.top5_pde[cd.top5_pde.length - 1] * 100,
            cd.gini_pde[cd.gini_pde.length - 1] * 100
          ],
          name: "Model: Cobb-Douglas (t=35)",
          type: "bar",
          marker: {color: "#16a34a"}
        },
        {
          x: metrics,
          y: [
            ces.labor_share_pde[ces.labor_share_pde.length - 1] * 100,
            ces.top5_pde[ces.top5_pde.length - 1] * 100,
            ces.gini_pde[ces.gini_pde.length - 1] * 100
          ],
          name: "Model: CES σ=1.6 (t=35)",
          type: "bar",
          marker: {color: "#2563eb"}
        },
        {
          x: metrics,
          y: [
            tb.labor_share_pde[tb.labor_share_pde.length - 1] * 100,
            tb.top5_pde[tb.top5_pde.length - 1] * 100,
            tb.gini_pde[tb.gini_pde.length - 1] * 100
          ],
          name: "Model: Task-Based Unregulated Eclipse (t=35)",
          type: "bar",
          marker: {color: "#dc2626"}
        }
      ], {
        barmode: "group",
        title: "Model Predictions vs. Real-World US Macroeconomic Benchmarks (1980 vs. 2022)",
        yaxis: {title: "Percent / Index (0–100)", range: [0, 95]},
        legend: {orientation: "h", y: -0.24},
        margin: {t: 48, b: 85, l: 55, r: 20}
      }, {responsive: true});
    }

    function initMath() {
      renderMathInElement(document.body, {
        delimiters: [{left: "$$", right: "$$", display: true}, {left: "$", right: "$", display: false}]
      });
      renderS1();
    }

    ["s1-prod", "s1-sigma", "s1-astar", "s1-m", "s1-k"].forEach(id =>
      document.getElementById(id).addEventListener("input", renderS1)
    );
    document.getElementById("s4-model").addEventListener("change", renderS4);

    document.querySelectorAll("#s3-mode-group .pill").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#s3-mode-group .pill").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        s3Mode = btn.dataset.val;
        renderS3();
      });
    });
    document.querySelectorAll("#s3-gamma-group .pill").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#s3-gamma-group .pill").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        s3Gamma = btn.dataset.val;
        renderS3();
      });
    });

    renderS1();
    renderS3();
    renderS4();
    renderEmpirical();
  </script>
</body>
</html>
"""


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "site" / "data" / "model_results.json"
    out_path = root / "site" / "preview.html"
    data_json = data_path.read_text(encoding="utf-8")
    html = HTML_TEMPLATE.replace("__MODEL_DATA_JSON__", data_json)
    out_path.write_text(html, encoding="utf-8")
    print(f"Built standalone interactive preview at {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
