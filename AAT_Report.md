# Performance Comparison of Grey Wolf Optimizer (GWO) and Particle Swarm Optimization (PSO) on 30-Dimensional Numerical Benchmark Functions

*Department of Machine Learning*

### Submitted by

| Field | Details |
| :--- | :--- |
| **Student Name** | **Team Member 1:** SHIVA KALYAN G<br>**Team Member 2:** SHRAVAN SHREEVATHSA<br>**Team Member 3:** SUMUKH CHAVAN |
| **USN** | **Team Member 1:** 1BM24A1152 *(verify if 1BM24AI152)*<br>**Team Member 2:** 1BM24AI155<br>**Team Member 3:** 1BM24AI173 |
| **Semester & Section** | 5th 'G' |

---

## ABSTRACT

Metaheuristic optimization algorithms inspired by biological collectives are widely applied to continuous, non-linear, and high-dimensional optimization problems where classical gradient-based methods fail due to non-convexity, multimodality, or lack of analytical derivatives. This report presents a controlled, from-scratch empirical comparison of two prominent swarm intelligence algorithms—**Grey Wolf Optimizer (GWO)** and **Particle Swarm Optimization (PSO)**—implemented purely in Python 3.13 and NumPy without external optimization packages. Both algorithms are evaluated under an identical computational budget ($D = 30$ dimensions, population size $N = 30$, maximum iterations $T = 500$, totaling $15{,}030$ objective evaluations per run) across $30$ paired independent runs using shared initial populations on three standard mathematical benchmarks: **Sphere** (unimodal, convex), **Rastrigin** (highly multimodal), and **Rosenbrock** (non-separable narrow curved valley). Performance is quantified via final fitness (best, mean, median, worst), dispersion (standard deviation and interquartile range), wall-clock execution time, convergence speed (iterations to $99\%$ and $99.9\%$ fitness reduction and curve area under curve), success rate ($\le 10^{-2}$ and $\le 10^{-4}$), and two-sided paired Wilcoxon signed-rank tests ($\alpha = 0.05$). Experimental results demonstrate that GWO achieves statistically significant superior solution accuracy on all three benchmarks ($p = 1.8626 \times 10^{-9}$ on Sphere and Rosenbrock; $p = 1.6838 \times 10^{-6}$ on Rastrigin), reaching a mean fitness of $5.8088 \times 10^{-31}$ on Sphere ($100\%$ success) versus $5.7585 \times 10^{-1}$ for PSO ($0\%$ success), $12.9406$ on Rastrigin ($20\%$ success) versus $49.3429$ for PSO, and $26.9549$ on Rosenbrock versus $233.8444$ for PSO. Conversely, PSO executes $21.0\%\text{--}25.2\%$ faster per run across all functions due to simpler vector and random-number operations, and exhibits lower fitness dispersion on Rastrigin ($\sigma = 12.5169$ vs. $20.5737$) despite worse mean accuracy. Neither algorithm solves 30-dimensional Rosenbrock to $10^{-2}$ within 500 iterations, illustrating fundamental trade-offs between hierarchical contraction and momentum-based swarm search.

---

## TABLE OF CONTENTS

| CH. NO. | TITLE | PAGE NO. |
| :---: | :--- | :---: |
| | Abstract | i |
| | Table of Contents | ii |
| 1 | Title and Problem Context | 1 |
| 2 | Objectives and Research Question | 2 |
| 3 | Problem Formulation and data | 3 |
| 4 | Selected algorithms and natural inspiration | 4 |
| 5 | Experimental Design and Simulation Setup | 6 |
| 6 | Implementation / Simulation | 7 |
| 7 | Results and Data Visualization | 9 |
| 8 | Comparative Analysis and Justification | 14 |
| 9 | Conclusion | 15 |
| 10 | Team plan and contribution | 16 |
| 11 | Learning Outcomes and SDG Mapped | 17 |
| 12 | Ethics, sustainability, and real-world relevance | 18 |
| 13 | References | 19 |

*(Page numbers above correspond to the formatted Word report.)*

---

## Chapter 1: TITLE AND PROBLEM CONTEXT

### 1.1 Project title:
**Controlled Empirical Comparison of Grey Wolf Optimizer (GWO) and Particle Swarm Optimization (PSO) on 30-Dimensional Continuous Optimization Benchmarks**

### 1.2 Application domain / real-world context:
Continuous global optimization is foundational across machine learning hyperparameter tuning, neural network weight optimization, engineering structural design, power grid economic dispatch, robotics path planning, and industrial scheduling. In such real-world domains, objective landscapes are frequently non-convex, multimodal, or coupled across dozens of decision variables, making analytical gradients unavailable or causing classical local optimizers (e.g., gradient descent, quasi-Newton methods) to stagnate in poor local minima. Nature-inspired swarm intelligence algorithms provide derivative-free, population-based global search capable of navigating complex continuous domains. However, practitioners require rigorous empirical evidence to select between competing swarm paradigms—such as leadership-hierarchy search versus velocity-memory flocking—under fixed compute budgets.

### 1.3 Problem statement:
Given a continuous minimization task $f: \Omega \subset \mathbb{R}^D \to \mathbb{R}$ over a $D = 30$-dimensional hypercube $\Omega = [lb, ub]^D$, the objective is to locate a decision vector $\mathbf{x}^* = (x_1^*, x_2^*, \dots, x_D^*) \in \Omega$ minimizing $f(\mathbf{x})$ within a strict budget of $N = 30$ search agents and $T = 500$ iterations ($15{,}030$ function evaluations per run), subject to uniform box constraints $lb \le x_j \le ub$. Published comparisons between GWO and PSO frequently suffer from mismatched population sizes, unequal evaluation budgets, unseeded random initialization, or cherry-picked unimodal tests. This study addresses that gap by executing a strictly paired, reproducible empirical benchmark comparing from-scratch implementations of GWO and canonical inertia-weighted PSO across unimodal (Sphere), multimodal (Rastrigin), and non-separable narrow-valley (Rosenbrock) landscapes. Understanding their relative accuracy, convergence speed, stability, and runtime cost matters directly for selecting reliable optimizers in resource-constrained engineering and machine learning workflows.

### 1.4 Nature-inspired basis:
- **Grey Wolf Optimizer (GWO):** Emulates the strict four-tier social dominance hierarchy ($\alpha, \beta, \delta, \omega$) and cooperative group-hunting behavior—tracking, encircling, harassing, and attacking prey—observed in wild grey wolf (*Canis lupus*) packs (Mirjalili et al., 2014; Muro et al., 2011).
- **Particle Swarm Optimization (PSO):** Emulates the decentralized emergent flocking and foraging behavior of bird flocks and fish schools, where each individual adjusts its flight trajectory using its own velocity momentum, personal best historical experience ($\mathbf{P}_{best}$), and the swarm's shared global best discovery ($\mathbf{G}_{best}$) (Kennedy & Eberhart, 1995; Shi & Eberhart, 1998).

---

## Chapter 2: OBJECTIVES AND RESEARCH QUESTION

### 2.1 Objectives:
1. **From-Scratch Implementation:** Implement both GWO and canonical linearly decreasing inertia-weight PSO cleanly in modular Python 3 and NumPy (`gwo.py`, `pso.py`) without external metaheuristic libraries.
2. **Controlled Paired Benchmarking:** Evaluate both algorithms across three standard 30-dimensional benchmark functions (Sphere, Rastrigin, Rosenbrock) using identical population sizes ($N = 30$), iteration limits ($T = 500$), domain bounds, and shared initial candidate populations across $30$ paired independent runs (`base_seed = 42`).
3. **Multi-Metric Quantitative Assessment:** Measure and compare solution quality (best, mean, median, worst fitness), statistical dispersion (standard deviation and interquartile range), convergence speed (iterations to $99\%$ and $99.9\%$ fitness reduction from Iteration 1; mean curve area under curve), success rate ($\le 10^{-2}$ and $\le 10^{-4}$), and wall-clock execution time.
4. **Statistical Validation and Visualization:** Apply non-parametric two-sided paired Wilcoxon signed-rank tests ($\alpha = 0.05$) and generate labeled 300-DPI convergence plots, average fitness bar charts, execution time comparisons, and fitness box plots.
5. **Objective Architectural Synthesis:** Explain observed performance differences by linking quantitative results to each algorithm's mathematical update dynamics and landscape geometry.

### 2.2 Research question:
Under an identical computational budget ($D = 30$, $N = 30$, $T = 500$, $15{,}030$ function evaluations, and identical initial populations across 30 paired runs), which algorithm—**Grey Wolf Optimizer (GWO)** or **Particle Swarm Optimization (PSO)**—achieves superior solution accuracy, faster convergence, higher run-to-run stability, and lower wall-clock computational cost across unimodal (Sphere), multimodal (Rastrigin), and non-separable curved-valley (Rosenbrock) continuous optimization problems?

### 2.3 Success criteria:
Before running the experiments, the evaluation metrics and decision rules were fixed as follows:
1. **Primary Solution-Quality Criterion:** An algorithm is judged superior in accuracy on a benchmark if it achieves a lower mean and median final fitness across 30 paired runs AND the difference is statistically significant on a two-sided paired Wilcoxon signed-rank test at $\alpha = 0.05$ ($p < 0.05$).
2. **Tolerance-Based Success Rate:** A single run is counted as a successful solve if its final best fitness satisfies $f(\mathbf{x}_{\text{best}}) \le 10^{-2}$ (primary threshold defined in `BenchmarkSpec.success_threshold`) and $f(\mathbf{x}_{\text{best}}) \le 10^{-4}$ (strict threshold).
3. **Convergence Speed Criterion:** Faster convergence is indicated by fewer iterations required to achieve $99\%$ and $99.9\%$ fitness reduction relative to Iteration 1 best fitness, alongside a lower mean convergence curve AUC.
4. **Stability and Efficiency Criteria:** Higher stability is indicated by lower standard deviation ($\sigma$) and interquartile range (IQR) across the 30 runs; higher computational efficiency is indicated by lower mean wall-clock execution time per run (`time.perf_counter()`). If neither algorithm dominates all criteria on a benchmark, the trade-off is reported explicitly without forced universal ranking.

---

## Chapter 3: PROBLEM FORMULATION AND DATA

| Item | Description |
| :--- | :--- |
| **Decision variables / representation** | Real-valued continuous vector $\mathbf{x} = (x_1, x_2, \dots, x_D)^T \in \mathbb{R}^D$, with $D = 30$ dimensions. Each candidate solution (wolf position in GWO, particle position in PSO) is stored as a 1D `np.float64` array of shape `(30,)`; a population of $N = 30$ candidates forms a matrix $\mathbf{P} \in \mathbb{R}^{30 \times 30}$. |
| **Objective function(s)** | **Minimization** of three standard scalar objective functions $f_k(\mathbf{x}) \to \min$:<br>1. **Sphere ($f_1$):** $f_1(\mathbf{x}) = \sum_{i=1}^{D} x_i^2$, where $x_i$ is the $i$-th decision variable and $D=30$.<br>2. **Rastrigin ($f_2$):** $f_2(\mathbf{x}) = 10D + \sum_{i=1}^{D}\left[x_i^2 - 10\cos(2\pi x_i)\right]$, where $10D$ is the baseline offset ensuring $f_2(\mathbf{0})=0$ and $\cos(2\pi x_i)$ introduces regularly spaced sinusoidal local minima.<br>3. **Rosenbrock ($f_3$):** $f_3(\mathbf{x}) = \sum_{i=1}^{D-1}\left[100(x_{i+1} - x_i^2)^2 + (x_i - 1)^2\right]$, where consecutive variables $(x_i, x_{i+1})$ are nonlinearly coupled along a parabolic valley $x_{i+1}=x_i^2$. |
| **Constraints / bounds** | Uniform box-bound constraints $lb \le x_i \le ub$ for all $i \in \{1,\dots,D\}$:<br>• **Sphere:** $[-100.0, 100.0]^{30}$<br>• **Rastrigin:** $[-5.12, 5.12]^{30}$<br>• **Rosenbrock:** $[-30.0, 30.0]^{30}$<br>In both algorithms, out-of-bounds candidate coordinates are clamped back to $[lb, ub]$ via `np.clip`; PSO additionally zeroes velocity components along dimensions that hit boundaries to prevent wall sticking. |
| **Dataset or benchmark** | **Standard Analytical Benchmark Suite** (Jamil & Yang, 2013; Mirjalili et al., 2014) implemented in `benchmark_functions.py` rather than static external tabular datasets. Initial candidate populations $\mathbf{P}_{\text{init}} \in \mathbb{R}^{30 \times 30}$ are synthetically generated per run using `numpy.random.default_rng(42 + r).uniform(lb, ub, size=(30, 30))` for $r \in \{0,\dots,29\}$. No external normalization or preprocessing is required; input validation (`_validate_vector`) enforces finite `float64` 1D arrays. |
| **Baseline / reference solution** | Exact analytical global optima are known for all three benchmarks:<br>• **Sphere:** $f_1(\mathbf{x}^*) = 0.0$ at $\mathbf{x}^* = (0, 0, \dots, 0)$<br>• **Rastrigin:** $f_2(\mathbf{x}^*) = 0.0$ at $\mathbf{x}^* = (0, 0, \dots, 0)$<br>• **Rosenbrock:** $f_3(\mathbf{x}^*) = 0.0$ at $\mathbf{x}^* = (1, 1, \dots, 1)$<br>The common Iteration-1 best fitness from the shared initial population serves as the paired starting baseline for convergence-reduction metrics. |
| **Assumptions and limitations** | • Single-objective, unconstrained except for symmetric box bounds $[lb, ub]^D$.<br>• Noise-free, deterministic function evaluations.<br>• Fixed budget of $D=30$, $N=30$, $T=500$ (results may shift under higher $T$ or adaptive variants).<br>• Sphere and Rastrigin have optima at the coordinate origin $\mathbf{0}$, whereas Rosenbrock's optimum lies off-origin at $\mathbf{1}$, exposing origin-bias effects in finite-budget runs. |

### Mathematical Symbol Definitions
- $D = 30$: Problem dimensionality (number of continuous decision variables).
- $\mathbf{x} = (x_1, \dots, x_D)^T \in \mathbb{R}^D$: Candidate solution vector; $x_i$ denotes its $i$-th component.
- $lb, ub \in \mathbb{R}$: Lower and upper scalar domain bounds applied identically across all $D$ dimensions.
- $f_1(\mathbf{x}), f_2(\mathbf{x}), f_3(\mathbf{x}) \in \mathbb{R}_{\ge 0}$: Scalar objective fitness values to be minimized for Sphere, Rastrigin, and Rosenbrock, respectively.
- $\mathbf{x}^*$: Known analytical global minimizer where $f_k(\mathbf{x}^*) = 0$.

---

## Chapter 4: SELECTED ALGORITHMS AND NATURAL INSPIRATION

| Aspect | Algorithm 1: Grey Wolf Optimizer (GWO) | Algorithm 2: Particle Swarm Optimization (PSO) |
| :--- | :--- | :--- |
| **Natural phenomenon / inspiration** | Social dominance hierarchy ($\alpha, \beta, \delta, \omega$) and cooperative pack hunting (tracking, encircling, harassing, attacking prey) of grey wolves (*Canis lupus*). | Collective foraging and flocking behavior of bird flocks and fish schools navigating toward food sources via social information sharing. |
| **Core principle** | Three highest-fitness solutions ($\alpha, \beta, \delta$) estimate the unknown prey (global optimum) location. Remaining $\omega$ wolves update positions toward the centroid of three stochastically encircled leader estimates while parameter $a$ decays linearly from $2$ to $0$ to transition from exploration ($|\mathbf{A}| \ge 1$) to exploitation ($|\mathbf{A}| < 1$). | Each particle retains momentum ($\mathbf{V}_i$), personal historical memory ($\mathbf{P}_{best,i}$), and swarm-wide social memory ($\mathbf{G}_{best}$). Velocity is updated as a weighted sum of inertia, cognitive pull, and social pull, with linearly decaying inertia weight $w(t)$ shifting search from global exploration to local refinement. |
| **Main steps / flow** | 1. Initialize $N$ wolf positions in $[lb, ub]^D$.<br>2. Evaluate all wolves; assign top 3 distinct solutions to $\alpha, \beta, \delta$.<br>3. For $t = 0 \dots T-1$: compute $a = 2 - t(2/T)$.<br>4. For each wolf $i$, compute encircling vectors $\mathbf{D}_k = |\mathbf{C}_k \odot \mathbf{X}_k - \mathbf{X}_i|$ and candidate positions $\mathbf{X}_{k,\text{cand}} = \mathbf{X}_k - \mathbf{A}_k \odot \mathbf{D}_k$ for $k \in \{\alpha, \beta, \delta\}$.<br>5. Set $\mathbf{X}_i(t+1) = \text{clip}((\mathbf{X}_{\alpha,\text{cand}} + \mathbf{X}_{\beta,\text{cand}} + \mathbf{X}_{\delta,\text{cand}})/3, lb, ub)$.<br>6. Re-evaluate pack and update $\alpha, \beta, \delta$; record $f(\mathbf{X}_\alpha)$. | 1. Initialize $N$ particle positions in $[lb, ub]^D$ and velocities $\mathbf{V}_i = \mathbf{0}$.<br>2. Evaluate particles; set $\mathbf{P}_{best,i} = \mathbf{X}_i$ and $\mathbf{G}_{best} = \arg\min \mathbf{P}_{best,i}$.<br>3. For $t = 0 \dots T-1$: compute $w(t) = w_{\max} - (w_{\max}-w_{\min})\frac{t}{T-1}$.<br>4. Update velocity $\mathbf{V}_i(t+1) = w(t)\mathbf{V}_i(t) + c_1\mathbf{r}_1 \odot (\mathbf{P}_{best,i} - \mathbf{X}_i) + c_2\mathbf{r}_2 \odot (\mathbf{G}_{best} - \mathbf{X}_i)$, clamp to $[-V_{\max}, V_{\max}]$.<br>5. Update $\mathbf{X}_i(t+1) = \text{clip}(\mathbf{X}_i(t)+\mathbf{V}_i(t+1), lb, ub)$ and zero boundary-violating velocity dims.<br>6. Evaluate $f(\mathbf{X}_i)$; update $\mathbf{P}_{best,i}$ and $\mathbf{G}_{best}$; record $f(\mathbf{G}_{best})$. |
| **Pseudocode or flowchart** | See Section 6.1 (Algorithm 1 Pseudocode & Code Excerpt). | See Section 6.2 (Algorithm 2 Pseudocode & Code Excerpt). |
| **Parameters and chosen values** | • Pack size $N = 30$<br>• Max iterations $T = 500$<br>• Control parameter $a$: linear decay $2.0 \to 0.0$<br>• Stochastic coefficients: $\mathbf{r}_{1,k}, \mathbf{r}_{2,k} \sim \mathcal{U}(0,1)^D$ | • Swarm size $N = 30$<br>• Max iterations $T = 500$<br>• Inertia weight $w$: linear decay $w_{\max}=0.9 \to w_{\min}=0.4$<br>• Acceleration constants: $c_1 = 2.0$, $c_2 = 2.0$<br>• Velocity clamp: $V_{\max} = 0.2(ub - lb)$ |
| **Stopping condition** | Fixed maximum iteration budget $T = 500$ (equivalent to $15{,}030$ function evaluations including initial population evaluation). | Fixed maximum iteration budget $T = 500$ (equivalent to $15{,}030$ function evaluations including initial population evaluation). |
| **Expected strengths / limitations** | **Strengths:** Minimal hyperparameter tuning (single schedule $a$); rapid contraction on unimodal and origin-centered functions.<br>**Limitations:** Higher RNG/vector cost per agent; risk of premature pack collapse around suboptimal local basins; slow progress along curved off-origin valleys. | **Strengths:** Fast per-iteration vector math; $\mathbf{P}_{best}$ memory preserves diversity across multimodal basins.<br>**Limitations:** Sensitive to $w$ and $V_{\max}$ tuning; slower late-stage micro-convergence within 500 iterations when $w_{\min}=0.4$. |

### Computational Emulation of Natural Phenomena
Rather than merely listing procedural steps, both algorithms translate biological mechanisms into explicit mathematical operators over $\mathbb{R}^D$:
- **GWO Computational Emulation:** Social dominance is encoded by sorting fitness into three elites ($\alpha, \beta, \delta$) while treating all agents symmetrically as followers during updates. Encircling prey is emulated via the distance vector $\mathbf{D}_k = |\mathbf{C}_k \odot \mathbf{X}_k - \mathbf{X}_i|$, where $\mathbf{C}_k = 2\mathbf{r}_{2,k} \in [0, 2]^D$ stochastically exaggerates or dampens prey coordinates to simulate environmental obstacles. Hunting and attacking are emulated by $\mathbf{A}_k = 2a\mathbf{r}_{1,k} - a \in [-a, a]^D$: when $a > 1$, $|\mathbf{A}_k|$ can exceed $1$, forcing wolves to diverge outward away from leaders (global search/tracking); as $a$ decays below $1$, $|\mathbf{A}_k| < 1$ contracts every step strictly inside the hyper-region around $(\alpha, \beta, \delta)$ (prey attack/local exploitation).
- **PSO Computational Emulation:** Flocking dynamics are emulated by treating each candidate as a Newtonian point mass with memory. Momentum $w(t)\mathbf{V}_i(t)$ prevents abrupt direction reversals, representing physical inertia during flight. The cognitive term $c_1 \mathbf{r}_1 \odot (\mathbf{P}_{best,i} - \mathbf{X}_i)$ models individual spatial memory of productive foraging patches, whereas the social term $c_2 \mathbf{r}_2 \odot (\mathbf{G}_{best} - \mathbf{X}_i)$ models visual/acoustic attraction toward the most successful flockmate. Linearly decaying $w(t)$ from $0.9$ to $0.4$ mimics a flock transitioning from wide-area aerial sweeping to localized feeding.

---

## Chapter 5: EXPERIMENTAL DESIGN AND SIMULATION SETUP

| Setting | Value / justification |
| :--- | :--- |
| **Programming language, platform, libraries** | **Python 3.13.17** with **NumPy 2.5.4** (vectorized arithmetic & `default_rng`), **SciPy 1.17.1** (`scipy.stats.wilcoxon`), **Pandas 3.0.1** (structured CSV persistence), and **Matplotlib 3.10.8** (`Agg` backend, 300-DPI PNG plotting). Pure NumPy implementation avoids third-party optimizer black boxes. |
| **Hardware / execution environment** | Local workstation running **Windows 11** (`Windows-11-10.0.26300-SP0`), **Intel64 x86_64 processor** (`Intel64 Family 6 Model 170 Stepping 4, GenuineIntel`), executed sequentially in single-process Python via `python main.py` with high-resolution `time.perf_counter()` wall-clock timing. |
| **Input instances and test cases** | Three continuous $D = 30$-dimensional analytical benchmarks (`BENCHMARKS` in `benchmark_functions.py`): **Sphere** ($[-100, 100]^{30}$), **Rastrigin** ($[-5.12, 5.12]^{30}$), and **Rosenbrock** ($[-30, 30]^{30}$). These span unimodal convex, highly multimodal, and coupled non-separable narrow-valley geometries. |
| **Population / swarm / candidate count** | $N = 30$ agents (wolves in GWO; particles in PSO). Chosen as a standard benchmark swarm size ($\ge 4$ required by GWO's hierarchy) balancing diversity against per-iteration cost. |
| **Iterations / evaluations / time budget** | $T = 500$ iterations per run. Each run performs $N + T \times N = 30 + 500 \times 30 = \mathbf{15{,}030}$ objective function evaluations. No artificial wall-clock cutoff is imposed so natural runtime differences can be measured accurately. |
| **Random seeds and number of independent runs** | **$30$ independent paired runs** per algorithm per benchmark ($180$ total runs: $3 \text{ functions} \times 2 \text{ algorithms} \times 30 \text{ runs}$). Base seed $= 42$; for run $r \in \{0,\dots,29\}$, `run_seed = 42 + r` generates the shared initial population (`init_rng`), while update RNG streams are seeded deterministically (`run_seed + 10_000` for GWO; `run_seed + 20_000` for PSO). |
| **Fairness controls for comparison** | 1. **Paired Initialization:** Both GWO and PSO receive an identical deep copy of `shared_init_pop` $\in \mathbb{R}^{30 \times 30}$ on every run $r$, eliminating initialization luck bias.<br>2. **Equal Budget:** Identical $D=30$, $N=30$, $T=500$, and $15{,}030$ objective evaluations.<br>3. **Shared Evaluator & Bounds:** Both call the exact same `spec.func` and enforce identical $[lb, ub]$ box bounds.<br>4. **Decoupled RNG Streams:** Offset seeds (`+10_000`, `+20_000`) keep stochastic perturbations independent yet reproducible. |
| **Metrics** | **Accuracy:** Best (min), Average (mean), Median, and Worst (max) final fitness.<br>**Variability:** Sample standard deviation (`ddof=1`) and Interquartile Range ($\text{IQR} = Q_{75} - Q_{25}$).<br>**Speed:** Mean/total execution time (s), iterations to $99\%$ and $99.9\%$ fitness reduction from Iteration 1, and mean convergence curve AUC.<br>**Success & Significance:** Success rate ($\% \le 10^{-2}$ and $\le 10^{-4}$); two-sided paired Wilcoxon signed-rank test ($\alpha = 0.05$). |

### Reproducibility & Summary Statistics Calculation
Any researcher can reproduce all CSV tables and PNG figures identically by running `python main.py` (or `from main import run_all; run_all()`) from the project directory. Across the $n = 30$ independent runs per `(Function, Algorithm)` pair:
- Central tendency is reported using both sample **mean** $\bar{f} = \frac{1}{n}\sum_{r=1}^{n} f_r^*$ and **median** (50th percentile), since skewed distributions on multimodal benchmarks make the median essential alongside the mean.
- Dispersion is reported using both **sample standard deviation** $s = \sqrt{\frac{1}{n-1}\sum_{r=1}^{n}(f_r^* - \bar{f})^2}$ (`ddof=1`) and **interquartile range** $\text{IQR} = Q_{75} - Q_{25}$.
- Iteration-wise convergence curves (`results/convergence_curves.csv`) store mean, std, median, $Q_{25}$, $Q_{75}$, min, and max across the 30 runs at each iteration $t \in \{1,\dots,500\}$.
- Statistical hypothesis testing uses `scipy.stats.wilcoxon(gwo_finals, pso_finals)` on the 30 paired final fitness values.

---

## Chapter 6: IMPLEMENTATION / SIMULATION

### 6.1 Algorithm 1 implementation (Grey Wolf Optimizer — `gwo.py`)
- **Implementation overview:** Implemented in `optimize_gwo()` inside [gwo.py](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/gwo.py). Accepts `obj_func`, `dim`, `lower_bound`, `upper_bound`, `pop_size`, `max_iter`, `seed`, and optional `initial_population`. Tracks `alpha_pos`/`alpha_score`, `beta_pos`/`beta_score`, and `delta_pos`/`delta_score` via sequential rank cascading on every evaluation pass and records `convergence_curve[iteration] = alpha_score`.
- **Key pseudocode or code excerpt:**
```python
# Excerpt from gwo.py (lines 124-170)
for iteration in range(max_iter):
    a = 2.0 - iteration * (2.0 / max_iter)
    for i in range(pop_size):
        # Alpha, Beta, Delta influences
        r1, r2 = rng.random(dim), rng.random(dim)
        x1 = alpha_pos - (2.0 * a * r1 - a) * np.abs(2.0 * r2 * alpha_pos - positions[i])
        r1, r2 = rng.random(dim), rng.random(dim)
        x2 = beta_pos  - (2.0 * a * r1 - a) * np.abs(2.0 * r2 * beta_pos  - positions[i])
        r1, r2 = rng.random(dim), rng.random(dim)
        x3 = delta_pos - (2.0 * a * r1 - a) * np.abs(2.0 * r2 * delta_pos - positions[i])

        positions[i] = np.clip((x1 + x2 + x3) / 3.0, lower_bound, upper_bound)

    for i in range(pop_size):
        fitness = float(obj_func(positions[i]))
        if fitness < alpha_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = alpha_score, alpha_pos.copy()
            alpha_score, alpha_pos = fitness, positions[i].copy()
        elif fitness < beta_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = fitness, positions[i].copy()
        elif fitness < delta_score:
            delta_score, delta_pos = fitness, positions[i].copy()
    convergence_curve[iteration] = alpha_score
```
- **Parameter choices and rationale:** Uses canonical Mirjalili et al. (2014) schedule $a(t) = 2 - t(2/T)$ with $N=30$ and $T=500$, ensuring zero extra tuning bias while balancing half-budget exploration ($a > 1$ for $t < 250$) and half-budget exploitation ($a < 1$ for $t \ge 250$).
- **Verification / correctness checks:** `_validate_gwo_params()` verifies callable `obj_func`, `dim >= 1`, `pop_size >= 4` (required for $\alpha, \beta, \delta, \omega$), `max_iter >= 1`, and `lower_bound < upper_bound`. `initial_population` shape `(pop_size, dim)` is checked and clipped to bounds; monotonic non-increasing `convergence_curve` is verified across all 90 GWO runs in `results/convergence_curves.csv`.

### 6.2 Algorithm 2 implementation (Particle Swarm Optimization — `pso.py`)
- **Implementation overview:** Implemented in `optimize_pso()` inside [pso.py](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/pso.py). Maintains `velocities` initialized to zeros, `pbest_pos`/`pbest_scores`, and `gbest_pos`/`gbest_score`. Uses linearly decreasing inertia weight $w(t)$, velocity clamping to $[-V_{\max}, V_{\max}]$, position clipping, and boundary velocity damping.
- **Key pseudocode or code excerpt:**
```python
# Excerpt from pso.py (lines 141-178)
for iteration in range(max_iter):
    w = w_max - (w_max - w_min) * (iteration / (max_iter - 1)) if max_iter > 1 else w_max
    for i in range(pop_size):
        r1, r2 = rng.random(dim), rng.random(dim)
        cognitive = c1 * r1 * (pbest_pos[i] - positions[i])
        social = c2 * r2 * (gbest_pos - positions[i])
        velocities[i] = np.clip(w * velocities[i] + cognitive + social, -v_max, v_max)

        positions[i] = positions[i] + velocities[i]
        below, above = positions[i] < lower_bound, positions[i] > upper_bound
        if np.any(below) or np.any(above):
            positions[i] = np.clip(positions[i], lower_bound, upper_bound)
            velocities[i][below | above] = 0.0

        fitness = float(obj_func(positions[i]))
        if fitness < pbest_scores[i]:
            pbest_scores[i] = fitness
            pbest_pos[i] = positions[i].copy()
            if fitness < gbest_score:
                gbest_score = fitness
                gbest_pos = positions[i].copy()
    convergence_curve[iteration] = gbest_score
```
- **Parameter choices and rationale:** Uses Shi & Eberhart (1998) canonical parameters $w_{\max} = 0.9 \to w_{\min} = 0.4$, $c_1 = c_2 = 2.0$, and $V_{\max} = 0.2(ub - lb)$ to prevent particle explosion while maintaining balanced cognitive/social attraction.
- **Verification / correctness checks:** `_validate_pso_params()` validates `0 <= w_min <= w_max`, `c1 >= 0`, `c2 >= 0`, `pop_size >= 1`, and domain bounds. Boundary damping (`velocities[i][below | above] = 0.0`) prevents boundary oscillation; `pbest`/`gbest` updates guarantee monotonic non-increasing `convergence_curve`.

### 6.3 Common evaluation procedure (`benchmark_functions.py`, `experiments.py`, `main.py`)
All experiments share a single pipeline orchestrated by `run_benchmark_experiments()` in [experiments.py](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/experiments.py) and invoked via [main.py](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/main.py):
- **Shared Objective Evaluator:** Both optimizers invoke `spec.func` (`sphere`, `rastrigin`, or `rosenbrock` in [benchmark_functions.py](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/benchmark_functions.py)), where `_validate_vector()` validates 1D shape, minimum dimension, and `np.isfinite()` values.
- **Constraint Handling:** Symmetric box bounds $[lb, ub]^{30}$ are passed from `BenchmarkSpec` and enforced identically on every position update.
- **Termination Logic:** Both loops terminate strictly after `max_iter = 500` iterations ($15{,}030$ objective evaluations per run), timed via `time.perf_counter()`.
- **Result Persistence:** Run-level outcomes are saved to `results/raw_runs_results.csv`, iteration-level trajectories to `results/convergence_curves.csv`, aggregated metrics and Wilcoxon tests to `results/summary_comparison.csv`, and 6 Matplotlib figures (300 DPI) to `results/plots/`.

---

## Chapter 7: RESULTS AND DATA VISUALIZATION

### 7.1 Run-Level and Summary Quantitative Results
All results below are reported across $30$ paired independent runs per benchmark ($D = 30$, $N = 30$, $T = 500$).

#### Table 7.1: Representative Run-by-Run and Summary Statistics (Best Fitness)

| Function | Run / instance | Algorithm 1 (GWO) result | Algorithm 2 (PSO) result | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Sphere** | Run 1 (seed 42) | $5.0691 \times 10^{-30}$ | $2.5480 \times 10^{-1}$ | GWO $0.3534\,\text{s}$ vs. PSO $0.2639\,\text{s}$; GWO $99\%$ red. at iter $23$ vs. $310$ |
| **Sphere** | Run 2 (seed 43) | $3.9518 \times 10^{-31}$ | $5.0976 \times 10^{-1}$ | GWO $0.3650\,\text{s}$ vs. PSO $0.2717\,\text{s}$; GWO $99\%$ red. at iter $21$ vs. $313$ |
| **Sphere** | Run 3 (seed 44) | $1.0666 \times 10^{-31}$ | $2.1059 \times 10^{-1}$ | GWO $0.3631\,\text{s}$ vs. PSO $0.2677\,\text{s}$; GWO $99\%$ red. at iter $20$ vs. $256$ |
| **Sphere** | ... (Runs 4–30) | $1.9378\times 10^{-32}\text{--}1.80\times 10^{-30}$ | $8.4511\times 10^{-2}\text{--}2.3195$ | All 30 GWO runs $< 10^{-4}$ ($100\%$ success); 0 PSO runs $\le 10^{-2}$ |
| **Sphere** | **Mean / median** | **$5.8088 \times 10^{-31}$ / $1.4713 \times 10^{-31}$** | $5.7585 \times 10^{-1}$ / $3.6151 \times 10^{-1}$ | Wilcoxon $p = 1.8626 \times 10^{-9}$ ($W = 0.0$) |
| **Sphere** | **Std. deviation / IQR** | **$1.0027 \times 10^{-30}$ / $7.2120 \times 10^{-31}$** | $5.4465 \times 10^{-1}$ / $4.3757 \times 10^{-1}$ | GWO exhibits near-zero variance across all 30 runs |
| **Rastrigin** | Run 1 (seed 42) | $9.9616$ | $59.7729$ | Both did not reach $99\%$ reduction; GWO $0.3922\,\text{s}$ vs. PSO $0.3062\,\text{s}$ |
| **Rastrigin** | Run 2 (seed 43) | $1.7053 \times 10^{-13}$ | $27.3593$ | GWO solved to near-zero (iter 115 for $99\%$ red.) |
| **Rastrigin** | Run 3 (seed 44) | $5.6843 \times 10^{-14}$ | $52.6493$ | GWO best overall run across 30 trials |
| **Rastrigin** | ... (Runs 4–30) | $5.6843\times 10^{-14}\text{--}111.4703$ | $31.66\text{--}74.9473$ | GWO achieved $20\%$ success ($\le 10^{-4}$); Run 4 collapsed to $111.47$ |
| **Rastrigin** | **Mean / median** | **$12.9406$ / $7.9131$** | $49.3429$ / $51.4840$ | Wilcoxon $p = 1.6838 \times 10^{-6}$ ($W = 25.0$) |
| **Rastrigin** | **Std. deviation / IQR** | $20.5737$ / **$6.7351$** | **$12.5169$** / $19.338$ | PSO has lower std dev, while GWO has tighter IQR and lower median |
| **Rosenbrock** | Run 1 (seed 42) | $27.1115$ | $74.2036$ | PSO's best run ($74.20$); GWO reached $99\%$ red. at iter $13$ |
| **Rosenbrock** | Run 2 (seed 43) | $26.2283$ | $184.0069$ | GWO $0.4263\,\text{s}$ vs. PSO $0.3386\,\text{s}$ |
| **Rosenbrock** | Run 3 (seed 44) | $28.7384$ | $184.1934$ | GWO worst run ($28.74$); still far below PSO |
| **Rosenbrock** | ... (Runs 4–30) | $25.9881\text{--}28.60$ | $85.0\text{--}728.9359$ | Neither reached $10^{-2}$; GWO plateaued tightly around $26\text{--}28$ |
| **Rosenbrock** | **Mean / median** | **$26.9549$ / $27.1080$** | $233.8444$ / $185.7630$ | Wilcoxon $p = 1.8626 \times 10^{-9}$ ($W = 0.0$) |
| **Rosenbrock** | **Std. deviation / IQR** | **$0.6142$ / $0.7953$** | $148.0352$ / $176.93$ | GWO displays $241\times$ lower standard deviation than PSO |

#### Table 7.2: Complete Summary Comparison Across All Metrics (`results/summary_comparison.csv`)

| Function | Algorithm | Best | Mean | Median | Worst | Std Dev | IQR | Mean Time (s) | Iter (99% Red.) | Iter (99.9% Red.) | Mean AUC | Success ($\le 10^{-2}$) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sphere** | **GWO** | **$1.94\times 10^{-32}$** | **$5.81\times 10^{-31}$** | **$1.47\times 10^{-31}$** | **$5.07\times 10^{-30}$** | **$1.00\times 10^{-30}$** | **$7.21\times 10^{-31}$** | $0.3629$ | **$20.50$** | **$29.13$** | **$492.77$** | **$100.0\%$** | $1.86\times 10^{-9}$ |
| **Sphere** | **PSO** | $8.45\times 10^{-2}$ | $5.76\times 10^{-1}$ | $3.62\times 10^{-1}$ | $2.32\times 10^{0}$ | $5.45\times 10^{-1}$ | $4.38\times 10^{-1}$ | **$0.2715$** | $302.90$ | $394.83$ | $1765.23$ | $0.0\%$ | $1.86\times 10^{-9}$ |
| **Rastrigin** | **GWO** | **$5.68\times 10^{-14}$** | **$1.29\times 10^{1}$** | **$7.91\times 10^{0}$** | $1.11\times 10^{2}$ | $2.06\times 10^{1}$ | **$6.74\times 10^{0}$** | $0.4039$ | **$422.43$** | **$427.67$** | **$50.36$** | **$20.0\%$** | $1.68\times 10^{-6}$ |
| **Rastrigin** | **PSO** | $2.74\times 10^{1}$ | $4.93\times 10^{1}$ | $5.15\times 10^{1}$ | **$7.49\times 10^{1}$** | **$1.25\times 10^{1}$** | $1.93\times 10^{1}$ | **$0.3156$** | $500.00$ | $500.00$ | $155.59$ | $0.0\%$ | $1.68\times 10^{-6}$ |
| **Rosenbrock** | **GWO** | **$2.60\times 10^{1}$** | **$2.70\times 10^{1}$** | **$2.71\times 10^{1}$** | **$2.87\times 10^{1}$** | **$6.14\times 10^{-1}$** | **$7.95\times 10^{-1}$** | $0.4172$ | **$13.50$** | **$18.97$** | $1{,}177{,}780.44$ | $0.0\%$ | $1.86\times 10^{-9}$ |
| **Rosenbrock** | **PSO** | $7.42\times 10^{1}$ | $2.34\times 10^{2}$ | $1.86\times 10^{2}$ | $7.29\times 10^{2}$ | $1.48\times 10^{2}$ | $1.77\times 10^{2}$ | **$0.3297$** | $153.60$ | $277.13$ | **$797{,}900.65$** | $0.0\%$ | $1.86\times 10^{-9}$ |

### 7.2 Required Visualizations and Interpretations

- **Figure 1: Convergence Curves (Best-so-far Fitness vs. Iteration, Mean ± IQR Shading, Log Scale)**
  ![Sphere Convergence Curve](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/results/plots/convergence_sphere.png)
  *Figure 1a — Sphere Function:* GWO descends log-linearly throughout all 500 iterations to $5.81 \times 10^{-31}$ with an ultra-narrow IQR band, whereas PSO flattens near $0.58$ due to lingering $w \ge 0.4$ velocity momentum.

  ![Rastrigin Convergence Curve](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/results/plots/convergence_rastrigin.png)
  *Figure 1b — Rastrigin Function:* GWO plunges sharply during iterations $1\text{--}150$ and continues refining toward $12.94$ mean fitness ($7.91$ median), while PSO plateaus above $49$ after iteration $\sim 200$.

  ![Rosenbrock Convergence Curve](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/results/plots/convergence_rosenbrock.png)
  *Figure 1c — Rosenbrock Function:* GWO drops rapidly into the parabolic valley by iteration $\sim 60$ and plateaus tightly near $26.95$ (causing higher early-iteration mean AUC of $1.18\times 10^6$ before overtaking PSO around iteration $10$); PSO descends more gradually and ends at $233.84$.

- **Figure 2: Final-Result Comparison and Variability Plots**
  ![Average Fitness Comparison](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/results/plots/average_fitness_comparison.png)
  *Figure 2a — Average Final Fitness (Log Scale):* Visually confirms GWO's orders-of-magnitude accuracy advantage on Sphere ($30$ orders) and substantial leads on Rastrigin ($3.81\times$) and Rosenbrock ($8.68\times$).

  ![Fitness Distribution Box Plots](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/results/plots/fitness_boxplots.png)
  *Figure 2b — Multi-Panel Box Plots (30 Independent Runs):* Highlights GWO's extreme consistency on Sphere and Rosenbrock alongside its single high outlier ($111.47$) on Rastrigin, contrasted against PSO's narrower spread on Rastrigin ($\sigma = 12.52$) and wide spread on Rosenbrock ($\sigma = 148.04$).

- **Figure 3: Computational-Cost Comparison (Wall-Clock Execution Time)**
  ![Execution Time Comparison](file:///c:/Users/shiva/OneDrive/sem%205/sem%205%20AAT/NIC%20AAT%202/results/plots/execution_time_comparison.png)
  *Figure 3 — Mean Execution Time per Run (± Std Dev):* PSO consistently runs $21.0\%\text{--}25.2\%$ faster than GWO ($0.2715\,\text{s}$ vs. $0.3629\,\text{s}$ on Sphere; $0.3156\,\text{s}$ vs. $0.4039\,\text{s}$ on Rastrigin; $0.3297\,\text{s}$ vs. $0.4172\,\text{s}$ on Rosenbrock) under identical $15{,}030$ function evaluations.

### Main Observations
The experimental evidence directly answers the research question with clear nuance: GWO decisively wins on solution accuracy and convergence speed across all three 30D landscapes (all Wilcoxon $p < 10^{-5}$), achieving $100\%$ success on Sphere and $20\%$ on Rastrigin. However, PSO is consistently faster in wall-clock runtime ($\sim 22\%\text{--}25\%$ less overhead) and avoids GWO's worst-case outlier collapse on multimodal Rastrigin ($\text{worst}=74.95$ vs. $111.47$). On coupled 30D Rosenbrock, both canonical algorithms fail the $10^{-2}$ threshold within 500 iterations.

---

## Chapter 8: COMPARATIVE ANALYSIS AND JUSTIFICATION

| Comparison criterion | Algorithm 1 (GWO) | Algorithm 2 (PSO) | Evidence-based interpretation |
| :--- | :--- | :--- | :--- |
| **Solution quality / objective value** | Mean: $5.81\times 10^{-31}$ (Sphere), $12.94$ (Rastrigin), $26.95$ (Rosenbrock) | Mean: $5.76\times 10^{-1}$ (Sphere), $49.34$ (Rastrigin), $233.84$ (Rosenbrock) | GWO achieves statistically significant lower final fitness on all 3 benchmarks ($p = 1.86\times 10^{-9}$ Sphere/Rosenbrock; $p = 1.68\times 10^{-6}$ Rastrigin) because hierarchical contraction around $(\alpha, \beta, \delta)$ focuses late-stage search tightly. |
| **Convergence behavior** | $99\%$ reduction in $20.50$ (Sphere), $422.43$ (Rastrigin), $13.50$ (Rosenbrock) iters | $99\%$ reduction in $302.90$ (Sphere), $500.00$ (Rastrigin), $153.60$ (Rosenbrock) iters | GWO enters high-fitness basins $11\text{--}15\times$ faster in iteration count. On Rosenbrock, PSO starts lower at Iter 1 due to immediate `gbest` pull, but GWO overtakes by Iter 10 before plateauing near $27$. |
| **Runtime / computational effort** | $0.3629\,\text{s}$ (Sphere), $0.4039\,\text{s}$ (Rastrigin), $0.4172\,\text{s}$ (Rosenbrock) | $0.2715\,\text{s}$ (Sphere), $0.3156\,\text{s}$ (Rastrigin), $0.3297\,\text{s}$ (Rosenbrock) | Both share $\mathcal{O}(T \cdot N \cdot D)$ complexity and $15{,}030$ evaluations, but PSO is $21.0\%\text{--}25.2\%$ faster because it draws $2$ random vectors per agent vs. $6$ in GWO and omits 3-leader arithmetic averaging. |
| **Stability across runs** | $\sigma = 1.00\times 10^{-30}$ (Sphere), $20.57$ (Rastrigin), $0.614$ (Rosenbrock) | $\sigma = 0.545$ (Sphere), $12.52$ (Rastrigin), $148.04$ (Rosenbrock) | Stability is landscape-dependent: GWO is overwhelmingly tighter on Sphere and Rosenbrock, whereas PSO has lower standard deviation on Rastrigin because $\mathbf{P}_{best}$ prevents premature pack collapse ($111.47$ worst outlier in GWO). |
| **Constraint satisfaction / success rate** | $100\%$ (Sphere), $20\%$ (Rastrigin), $0\%$ (Rosenbrock) at $\le 10^{-2}$ & $\le 10^{-4}$ | $0\%$ on all three functions at $\le 10^{-2}$ & $\le 10^{-4}$ | Both strictly satisfy box bounds via clipping. Only GWO attains target tolerances within 500 iterations on 30D Sphere and Rastrigin; both stall on Rosenbrock's curved ridge. |
| **Implementation complexity / parameter sensitivity** | Low tuning burden (only $a: 2\to 0$); moderate update logic (3 leader branches) | Moderate tuning ($w_{\max}, w_{\min}, c_1, c_2, V_{\max}$); simpler per-agent update | GWO requires virtually no problem-specific hyperparameter tuning, whereas canonical PSO's fixed $w_{\min}=0.4$ retains too much momentum for 500-iteration micro-convergence at 30D. |

### Overall Conclusion
**Grey Wolf Optimizer (GWO)** is the better-suited algorithm overall for 30-dimensional continuous optimization under a tight 500-iteration budget, backed by Wilcoxon $p < 10^{-5}$ across all three benchmarks, $30$-order better accuracy on Sphere, and $100\%$ vs. $0\%$ success on Sphere. However, the outcome is **metric- and landscape-dependent**: **PSO** is preferable when strict wall-clock speed is prioritized ($21\%\text{--}25\%$ faster per run) or when avoiding extreme worst-case collapse on rugged multimodal grids like Rastrigin. Neither canonical optimizer should be deployed unassisted on strongly coupled narrow valleys (Rosenbrock) at 30D within 500 iterations.

### Limitations and Threats to Validity
1. **Budget & Dimensionality Scope:** Experiments are fixed at $D=30$, $N=30$, and $T=500$; PSO may close the accuracy gap at $T=2000+$.
2. **Origin Symmetry Bias:** Sphere and Rastrigin have global optima at $\mathbf{0}$, which theoretically benefits GWO's arithmetic leader averaging as $a \to 0$; shifted benchmarks (e.g., CEC shifted functions) should be tested to isolate origin bias.
3. **Canonical Parameterization:** Only standard linearly decaying PSO ($w \in [0.9, 0.4]$) and basic GWO were evaluated, excluding tuned constriction-factor PSO or adaptive GWO variants.
4. **Wall-Clock Timing Sensitivity:** `time.perf_counter()` captures single-machine Python/OS scheduling effects alongside algorithmic FLOPs, though 30-run standard deviations were small ($\le 0.0083\,\text{s}$).

### Possible Improvements / Future Work
- Test higher iteration budgets ($T = 1000\text{--}2000$) and shifted/rotated CEC benchmark suites to remove origin symmetry bias.
- Compare constriction-factor PSO (Clerc & Kennedy, 2002) and nonlinear $a$-decay GWO (Mittal et al., 2016).
- Design a **Hybrid GWO–PSO** optimizer combining GWO's rapid hierarchical descent with PSO's velocity memory and $\mathbf{P}_{best}$ diversity to traverse Rosenbrock's curved valley.

---

## Chapter 9: CONCLUSION

This project presented a controlled, reproducible comparison of Grey Wolf Optimizer (GWO) and Particle Swarm Optimization (PSO) on 30-dimensional Sphere, Rastrigin, and Rosenbrock minimization problems. Both algorithms were implemented from scratch in Python and NumPy and evaluated across $30$ paired independent runs with shared initial populations, identical box bounds, and equal budgets of $15{,}030$ function evaluations per run. Quantitative findings show that GWO achieved statistically significant higher accuracy on all three benchmarks (Wilcoxon $p < 10^{-5}$), attaining mean fitnesses of $5.8088 \times 10^{-31}$ on Sphere ($100\%$ success), $12.9406$ on Rastrigin ($20\%$ success), and $26.9549$ on Rosenbrock, whereas PSO achieved $5.7585 \times 10^{-1}$, $49.3429$, and $233.8444$ respectively. Conversely, PSO ran $21.0\%\text{--}25.2\%$ faster in wall-clock execution time and demonstrated lower fitness standard deviation on Rastrigin ($12.5169$ vs. $20.5737$). Overall, GWO is the preferred optimizer for solution accuracy and convergence speed under tight iteration budgets. Crucially, studying both algorithms revealed that translating natural phenomena into computation introduces structural inductive biases—hierarchical averaging accelerates contraction toward symmetric optima but risks premature collapse or valley stagnation, whereas velocity-memory flocking preserves exploration diversity at the cost of slower fine-grained convergence.

---

## Chapter 10: TEAM PLAN AND CONTRIBUTION

| Task / milestone | Planned date | Actual date | Member(s) responsible | Status / evidence |
| :--- | :--- | :--- | :--- | :--- |
| Problem selection and literature review | `[DD-MM-YYYY]` | `[DD-MM-YYYY]` | SHIVA KALYAN G, SHRAVAN SHREEVATHSA, SUMUKH CHAVAN | Completed — Defined 30D Sphere, Rastrigin, Rosenbrock & literature references |
| Algorithm 1 implementation (GWO) | `[DD-MM-YYYY]` | `[DD-MM-YYYY]` | SHIVA KALYAN G | Completed — `gwo.py` (`optimize_gwo`, `_validate_gwo_params`) |
| Algorithm 2 implementation (PSO) | `[DD-MM-YYYY]` | `[DD-MM-YYYY]` | SHRAVAN SHREEVATHSA | Completed — `pso.py` (`optimize_pso`, `_validate_pso_params`) |
| Simulation and repeated runs | `[DD-MM-YYYY]` | `[DD-MM-YYYY]` | SUMUKH CHAVAN | Completed — `experiments.py`, `main.py`, 180 paired runs in `results/*.csv` |
| Visualization and analysis | `[DD-MM-YYYY]` | `[DD-MM-YYYY]` | SHRAVAN SHREEVATHSA, SUMUKH CHAVAN | Completed — `visualization.py`, 6 plots in `results/plots/*.png`, Wilcoxon tests |
| Report and presentation | `[DD-MM-YYYY]` | `[DD-MM-YYYY]` | SHIVA KALYAN G, SHRAVAN SHREEVATHSA, SUMUKH CHAVAN | Completed — `AAT_Report.md`, `AAT_Report_GWO_vs_PSO.docx`, `GWO_vs_PSO_Presentation.pptx` |

*(Update the `[DD-MM-YYYY]` planned/actual dates and adjust per-milestone member names if your team split tasks differently.)*

---

## Chapter 11: LEARNING OUTCOMES AND SDG MAPPED

### Mapped Sustainable Development Goals (SDGs)
1. **SDG 9 — Industry, Innovation, and Infrastructure:** Developing efficient, open-source, derivative-free metaheuristic solvers supports resilient engineering design, resource-efficient infrastructure planning, and industrial process optimization.
2. **SDG 7 — Affordable and Clean Energy:** Fast, accurate swarm optimizers such as GWO and PSO are directly applicable to renewable energy microgrid dispatch, wind-turbine layout optimization, and power-system load balancing, reducing wasted energy and computational power.

### Program Outcomes (PO) Mapping

| PO | Relevant evidence in this AAT (section / figure / activity) | Contribution / justification |
| :--- | :--- | :--- |
| **PO1 – Engineering Knowledge** | Chapters 3, 4, 6; Equations for Sphere, Rastrigin, Rosenbrock, GWO & PSO | Applied linear algebra, vector calculus concepts, and stochastic swarm mathematics to model and implement two metaheuristics from first principles. |
| **PO2 – Problem Analysis** | Chapters 1, 2, 3, 8; Table 7.2 | Formulated continuous 30D optimization problems, identified non-separability and multimodality bottlenecks, and analyzed structural stagnation causes. |
| **PO3 – Design/Development of Solutions** | Chapter 6 (`benchmark_functions.py`, `gwo.py`, `pso.py`, `experiments.py`) | Designed modular, validated, reusable Python/NumPy optimization modules with boundary handling and paired-seed experimental controls. |
| **PO4 – Conduct Investigations of Complex Problems** | Chapters 5, 7, 8; Figures 1a–3; Wilcoxon tests | Designed a 180-run paired experimental protocol, computed mean/median/IQR/AUC metrics, and validated significance via non-parametric Wilcoxon tests. |
| **PO5 – Engineering Tool Usage** | Chapter 5 & 6 (`Python 3.13`, `NumPy`, `SciPy`, `Pandas`, `Matplotlib`) | Leveraged scientific Python tools and `Agg` 300-DPI plotting while recognizing tool limits (e.g., `time.perf_counter()` OS noise, finite-budget constraints). |
| **PO6 – The Engineer and The World** | Chapters 1, 11, 12 | Assessed real-world applicability of swarm optimization in engineering, energy dispatch, and sustainable compute efficiency. |
| **PO7 – Ethics** | Chapters 5, 12, 13 | Ensured honest reporting (including failures on 30D Rosenbrock and Rastrigin outliers), full reproducibility via fixed seeds, and proper academic citations. |
| **PO8 – Individual and Collaborative Teamwork** | Chapter 10 (Team Plan & Contribution Table) | Divided implementation, benchmarking, visualization, and documentation tasks clearly across team milestones. |
| **PO9 – Communication** | Entire Report, Chapter 7 visualizations, `GWO_vs_PSO_Presentation.pptx` | Presented mathematical formulations, tables, publication-grade plots, and comparative conclusions clearly in standard academic format. |
| **PO10 – Project Management and Finance** | Chapter 10; fixed compute-budget design (Chapter 5) | Planned milestone timelines and constrained simulations to an efficient $15{,}030$-evaluation budget executable on standard student hardware at zero cloud cost. |
| **PO11 – Life-Long Learning** | Chapters 4, 8, 9 (Future Work & Hybridization) | Independently explored modern nature-inspired literature (Mirjalili et al., 2014; Mittal et al., 2016) and identified advanced variants (constriction PSO, hybrid GWO-PSO). |

---

## Chapter 12: ETHICS, SUSTAINABILITY, AND REAL-WORLD RELEVANCE

- **Data licensing, privacy, attribution, and reproducibility:** This project uses purely mathematical, analytically defined benchmark functions (Sphere, Rastrigin, Rosenbrock) and synthetic pseudo-random initializations (`np.random.default_rng`), requiring no human, personal, or proprietary third-party datasets—eliminating privacy or data-licensing risks. All original algorithms and theoretical concepts are properly attributed to Kennedy & Eberhart (1995), Shi & Eberhart (1998), and Mirjalili et al. (2014). Complete reproducibility is guaranteed through deterministic seed offsets (`42 + r`), modular open source code, and persisted raw CSV logs (`results/raw_runs_results.csv`), with all failures (e.g., 0% success on 30D Rosenbrock) reported transparently without cherry-picking.
- **Potential social, environmental, economic, safety, or sustainability implications of the application:** Reliable metaheuristic optimizers improve economic efficiency in logistics routing, manufacturing scheduling, and ML model tuning while lowering computational energy waste (Green AI) when faster or higher-accuracy algorithms reach target solutions in fewer evaluations. Conversely, deploying stochastic optimizers in safety-critical domains (e.g., aerospace control, medical dosing, power grids) without verifying worst-case behavior—such as GWO's $111.47$ worst-case collapse on Rastrigin or both algorithms' stagnation on coupled Rosenbrock—poses reliability and safety risks. Multi-run validation and strict constraint checking are therefore essential before real-world deployment.
- **Relevant SDG(s), if applicable, with a reasoned justification:**
  1. **SDG 9 (Industry, Innovation, and Infrastructure):** Directly supported by advancing reproducible, open-source optimization software for complex engineering design, automated manufacturing, and resilient infrastructure systems.
  2. **SDG 7 (Affordable and Clean Energy):** Directly supported because swarm optimizers (GWO and PSO) are widely used in renewable energy forecasting, smart-grid economic load dispatch, and minimizing wasteful energy consumption in compute-intensive engineering workflows.

---

## Chapter 13: REFERENCES

1. Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *Proceedings of ICNN'95 - International Conference on Neural Networks*, Vol. 4, pp. 1942–1948. IEEE.
2. Shi, Y., & Eberhart, R. (1998). A modified particle swarm optimizer. *1998 IEEE International Conference on Evolutionary Computation Proceedings*, pp. 69–73. IEEE.
3. Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey Wolf Optimizer. *Advances in Engineering Software*, 69, 46–61. Elsevier.
4. Clerc, M., & Kennedy, J. (2002). The particle swarm - explosion, stability, and convergence in a multidimensional complex space. *IEEE Transactions on Evolutionary Computation*, 6(1), 58–73.
5. Poli, R., Kennedy, J., & Blackwell, T. (2007). Particle swarm optimization: An overview. *Swarm Intelligence*, 1(1), 33–57. Springer.
6. Muro, C., Escobedo, R., Spector, L., & Coppinger, R. P. (2011). Wolf-pack (*Canis lupus*) hunting strategies emerge from simple rules in computational simulations. *Behavioural Processes*, 88(3), 192–197.
7. Jamil, M., & Yang, X. S. (2013). A literature survey of benchmark functions for global optimisation problems. *International Journal of Mathematical Modelling and Numerical Optimisation*, 4(2), 150–194.
8. Mittal, N., Singh, U., & Sohi, B. S. (2016). Modified grey wolf optimizer for global engineering optimization. *Applied Computational Intelligence and Soft Computing*, 2016, Article 7950348.
9. Derrac, J., García, S., Molina, D., & Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. *Swarm and Evolutionary Computation*, 1(1), 3–18.
