# Conformal Branch-and-Verify Mathematical Study & Simulation (2026-12-28)

**Author:** Helper 4 (Independent Verification & Math Audit)  
**Code & Data:** [sim_conformal.py](file:///D:/Projects/branchrt/research/conformal_branch_verify/sim_conformal.py) · [test_conformal.py](file:///D:/Projects/branchrt/research/conformal_branch_verify/test_conformal.py) · [conformal_results.json](file:///D:/Projects/branchrt/research/conformal_branch_verify/conformal_results.json)  
**Reproducibility:** Python `3.13.16`, NumPy `2.5.4`, SciPy `1.18.1`, CPU-only, seed `20261228`, runtime `41.598 s`, `alpha = 0.05`, `eta = 1e-6`, **`pytest`: 8/8 PASS (`0.48 s`)**.

---

## 1. Executive Summary & Practical Recommendations for BranchRT Gate 2B

1. **Candidate-level marginal calibration is invalid for population-level top-$K$ guarantees.** Even with exact marginal coverage `0.945–0.964`, joint population coverage collapses to `0.000–0.048` at $\rho = 0$ and remains only `0.095–0.560` at $\rho = 0.7$ across $B \in \{64, 256, 1024, 4096\}$.
2. **Population-level max-score calibration achieves finite-sample joint coverage $\ge 1 - \alpha$ regardless of within-population correlation $\rho$.** Across all 64 grid cells ($B, K, \rho$), empirical joint coverage averaged **`0.9536`** (range `0.9333–0.9700`, Monte Carlo fluctuation around `0.95` with $n_{\text{cal}}=400, n_{\text{test}}=600$).
3. **Proof verdict on $S_{\text{verify}}^{(K)}$ vs $\mathcal{P}_K$:**
   - **Both** $\mathcal{P}_K = \{i : U_i \ge \tau_K\}$ and $S_{\text{verify}}^{(K)} = \{i : U_i \ge \tau_K \land L_i \le \upsilon_{K+1}\}$ achieve **exact top-$K$ SET recovery (0 missed swaps, always)** whenever joint coverage holds — **provided non-strict inequalities ($\ge, \le$) are used** (strict `U_i > tau_K` fails on ties!).
   - **Crucial catch:** $S_{\text{verify}}^{(K)}$ **does NOT guarantee exact top-1 ordering inside $C_{\text{in}}^{(K)}$ for $K > 1$!** Across 2,000 oracle-coverage trials (`B=128, K=10`), $S_{\text{verify}}^{(10)}$ missed **`0/2000` top-$K$ sets**, yet selected the **wrong top-1 action in `194/2000` (`9.7%`)** trials!
   - **Fix:** Use **$S_{\text{verify}}^{(1+K)} = S_{\text{verify}}^{(1)} \cup S_{\text{verify}}^{(K)}$** whenever the executed action is argmax (top-1) while elite propagation uses top-$K$: **`0/2000` top-$K$ misses AND `0/2000` top-1 mismatches**, adding only `+1.15%` extra verifications (`0.2451 → 0.2566`, still below $\mathcal{P}_K = 0.2601$).
4. **Heavy tails, CEM shift, and Optimizer's Curse impose hard real-world limits:**
   - Exchangeable heavy tails (Student-$t$, $\nu=3$) preserve coverage (`0.950`), **but blow up $\hat{q}_{\text{max}}$ (`3.40 → 7.12`, or `9.34` with heteroskedastic mis-scaling)**, inflating verification fraction `11.2% → 28.4% (41.0%)`.
   - Static iteration-0 calibration **breaks catastrophically under adaptive CEM variance collapse** (`0.951 → 0.331 → 0.000` joint coverage, and `95.6%` decision error under OOD drift!). Per-iteration recalibration restores validity (`0.924–0.960`, `0.0%` error), but verification fraction climbs to **`75%–100%`** once the elite reward spread shrinks below the surrogate noise floor.
   - **Optimizer's Curse:** When latent world-model error $\sigma_{\text{model}} = 0.50$, **even an oracle BF16 selector ($\arg\max J^{\text{ref}}$) suffers `+0.509` to `+0.539` optimism bias and `0.240–0.242` true regret vs $\max J^*$**. Do NOT spend GPU budget chasing tiny BF16-vs-quantized differences when $\sigma_{\text{approx}} \ll \sigma_{\text{model}}$!

---

## 2. Formal Definitions & Proofs

For a planning problem $j$ with $B$ candidates $i \in \mathcal{B}_j = \{1,\dots,B\}$, let $\hat{J}_{ji}$ be the fast approximate score, $u_{ji} > 0$ the uncertainty proxy ($\eta = 10^{-6}$), $J_{ji}^{\text{ref}}$ the BF16 reference score, and $r_{ji} = |J_{ji}^{\text{ref}} - \hat{J}_{ji}| / (u_{ji} + \eta)$.

### 2.1 Calibration Strategies ($\alpha = 0.05$)

1. **Candidate-level marginal calibration:** Pool all $M = n_{\text{cal}} B$ scores and set $\hat{q}_{\text{marg}} = r_{(\lceil (M+1)(1-\alpha) \rceil)}$. Guarantees marginal coverage $\mathbb{P}(J_i^{\text{ref}} \in C_i) \ge 1 - \alpha$ for a randomly drawn candidate, **not** jointly over all $B$ candidates. Under independence, joint coverage is $(1-\alpha)^B$ ($B=64 \to 0.0375$, $B=256 \to 1.98 \times 10^{-6}$, $B=1024 \to 1.54 \times 10^{-23}$). By linearity of expectation, expected uncovered candidates is $\alpha B$ regardless of correlation $\rho$.
2. **Population-level max-score calibration:** Define $S_j = \max_{i \in \mathcal{B}_j} r_{ji}$ for each complete calibration population $j = 1,\dots,n_{\text{cal}}$, and set
   $$\hat{q}_{\text{max}} = S_{(\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil)}, \qquad S_{(n_{\text{cal}}+1)} := +\infty.$$
   **Theorem 1 (Finite-sample joint validity).** If whole populations $(\mathcal{B}_1, \dots, \mathcal{B}_{n_{\text{cal}}}, \mathcal{B}_{\text{test}})$ are **exchangeable** (arbitrary dependence *within* $\mathcal{B}_j$ is permitted!), then for $L_i = \hat{J}_i - \hat{q}_{\text{max}}(u_i + \eta)$ and $U_i = \hat{J}_i + \hat{q}_{\text{max}}(u_i + \eta)$,
   $$\mathbb{P}\!\left(\mathcal{E}\right) := \mathbb{P}\!\left(\forall i \in \mathcal{B}_{\text{test}}:\; L_i \le J_i^{\text{ref}} \le U_i\right) = \mathbb{P}(S_{\text{test}} \le \hat{q}_{\text{max}}) \ge 1 - \alpha.$$
   *(Exchangeability caveat: adaptive multi-iteration CEM breaks exchangeability across iterations — see Experiment 3!)*

### 2.2 Selective Verification Partition & Exactness Proof

Let $\tau_K = L_{(K)}$ ($K$-th largest $L_i$) and $\upsilon_{K+1} = U_{(K+1)}$ ($(K+1)$-th largest $U_i$, with $\upsilon_{B+1} := -\infty$). Define:
$$C_{\text{in}}^{(K)} = \{i : L_i > \upsilon_{K+1}\}, \qquad C_{\text{out}}^{(K)} = \{i : U_i < \tau_K\}, \qquad S_{\text{verify}}^{(K)} = \{i : U_i \ge \tau_K \land L_i \le \upsilon_{K+1}\}, \qquad \mathcal{P}_K = \{i : U_i \ge \tau_K\}.$$

**Theorem 2 (Exact Top-$K$ Set Recovery under $\mathcal{E}$).** Assume $\mathcal{E}$ holds ($L_i \le J_i^{\text{ref}} \le U_i$ for all $i$). Let $T_K^*$ be the true top-$K$ set (with deterministic lowest-index tie-breaking). Then:
1. **No overlap & exact partition:** $C_{\text{in}}^{(K)} \cap C_{\text{out}}^{(K)} = \emptyset$. *Proof:* Suppose $L_i > \upsilon_{K+1}$ and $U_i < \tau_K$. At least $K$ indices $m$ satisfy $U_m \ge L_m \ge \tau_K > U_i$. Thus $i$ ranks strictly below at least $K$ elements in $U$, so $\upsilon_{K+1} = U_{(K+1)} \ge U_i \ge L_i > \upsilon_{K+1}$ — contradiction. Hence $\mathcal{P}_K = C_{\text{in}}^{(K)} \sqcup S_{\text{verify}}^{(K)}$ and $\{1,\dots,B\} = C_{\text{in}}^{(K)} \sqcup S_{\text{verify}}^{(K)} \sqcup C_{\text{out}}^{(K)}$.
2. **$C_{\text{out}}^{(K)} \cap T_K^* = \emptyset$ (so $T_K^* \subseteq \mathcal{P}_K$):** At least $K$ indices satisfy $J_m^{\text{ref}} \ge L_m \ge \tau_K$, so $J_{(K)}^{\text{ref}} \ge \tau_K$. Every $i \in C_{\text{out}}^{(K)}$ satisfies $J_i^{\text{ref}} \le U_i < \tau_K \le J_{(K)}^{\text{ref}}$, so $i$ cannot enter $T_K^*$.
3. **$C_{\text{in}}^{(K)} \subseteq T_K^*$ (so $|C_{\text{in}}^{(K)}| \le K$):** At least $B - K$ indices satisfy $J_m^{\text{ref}} \le U_m \le \upsilon_{K+1}$, so $J_{(K+1)}^{\text{ref}} \le \upsilon_{K+1}$. Every $i \in C_{\text{in}}^{(K)}$ satisfies $J_i^{\text{ref}} \ge L_i > \upsilon_{K+1} \ge J_{(K+1)}^{\text{ref}}$, so $i$ strictly beats the $(K+1)$-th true score and MUST lie in $T_K^*$.
4. **Zero missed swaps:** Verifying only $S_{\text{verify}}^{(K)}$ with exact $J_i^{\text{ref}}$ and returning $C_{\text{in}}^{(K)}$ union the top $K - |C_{\text{in}}^{(K)}|$ elements of $S_{\text{verify}}^{(K)}$ (with lowest-index tie-breaking) **recovers $T_K^*$ identically** — **0 missed swaps, even under ties**!

**Two Critical Counterexamples (Verified by `pytest`):**
- **Strict-inequality bug:** Using `U_i > tau_K` fails on ties! Example: $L = [1, 1, 0], U = [1, 1, 0.5], J^{\text{ref}} = [1, 1, 0], K = 1 \implies \tau_1 = 1.0$, so $\{i : U_i > \tau_1\} = \emptyset$ (misses both tied winners!).
- **Top-1 ordering gap inside $C_{\text{in}}^{(K)}$ ($K > 1$):** Example: $B = 4, K = 2$, $J^{\text{ref}} = [10, 9, 0, -1]$, $\hat{J} = [9.2, 9.8, -0.5, -1.0]$, $L = [8.5, 9.0, -1, -2]$, $U = [10.5, 10.6, 0, 0]$. Both $\{0, 1\} \subseteq C_{\text{in}}^{(2)}$ so $S_{\text{verify}}^{(2)} = \emptyset$: **top-2 set is exact (`{0, 1}`), yet argmax by $\hat{J}$ picks `1` instead of `0`!** Adding $S_{\text{verify}}^{(1)}$ verifies `{0, 1}` and eliminates all top-1 inversions.

---

## 3. Experimental Results

All values are extracted verbatim from [conformal_results.json](file:///D:/Projects/branchrt/research/conformal_branch_verify/conformal_results.json). Model: $J_i^* \sim \mathcal{N}(0, \sigma_J^2)$, $J_i^{\text{ref}} = J_i^* + \varepsilon_i^{\text{model}}$, $u_i = \sigma_{\text{noise}} \exp(\mathcal{N}(0, 0.45^2))$, $e_i = u_i(\sqrt{\rho} g + \sqrt{1-\rho} z_i)$, $\hat{J}_i = J_i^{\text{ref}} - e_i$.

### 3.1 Experiment 1 — Grid Over $B, K, \rho$ ($n_{\text{cal}}=400, n_{\text{test}}=600, \sigma_{\text{noise}}=0.08$)

**Table 1a: Fixed $K = 10$ across $B$ and $\rho$**

| $B$ | $\rho$ | Marg $\hat{q}$ | Marg Cand Cov | Marg Joint Cov | Marg Uncov | Max $\hat{q}$ | Max Joint Cov | Max Uncov | $|\mathcal{P}_{10}|/B$ | $|S_{\text{verify}}^{(10)}|/B$ | $|S_{\text{verify}}^{(1+10)}|/B$ | $S^{(10)}$ Top-1 Miss \| $\mathcal{E}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.0 | 1.97 | 0.950 | **0.0483** | 3.2 | 3.38 | 0.952 | 0.05 | 0.334 | 0.277 | 0.310 | 0.1033 |
| 64 | 0.3 | 1.93 | 0.945 | **0.1233** | 3.5 | 3.25 | 0.950 | 0.05 | 0.323 | 0.266 | 0.297 | 0.0789 |
| 64 | 0.7 | 1.97 | 0.947 | **0.5600** | 3.4 | 3.02 | 0.933 | 0.16 | 0.315 | 0.252 | 0.283 | 0.0804 |
| 64 | 0.9 | 2.03 | 0.964 | 0.8450 | 2.3 | 2.72 | 0.962 | 0.32 | 0.290 | 0.219 | 0.250 | 0.0399 |
| 256 | 0.0 | 1.97 | 0.951 | **0.0000** | 12.6 | 3.74 | 0.938 | 0.06 | 0.133 | 0.125 | 0.131 | 0.0959 |
| 256 | 0.3 | 1.96 | 0.952 | **0.0000** | 12.4 | 3.60 | 0.947 | 0.10 | 0.129 | 0.121 | 0.127 | 0.0845 |
| 256 | 0.7 | 2.04 | 0.957 | **0.4417** | 10.9 | 3.40 | 0.970 | 0.12 | 0.121 | 0.112 | 0.118 | 0.0619 |
| 256 | 0.9 | 2.04 | 0.962 | 0.7933 | 9.6 | 2.90 | 0.967 | 0.73 | 0.104 | 0.093 | 0.100 | 0.0448 |
| 1024 | 0.0 | 1.96 | 0.950 | **0.0000** | 51.5 | 4.04 | 0.938 | 0.06 | 0.052 | 0.051 | 0.052 | 0.0497 |
| 1024 | 0.3 | 1.96 | 0.953 | **0.0000** | 48.1 | 3.94 | 0.957 | 0.06 | 0.051 | 0.049 | 0.050 | 0.0470 |
| 1024 | 0.7 | 1.94 | 0.951 | **0.1567** | 50.0 | 3.48 | 0.967 | 0.12 | 0.042 | 0.041 | 0.042 | 0.0379 |
| 1024 | 0.9 | 1.92 | 0.949 | **0.6883** | 52.2 | 2.78 | 0.935 | 3.21 | 0.032 | 0.030 | 0.032 | 0.0535 |
| 4096 | 0.0 | 1.96 | 0.950 | **0.0000** | 203.6 | 4.42 | 0.955 | 0.04 | 0.021 | 0.021 | 0.021 | 0.0227 |
| 4096 | 0.3 | 2.01 | 0.957 | **0.0000** | 175.3 | 4.32 | 0.965 | 0.07 | 0.020 | 0.020 | 0.020 | 0.0294 |
| 4096 | 0.7 | 2.06 | 0.957 | **0.0950** | 177.2 | 3.87 | 0.963 | 0.82 | 0.017 | 0.017 | 0.017 | 0.0311 |
| 4096 | 0.9 | 1.92 | 0.955 | **0.6000** | 185.6 | 2.95 | 0.960 | 4.02 | 0.011 | 0.011 | 0.011 | 0.0469 |

*Across all 64 cells:* `max_score` joint coverage min = `0.9333`, max = `0.9700`, mean = **`0.9536`**; `sk_missed_swap_cond_cov` max = **`0.000000`**; `pk_missed_swap_cond_cov` max = **`0.000000`**; `s1k_top1_mismatch_cond_cov` max = **`0.000000`**.

**Table 1b: Effect of $K$ at $B = 256, \rho = 0.7$**

| $K$ | Marg Joint Cov | Max Joint Cov | $|\mathcal{P}_K|/B$ | $|S_{\text{verify}}^{(K)}|/B$ | $|S_{\text{verify}}^{(1+K)}|/B$ | $S^{(K)}$ Top-1 Miss \| $\mathcal{E}$ | Zero-Verify Frac ($S^{(K)}$) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4417 | 0.9700 | 0.0184 | 0.0179 | 0.0179 | 0.0000 | 0.1483 |
| 10 | 0.4417 | 0.9700 | 0.1210 | 0.1119 | 0.1185 | 0.0619 | 0.0000 |
| 20 | 0.4417 | 0.9700 | 0.2034 | 0.1814 | 0.1931 | 0.0825 | 0.0000 |
| 30 | 0.4417 | 0.9700 | 0.2742 | 0.2373 | 0.2515 | 0.0928 | 0.0000 |

### 3.2 Experiment 2 — Heavy Tails & Mis-Scaled Uncertainty ($B=256, K=10, \rho=0.7$)

| Regime | Marg Joint Cov | Max $\hat{q}$ | Max Joint Cov | $|\mathcal{P}_{10}|/B$ | $|S_{\text{verify}}^{(10)}|/B$ | Max $S^{(10)}$ Top-$K$ Err |
|---|---:|---:|---:|---:|---:|---:|
| `gaussian_well_scaled` | 0.3360 | 3.19 | 0.943 | 0.1138 | 0.1039 | 0.0000 |
| `student_t_df5_exch` | 0.0990 | 4.84 | 0.958 | 0.176 | 0.172 | 0.0000 |
| `student_t_df3_exch` | 0.0350 | **7.12** | 0.950 | 0.286 | **0.284** | 0.0000 |
| `heterosked_miscal_exch` | 0.1210 | 6.13 | 0.936 | 0.236 | 0.233 | 0.0000 |
| `heterosked_miscal_shift` | 0.0280 | 3.24 | **0.437** | 0.116 | 0.107 | 0.0130 |
| `student_t_df3_plus_miscal_exch` | 0.0240 | **9.34** | 0.964 | 0.411 | **0.410** | 0.0010 |
| `unmodeled_2x_scale_shift` | 0.0000 | 3.40 | **0.141** | 0.121 | 0.112 | 0.0000 |

*Takeaway:* Exchangeable heavy tails preserve validity at the cost of a **`2.5×–3.9×` blowup in verification cost** (`10.4% → 28.4% → 41.0%`). Non-exchangeable test-time mis-scaling destroys the coverage guarantee (`43.7%` and `14.1%`).

### 3.3 Experiment 3 — Adaptive Multi-Iteration CEM Distribution Shift ($B=256, K=10, \rho=0.7, \gamma=0.72$)

| Scenario | Iter $t$ | $J$ std | Static Cal-0 Marg Joint | Static Cal-0 Max Joint | Cal-0 Max $|S^{(10)}|/B$ | Cal-0 Max Top-$K$ Err | Recal-$t$ Max Joint | Recal-$t$ $|S^{(10)}|/B$ | Recal-$t$ Top-$K$ Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `variance_collapse_only` | 0 | 1.000 | 0.3260 | 0.951 | 0.107 | 0.0000 | 0.947 | 0.106 | 0.0000 |
| `variance_collapse_only` | 2 | 0.518 | 0.0610 | **0.790** | 0.182 | 0.0000 | 0.938 | 0.234 | 0.0000 |
| `variance_collapse_only` | 5 | 0.193 | 0.0000 | **0.331** | 0.417 | 0.0000 | 0.960 | **0.750** | 0.0000 |
| `variance_collapse_only` | 10 | 0.037 | 0.0000 | **0.000** | 0.823 | **0.0810** | 0.955 | **1.000** | 0.0000 |
| `collapse_plus_ood_drift` | 0 | 1.000 | 0.3290 | 0.963 | 0.107 | 0.0000 | 0.955 | 0.104 | 0.0000 |
| `collapse_plus_ood_drift` | 2 | 0.518 | 0.0000 | **0.171** | 0.183 | 0.0000 | 0.956 | 0.446 | 0.0000 |
| `collapse_plus_ood_drift` | 5 | 0.193 | 0.0000 | **0.000** | 0.390 | **0.0270** | 0.954 | **1.000** | 0.0000 |
| `collapse_plus_ood_drift` | 10 | 0.037 | 0.0000 | **0.000** | 0.402 | **0.9560** | 0.924 | **1.000** | 0.0000 |

*(Under `collapse_plus_ood_drift` at `t=10`, static marginal calibration suffers **`100.0%` top-$K$ decision error**!)*

### 3.4 Experiment 4 — Separate $J^{\text{ref}}$ vs $J^*$ Regret & Optimizer's Curse ($B=256, K=10, \rho=0.7$)

| $\sigma_{\text{noise}}$ | $\sigma_{\text{model}}$ | $|S^{(1+10)}|/B$ | Unver. Regret vs $J^{\text{ref}}$ | $S^{(1+10)}$ Regret vs $J^{\text{ref}}$ | Oracle $J^{\text{ref}}$ Optimism Bias | Oracle $J^{\text{ref}}$ Regret vs $J^*$ | Unver. Regret vs $J^*$ | $S^{(1+10)}$ Regret vs $J^*$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.00 | 0.071 | 0.0023 | 0.00000 | 0.0000 | 0.0000 | 0.0023 | 0.0000 |
| 0.05 | 0.10 | 0.069 | 0.0024 | 0.00000 | 0.0215 | 0.0118 | 0.0161 | 0.0118 |
| 0.05 | 0.30 | 0.066 | 0.0027 | 0.00000 | 0.1894 | 0.0940 | 0.0974 | 0.0940 |
| 0.05 | 0.50 | 0.064 | 0.0021 | 0.00000 | **0.5285** | **0.2422** | **0.2438** | **0.2422** |
| 0.15 | 0.00 | 0.236 | 0.0221 | 0.00000 | 0.0000 | 0.0000 | 0.0221 | 0.0000 |
| 0.15 | 0.10 | 0.232 | 0.0216 | 0.00000 | 0.0194 | 0.0105 | 0.0315 | 0.0105 |
| 0.15 | 0.30 | 0.230 | 0.0234 | 0.00000 | 0.1779 | 0.0979 | 0.1256 | 0.0979 |
| 0.15 | 0.50 | 0.217 | 0.0209 | 0.00000 | **0.5385** | **0.2403** | **0.2600** | **0.2403** |
| 0.30 | 0.00 | 0.541 | 0.1123 | 0.00000 | 0.0000 | 0.0000 | 0.1123 | 0.0000 |
| 0.30 | 0.10 | 0.557 | 0.1013 | 0.00000 | 0.0204 | 0.0124 | 0.1127 | 0.0124 |
| 0.30 | 0.30 | 0.575 | 0.1156 | 0.00000 | 0.1979 | 0.0938 | 0.2075 | 0.0938 |
| 0.30 | 0.50 | 0.492 | 0.0930 | 0.00000 | **0.5094** | **0.2415** | **0.3268** | **0.2415** |

### 3.5 Experiment 5 — Exact Theorem Check (`n=2000, B=128, K=10`, Oracle Coverage)

- `pk_missed_topk = 0`, `sk_missed_topk = 0`, `s1k_missed_topk = 0`
- `pk_top1_mismatch = 0`, **`sk_top1_mismatch = 194` (9.7%)**, **`s1k_top1_mismatch = 0`**
- Mean verification fraction: `P_K = 0.2601`, `S_verify^(K) = 0.2451`, `S_verify^(1+K) = 0.2566`
- Tie counterexample: `strict_pk_empty = True`, `nonstrict_pk_size = 2`, `true_top1_in_strict = False`

---

## 4. Recommendations for BranchRT Gate 2B

1. **Calibrate per planning problem (max-score), never per candidate** — and log the finite-sample correction $\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil$ plus $n_{\text{cal}} \ge 19$ requirement (for $\alpha=0.05$; else $\hat{q}_{\text{max}} = +\infty$).
2. **Use $S_{\text{verify}}^{(1+K)}$ with non-strict inequalities (`>=`, `<=`)** whenever top-1 action selection and top-$K$ elite retention coexist.
3. **Do NOT rely on iteration-0 static calibration across multi-iteration CEM.** Either maintain **per-iteration** calibration buffers (rolling window / online quantile) or trigger **adaptive fallback** to full BF16 verification once `|S_verify^(K)| / B > 0.70` (because in late collapsed CEM iterations, selective overhead exceeds savings!).
4. **Always report BOTH $J^{\text{ref}}$ regret AND latent/real-world policy metrics** (or ensemble-disagreement proxy for $\sigma_{\text{model}}$) so BranchRT does not optimize surrogate-to-BF16 fidelity past the Optimizer's Curse noise floor.
5. **Invest in better uncertainty proxy $u_i$** (e.g., per-candidate norm/outlier score or quantized layer drift) before attempting heavy-tail conformal verification — otherwise Student-$t$-like residuals bloat $\hat{q}_{\text{max}}$ and force 30–40%+ verification even at early iterations.
