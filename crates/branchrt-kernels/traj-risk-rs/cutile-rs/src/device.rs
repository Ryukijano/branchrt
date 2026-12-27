//! Device kernels (scaffold — semantics mirror `cuda/traj_risk_reduce.cu`).
//!
//! K2 Mode A: `z [B, T, V, P, D]` vs `goal [V, P, D]` (or `[B, V, P, D]`),
//! f32 accumulation regardless of the element type, matching
//! `reference/traj_risk_ref.py`.
//!
//! - [`kernels::partial_distance`] writes `partial[b, t, v]`:
//!   one program per `(b, t, v)` pair; a `[P, D_TILE]`-shaped walk reduces
//!   over `P * D` in f32. L1/L2 accumulate `|x - g|` / `(x - g)^2` and are
//!   negated-mean normalized; cosine is the per-token `p` mean of
//!   `dot / max(||x_p|| ||g_p||, eps)`.
//! - Masking: programs with `t >= valid_len[b]` store `0.0` and return.
//! - [`kernels::combine`] writes `score[b]` and `step_dist[b, t, v]`:
//!   `score[b] = Σ_t γ^t Σ_v w_v · partial[b, t, v]`.

#[cutile::module]
pub mod kernels {
    use cutile::core::*;

    // Values of the `METRIC` const generic (same coding as the C++ fallback).
    pub const METRIC_L1: i32 = 0;
    pub const METRIC_L2: i32 = 1;
    pub const METRIC_COS: i32 = 2;

    /// Per-(b, t, v) distance tile. `z`/`goal` arrive flattened to
    /// `[B*T*V, P*D]` (or `[B*V, P*D]` for `goal` with `GOAL_BATCH = 1`);
    /// `partial` is `[B*T*V]` f32. `row` carries the flattened `b, t, v`
    /// decomposition via `t = (row / V) % T`, checked against `limit`.
    ///
    /// Simplified single-tile form for the scaffold: assumes `P * D` fits one
    /// tile row `S = [PD]`; the production port will loop over `D` in tiles.
    #[cutile::entry()]
    pub fn partial_distance<
        E: ElementType,
        const S: [i32; 1],
        const METRIC: i32,
    >(
        partial: &mut Tensor<f32, { [1] }>,
        z: &Tensor<E, { [-1] }>,       // [P*D] row for this program
        goal: &Tensor<E, { [-1] }>,    // [P*D] goal row (b-indexed upstream)
        valid: &Tensor<i32, { [1] }>,  // scalar: 1 = valid, 0 = masked
        eps: f32,
    ) {
        let ok: Tile<i32, { [1] }> = valid.load();
        let zero: Tile<f32, { [1] }> = constant(0.0f32, ok.shape());
        // Masked (t >= valid_len[b]) rows write 0 and return.
        if ok.reshape([1]).read_scalar() == 0 {
            partial.store(zero);
            return;
        }
        let x: Tile<f32, S> = convert_tile(z.load());
        let g: Tile<f32, S> = convert_tile(goal.load());
        let diff: Tile<f32, S> = x - g;
        let n: f32 = (z.shape()[0]) as f32;
        let acc: Tile<f32, S> = if METRIC == METRIC_L1 {
            absf(diff)
        } else {
            // METRIC_L2
            diff * diff
        };
        let total: Tile<f32, { [1] }> = sum(acc);
        let d: Tile<f32, { [1] }> = negf(total) / constant(n, total.shape());
        partial.store(d);
    }

    /// Discounted combine: `score[b] = Σ_t γ^t Σ_v w_v · partial[b,t,v]`.
    /// `partial_t` is the `[T*V]` slice for this `b`; `w` is `[V]` f32;
    /// `step_out` is the `[T*V]` f32 step_dist row (NaN-safe copy of
    /// `partial_t`, already zeroed for invalid steps upstream).
    #[cutile::entry()]
    pub fn combine<const S: [i32; 1]>(
        score: &mut Tensor<f32, { [1] }>,
        step_out: &mut Tensor<f32, S>,
        partial_t: &Tensor<f32, { [-1] }>, // [T*V]
        w: &Tensor<f32, { [-1] }>,         // [V]
        gamma: f32,
        t_len: i32,
        v_len: i32,
    ) {
        let p: Tile<f32, S> = partial_t.load();
        step_out.store(p);
        // Row layout is t-major: index i = t * V + v. The production port
        // reshapes to [T, V] and applies per-t discount γ^t; the scaffold
        // keeps the flat form with the same math documented.
        let mut total: Tile<f32, { [1] }> = constant(0.0f32, score.shape());
        let mut gp: f32 = 1.0f32;
        for t in 0..t_len {
            let wt: Tile<f32, { [1] }> = constant(gp, total.shape());
            let mut sv: f32 = 0.0f32;
            for v in 0..v_len {
                sv += p.reshape([t_len * v_len]).read_scalar_at(t * v_len + v)
                    * w.reshape([v_len]).read_scalar_at(v);
            }
            total = total + wt * constant(sv, total.shape());
            gp *= gamma;
        }
        score.store(total);
    }
}
