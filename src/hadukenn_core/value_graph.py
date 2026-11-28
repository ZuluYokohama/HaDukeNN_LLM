"""Operator 21: value-network graph alignment with six adaptive policies.

Port of ``op_21_value_network_graph_alignment_policy_engine`` from
``c0_universal_kernel_v5.py``. It builds the user-value representational graph
``G_V`` and aligns five candidate relational basis graphs ``G_R^(1..5)`` onto it.

Policy numbering (``pi_k`` always means the paper's policy ``k``):

- ``pi_0`` baseline: the unaligned open-loop graph ``G_R^(1)`` (comparator, always computed)
- ``pi_1`` kNN-VR zigzag inter-graph persistence + plateau gating (arXiv:2410.11042)
- ``pi_2`` diffusion map / Ncut / AdaBoost edge re-weighting + Rademacher/Tikhonov (Petersen)
- ``pi_3`` ARD + mutual information, MoE EM responsibilities, BIC, BFGS (ML cheat sheet)
- ``pi_4`` Gini impurity gain + SMOTE-style minority-regime rebalancing (Alam)
- ``pi_5`` RLM recursive chunk sub-calls + stitching (arXiv:2512.24601)
- ``pi_6`` SIIP speculative-verify gate: hesitation damping + strict-decrease commits

Fixes relative to the reference: ``N % 4`` remainder nodes are no longer dropped
by ``pi_5`` (``np.array_split``), inputs are validated, degenerate graphs
(no edges, constant series) are guarded, NaN rank correlations are reported as 0,
AdaBoost ``alpha_t`` uses the exact error (so every ``Z_t <= 1``), and the
``pi_6`` damping/commit decisions go through ``sheaf_verify.SiipVerifyGate``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
from scipy.stats import spearmanr

from hadukenn_core.kernel_state import KernelState
from sheaf_verify.rlm_guards import SiipVerifyGate

OP21_POLICIES: dict[str, str] = {
    "pi_0_baseline": "Unaligned open-loop ARD pullback graph G_R^(1) (comparator)",
    "pi_1_zigzag_knn_vr_persistence": "kNN-VR zigzag inter-graph persistence Z_1 and plateau gating",
    "pi_2_diffusion_ncut_adaboost": "Diffusion map, Ncut and AdaBoost edge re-weighting with Rademacher/Tikhonov bounds",
    "pi_3_ard_mi_moe_em_bfgs": "ARD + mutual information screening, MoE EM responsibilities, BIC and BFGS",
    "pi_4_gini_smote_rebalancing": "Gini impurity gain and SMOTE-style minority-regime rebalancing",
    "pi_5_rlm_recursive_chunk_stitching": "RLM recursive chunk sub-calls with cross-chunk stitching",
    "pi_6_siip_speculative_verify": "SIIP hesitation damping and strict-decrease verified commits",
}
_CANONICAL = tuple(OP21_POLICIES)
POLICY_ALIASES: dict[str, str] = {**{f"pi_{i}": name for i, name in enumerate(_CANONICAL)}, **{n: n for n in _CANONICAL}}
DEFAULT_OP21_POLICIES: tuple[str, ...] = _CANONICAL[1:]

BASIS_NAMES = (
    "G_R1_ARD_Pullback",
    "G_R2_Sheaf_Transport",
    "G_R3_LineGraph_Push",
    "G_R4_Hodge_Ricci_Curl",
    "G_R5_Fisher_Kernel",
)
MIN_VERTICES = 5
PI5_CHUNKS = 4


def resolve_policy_name(name: str) -> str:
    """Resolve a short (``pi_3``) or canonical policy name; raise ``ValueError`` if unknown."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"op_21 policy name must be a non-empty string, got {name!r}")
    key = name.strip()
    if key not in POLICY_ALIASES:
        raise ValueError(f"unknown op_21 policy {name!r}; expected one of {sorted(POLICY_ALIASES)}")
    return POLICY_ALIASES[key]


def validate_policy_names(names: Iterable[str]) -> tuple[str, ...]:
    """Resolve and de-duplicate a policy list, preserving order."""
    if isinstance(names, str):
        names = [names]
    resolved: list[str] = []
    for item in names:
        canon = resolve_policy_name(item)
        if canon not in resolved:
            resolved.append(canon)
    return tuple(resolved)


def _requested_policies(S: KernelState) -> tuple[str, ...]:
    raw = S.mode.get("policies") if isinstance(S.mode, dict) else None
    if raw is None and isinstance(S.need, dict):
        raw = S.need.get("policies")
    if raw is None:
        return DEFAULT_OP21_POLICIES
    return validate_policy_names(raw)


def _validated_inputs(S: KernelState) -> tuple[np.ndarray, np.ndarray]:
    proj = getattr(S, "sheaf_projection", None)
    if not isinstance(proj, dict) or "std_mat" not in proj:
        raise ValueError("op_21 requires sheaf_projection['std_mat'] (run op_06 first)")
    x_std = np.asarray(proj["std_mat"], dtype=float)
    if x_std.ndim != 2 or x_std.shape[1] < 1:
        raise ValueError(f"op_21 std_mat must be a 2-D (N, M) array, got shape {x_std.shape}")
    n = x_std.shape[0]
    if n < MIN_VERTICES:
        raise ValueError(f"op_21 needs at least {MIN_VERTICES} vertices, got N={n}")
    if not np.all(np.isfinite(x_std)):
        raise ValueError("op_21 std_mat contains NaN or infinite values")
    series = S.need.get("objective_series") if isinstance(S.need, dict) else None
    v_series = x_std[:, 0] if series is None else np.asarray(series, dtype=float).reshape(-1)
    if v_series.shape[0] != n:
        raise ValueError(f"op_21 objective_series length {v_series.shape[0]} does not match N={n}")
    if not np.all(np.isfinite(v_series)):
        raise ValueError("op_21 objective_series contains NaN or infinite values")
    return x_std, v_series


def _zscore(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    return (a - np.mean(a, axis=axis, keepdims=axis is not None)) / (np.std(a, axis=axis, keepdims=axis is not None) + 1e-12)


def _center(w: np.ndarray) -> np.ndarray:
    """Double-centre a square matrix: equal to ``H @ W @ H`` with ``H = I - 11^T/n``."""
    return w - w.mean(axis=0, keepdims=True) - w.mean(axis=1, keepdims=True) + w.mean()


def _betti_1(edges: set[tuple[int, int]], n: int) -> int:
    """First Betti number of a graph (cycle rank) via union-find: ``|E| - |V| + components``."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            comps -= 1
    return max(0, len(edges) - n + comps)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    rho = spearmanr(a, b)[0]
    return 0.0 if not np.isfinite(rho) else abs(float(rho))


def _gini_split_gain(feature: np.ndarray, labels: np.ndarray, root: float) -> float:
    thr = float(np.median(feature))
    n = labels.shape[0]
    gain = root
    for side in (labels[feature <= thr], labels[feature > thr]):
        if side.size:
            p = float(np.mean(side))
            gain -= (side.size / n) * 2.0 * p * (1.0 - p)
    return gain


def _bfgs_with_siip_gate(
    loss: Callable[[np.ndarray], float],
    init_w: np.ndarray,
    *,
    gate: SiipVerifyGate,
    use_damping: bool,
    max_iter: int,
) -> tuple[np.ndarray, float, int]:
    """Quasi-Newton BFGS on softmax logits; every step is committed through the SIIP gate."""
    x_k = np.asarray(init_w, dtype=float).copy()
    d = x_k.shape[0]
    b_inv = np.eye(d)
    eps_fd = 1e-4

    def grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        f0 = loss(x)
        g = np.empty(d)
        for j in range(d):
            xp = x.copy()
            xp[j] += eps_fd
            g[j] = (loss(xp) - f0) / eps_fd
        return f0, g

    f_k, g_k = grad(x_k)
    prev_dir = np.zeros(d)
    commits = 0
    for _ in range(max_iter):
        p_dir = -b_inv @ g_k
        if use_damping:
            p_dir = np.asarray(gate.damp_direction(p_dir.tolist(), prev_dir.tolist()), dtype=float)
        prev_dir = p_dir.copy()

        step, x_cand, f_cand, accepted = 0.8, x_k, f_k, False
        for _ in range(6):
            x_cand = np.clip(x_k + step * p_dir, -3.5, 3.5)
            f_cand = loss(x_cand)
            if np.isfinite(f_cand) and np.all(np.isfinite(x_cand)):
                if gate.verify_commit(f_k, f_cand, x_cand.tolist())["accepted"]:
                    accepted = True
                    break
            step *= 0.5
        if not accepted:
            break

        commits += 1
        _, g_cand = grad(x_cand)
        s_k, y_k = x_cand - x_k, g_cand - g_k
        sy = float(s_k @ y_k)
        if sy > 1e-9:
            rho = 1.0 / sy
            v_mat = np.eye(d) - rho * np.outer(s_k, y_k)
            b_inv = v_mat @ b_inv @ v_mat.T + rho * np.outer(s_k, s_k)
        x_k, f_k, g_k = x_cand, f_cand, g_cand

    w = np.exp(x_k - np.max(x_k))
    return w / np.sum(w), float(f_k), commits


def op_21_value_network_graph_alignment_policy_engine(S: KernelState) -> KernelState:
    """Align candidate relational graphs ``G_R`` onto the value graph ``G_V`` with policies pi_1..pi_6."""
    x_std, v_series = _validated_inputs(S)
    enabled = _requested_policies(S)
    on = {name: name in enabled for name in _CANONICAL}
    n, m = x_std.shape
    iu, ju = np.triu_indices(n, k=1)
    off_diag = 1.0 - np.eye(n)

    # ---- Step 1: value graph G_V (kNN-VR complex, normalised Laplacian, diffusion map, Ncut) ----
    v_std = _zscore(v_series)
    dv = np.gradient(v_std)
    d2v = np.gradient(dv)
    v_embed = _zscore(np.column_stack([v_std, dv, d2v]), axis=0)
    d_v = np.sqrt(np.sum((v_embed[:, None, :] - v_embed[None, :, :]) ** 2, axis=-1) + 1e-15)
    sigma_v = float(np.median(d_v[iu, ju])) + 1e-9
    r_v = float(np.quantile(d_v[iu, ju], 0.22))
    k_nn = min(6, n - 1)
    knn_v = np.zeros((n, n), dtype=bool)
    for i in range(n):
        dist_i = d_v[i].copy()
        dist_i[i] = np.inf
        for j in np.argsort(dist_i, kind="stable")[:k_nn]:
            if d_v[i, j] <= r_v:
                knn_v[i, j] = knn_v[j, i] = True

    w_v = np.where(knn_v, np.exp(-((d_v / sigma_v) ** 2)), 0.0)
    deg_v = np.sum(w_v, axis=1) + 1e-9
    inv_sqrt_deg_v = 1.0 / np.sqrt(deg_v)
    s_v_sym = (w_v * inv_sqrt_deg_v[:, None]) * inv_sqrt_deg_v[None, :]
    evals_v, evecs_v = np.linalg.eigh(s_v_sym)
    order = np.argsort(evals_v)[::-1]
    evals_v, evecs_v = evals_v[order], evecs_v[:, order]
    t_diff, p_dim = 2, 4
    phi_v = np.column_stack([(float(evals_v[k]) ** t_diff) * (inv_sqrt_deg_v * evecs_v[:, k]) for k in range(1, p_dim + 1)])

    fiedler_v = phi_v[:, 0]
    part_v = fiedler_v <= np.median(fiedler_v)
    vol_s = float(np.sum(deg_v[part_v])) + 1e-9
    vol_sc = float(np.sum(deg_v[~part_v])) + 1e-9
    ncut_v = float(np.sum(w_v[np.ix_(part_v, ~part_v)])) * (1.0 / vol_s + 1.0 / vol_sc)
    kc_v = _center(w_v)
    norm_kc_v = float(np.linalg.norm(kc_v, "fro")) + 1e-12
    e_v_set = set(zip(*np.where(np.triu(knn_v, k=1)), strict=True))
    e_v_set = {(int(a), int(b)) for a, b in e_v_set}
    a_v = knn_v.astype(float)
    t_v_count = int(np.trace(a_v @ a_v @ a_v) // 6)

    # ---- Step 2: pi_3 (ARD + MI) and pi_4 (Gini + minority boost) feature relevance ----
    v_bins = np.digitize(v_std, np.quantile(v_std, [0.25, 0.5, 0.75]))
    mi_scores = np.zeros(m)
    for col in range(m):
        x_bins = np.digitize(x_std[:, col], np.quantile(x_std[:, col], [0.25, 0.5, 0.75]))
        joint = np.histogram2d(x_bins, v_bins, bins=4)[0] / float(n)
        px = np.sum(joint, axis=1, keepdims=True) + 1e-12
        py = np.sum(joint, axis=0, keepdims=True) + 1e-12
        nz = joint > 1e-12
        mi_scores[col] = float(np.sum(joint[nz] * np.log2(joint[nz] / (px @ py)[nz])))

    minority = (np.abs(d2v) >= np.quantile(np.abs(d2v), 0.88)).astype(float)
    if on["pi_4_gini_smote_rebalancing"]:
        p_min = float(np.mean(minority))
        gini_root = 2.0 * p_min * (1.0 - p_min)
        gini_gains = np.array([_gini_split_gain(x_std[:, col], minority, gini_root) for col in range(m)])
        minority_pair_boost = 1.0 + 1.5 * np.maximum(minority[:, None], minority[None, :])
    else:
        gini_gains = np.zeros(m)
        minority_pair_boost = np.ones((n, n))
    mi_term = mi_scores if on["pi_3_ard_mi_moe_em_bfgs"] else np.zeros(m)
    ard_w = np.maximum((mi_term + 0.1) * (gini_gains + 0.05), 1e-12)
    ard_w = ard_w / np.sum(ard_w)

    # ---- Step 2b: five relational basis graphs ----
    x_ard = x_std * np.sqrt(ard_w[None, :])
    d_ard = np.sqrt(np.sum((x_ard[:, None, :] - x_ard[None, :, :]) ** 2, axis=-1) + 1e-15)
    w_r1 = np.exp(-((d_ard / (float(np.median(d_ard[iu, ju])) + 1e-9)) ** 2)) * off_diag
    theta_col = x_std[:, min(1, m - 1) : min(1, m - 1) + 1]
    w_r2 = w_r1 * np.square(np.cos(0.65 * (theta_col - theta_col.T)))

    mask_b = (d_ard <= np.quantile(d_ard[iu, ju], 0.20)) & (off_diag > 0)
    ei_b, ej_b = np.where(np.triu(mask_b, k=1))
    w_r3 = np.zeros((n, n))
    w_r4 = np.zeros((n, n))
    if ei_b.size:
        a_b = mask_b.astype(float)
        deg_b = np.sum(a_b, axis=1)
        w_eb = w_r1[ei_b, ej_b]
        b1 = np.zeros((n, ei_b.size))
        b1[ei_b, np.arange(ei_b.size)] = -np.sqrt(w_eb)
        b1[ej_b, np.arange(ei_b.size)] = np.sqrt(w_eb)
        edge_w = 1.0 + 0.25 * (deg_b[ei_b] + deg_b[ej_b] - 2.0)
        w_r3 = np.maximum(-((b1 * edge_w[None, :]) @ b1.T), 0.0) * off_diag
        w_r3 = w_r3 / (np.max(w_r3) + 1e-9)
        tri_e = np.sum(a_b[ei_b] * a_b[ej_b], axis=1)
        kappa = (tri_e + 1.0) / np.maximum(np.maximum(deg_b[ei_b], deg_b[ej_b]), 1e-9) - 0.25
        bridge = np.maximum(-kappa, 0.0) + 0.5 * (tri_e / (np.max(tri_e) + 1.0))
        w_r4[ei_b, ej_b] = w_r4[ej_b, ei_b] = w_eb * bridge
        w_r4 = w_r4 / (np.max(w_r4) + 1e-9)

    dx = np.gradient(x_std, axis=0)
    d2x = np.gradient(dx, axis=0)
    cross = [f for c1 in range(m) for c2 in range(c1, m) for f in (x_std[:, c1] * x_std[:, c2], dx[:, c1] * dx[:, c2])]
    phi_suff = _zscore(np.column_stack([x_std, dx, d2x, np.abs(x_std), *cross]), axis=0)
    t_tr = max(2, int(0.65 * n))
    d_s = phi_suff.shape[1]
    theta = np.linalg.solve(phi_suff[:t_tr].T @ phi_suff[:t_tr] + 0.35 * np.eye(d_s), phi_suff[:t_tr].T @ v_embed[:t_tr])
    v_hat = phi_suff @ theta
    g_scores = np.hstack([v_hat, phi_suff * np.tanh(np.linalg.norm(v_embed - v_hat, axis=1, keepdims=True))])
    f_info = (g_scores[:t_tr].T @ g_scores[:t_tr]) / float(t_tr) + 0.25 * np.eye(g_scores.shape[1])
    l_f = np.linalg.cholesky(np.linalg.inv(f_info))
    d_fish = np.sqrt(np.sum((v_hat[:, None, :] - v_hat[None, :, :]) ** 2, axis=-1) + 1e-15)
    w_r5 = np.exp(-((d_fish / (float(np.median(d_fish[iu, ju])) + 1e-9)) ** 2)) * off_diag
    w_r5 = w_r5 * float(np.trace(l_f[:3, :3]) / 3.0)
    w_r5 = w_r5 / (np.max(w_r5) + 1e-9)

    basis = [w_r1, w_r2, w_r3, w_r4, w_r5]
    k_basis = len(basis)

    # ---- Step 3: pi_1 zigzag inter-graph persistence K_R <- K_R ∩ K_V -> K_V ----
    zz_scores = np.zeros(k_basis)
    births = np.zeros(k_basis)
    b1_v = _betti_1(e_v_set, n)
    for idx, w_m in enumerate(basis):
        vals = w_m[iu, ju]
        thr = float(np.quantile(vals, 1.0 - len(e_v_set) / max(vals.size, 1)))
        e_m = {(int(a), int(b)) for a, b in zip(*np.where(np.triu((w_m >= thr) & (off_diag > 0), k=1)), strict=True)}
        e_int = e_m & e_v_set
        b1_m, b1_int = _betti_1(e_m, n), _betti_1(e_int, n)
        z1 = float(b1_int) / float(max(b1_m, b1_v, 1))
        jacc = float(len(e_int)) / float(max(len(e_m | e_v_set), 1))
        zz_scores[idx] = 0.55 * z1 + 0.45 * jacc
        births[idx] = abs(b1_m - b1_int) / float(max(b1_m, 1))
    max_zz = float(np.max(zz_scores)) + 1e-12
    zz_gate = np.where(zz_scores >= 0.35 * max_zz, zz_scores / max_zz, 0.15) if on["pi_1_zigzag_knn_vr_persistence"] else np.ones(k_basis)

    # ---- Step 4: pi_2 AdaBoost edge re-weighting ----
    y_edge = np.where(knn_v[iu, ju], 1.0, -1.0)
    d_boost = minority_pair_boost[iu, ju] / np.sum(minority_pair_boost[iu, ju])
    alphas = np.zeros(k_basis)
    z_factors = np.ones(k_basis)
    for t_step in range(k_basis):
        pairs = basis[t_step][iu, ju]
        h_pred = np.where(pairs >= float(np.quantile(pairs, 0.78)), 1.0, -1.0)
        err = float(np.sum(d_boost * (h_pred != y_edge)))
        if err > 0.5:
            h_pred, err = -h_pred, 1.0 - err
        # Exact error (floored at 0.04): alpha_t <= the optimal alpha, so Z_t <= 1 always holds.
        alpha_t = 0.0 if err >= 0.5 - 1e-12 else 0.5 * np.log((1.0 - max(err, 0.04)) / max(err, 0.04))
        alphas[t_step] = alpha_t
        unnorm = d_boost * np.exp(-alpha_t * y_edge * h_pred)
        z_factors[t_step] = float(np.sum(unnorm))
        d_boost = unnorm / (z_factors[t_step] + 1e-15)
    adaboost_prod = float(np.prod(z_factors))
    alpha_weight = alphas if on["pi_2_diffusion_ncut_adaboost"] else np.ones(k_basis)

    pi_prior = alpha_weight * zz_gate
    pi_prior = pi_prior / np.sum(pi_prior) if np.sum(pi_prior) > 0 else np.full(k_basis, 1.0 / k_basis)

    # ---- Step 4b: pi_3 MoE generalised EM over node responsibilities ----
    row_cos = np.column_stack(
        [np.sum(w_k * w_v, axis=1) / (np.linalg.norm(w_k, axis=1) * np.linalg.norm(w_v, axis=1) + 1e-9) for w_k in basis]
    )
    log_lik = 3.5 * row_cos
    elbo_trace: list[float] = []
    r_post = np.tile(pi_prior, (n, 1))
    if on["pi_3_ard_mi_moe_em_bfgs"]:
        v_gate = np.zeros((m, k_basis))
        for _ in range(6):
            logits = x_std @ v_gate + np.log(pi_prior[None, :] + 1e-12)
            logits -= np.max(logits, axis=1, keepdims=True)
            r_resp = np.exp(logits)
            r_resp /= np.sum(r_resp, axis=1, keepdims=True)
            post = r_resp * np.exp(log_lik)
            r_post = post / (np.sum(post, axis=1, keepdims=True) + 1e-15)
            entropy = -float(np.mean(np.sum(r_post * np.log(r_post + 1e-12), axis=1)))
            exp_ll = float(np.mean(np.sum(r_post * (log_lik + np.log(pi_prior[None, :] + 1e-12)), axis=1)))
            elbo_trace.append(round(exp_ll + entropy, 5))
            pi_prior = np.mean(r_post, axis=0)
            pi_prior = pi_prior / np.sum(pi_prior)
            v_gate = np.linalg.solve(x_std.T @ x_std + 2.0 * np.eye(m), x_std.T @ (r_post - np.mean(r_post, axis=0, keepdims=True)))
    else:
        exp_ll = float(np.mean(np.sum(r_post * (log_lik + np.log(pi_prior[None, :] + 1e-12)), axis=1)))
        entropy = -float(np.mean(np.sum(r_post * np.log(r_post + 1e-12), axis=1)))
        elbo_trace = [round(exp_ll + entropy, 5)]

    # ---- Step 5: pi_5 RLM chunk sub-calls + pi_6 SIIP-gated BFGS ----
    def cka_loss(w_vec: np.ndarray, idx: np.ndarray | None = None) -> float:
        w_pos = np.exp(np.clip(w_vec, -4.0, 4.0))
        w_norm = w_pos / np.sum(w_pos)
        if idx is None:
            w_comp = sum(w_norm[k] * basis[k] for k in range(k_basis))
            w_tgt = w_v
        else:
            sub = np.ix_(idx, idx)
            w_comp = sum(w_norm[k] * basis[k][sub] for k in range(k_basis))
            w_tgt = w_v[sub]
        kc_r, kc_t = _center(w_comp), _center(w_tgt)
        cka = float(np.sum(kc_r * kc_t)) / (float(np.linalg.norm(kc_r) * np.linalg.norm(kc_t)) + 1e-12)
        return (1.0 - cka) + 0.015 * float(np.sum(w_vec * w_vec))

    use_siip = on["pi_6_siip_speculative_verify"]
    gate = SiipVerifyGate("formal" if use_siip else "speculative")
    init_logits = np.log(pi_prior + 1e-9)
    chunks = np.array_split(np.arange(n), PI5_CHUNKS) if on["pi_5_rlm_recursive_chunk_stitching"] else []
    chunk_weights = np.zeros((len(chunks), k_basis))
    commits = 0
    for c_idx, idx in enumerate(chunks):
        w_c, _, c_commits = _bfgs_with_siip_gate(
            lambda w, idx=idx: cka_loss(w, idx), init_logits, gate=gate, use_damping=use_siip, max_iter=8
        )
        chunk_weights[c_idx] = w_c
        commits += c_commits
    stitched = np.log(np.mean(chunk_weights, axis=0) + 1e-9) if chunks else init_logits
    w_global, _, g_commits = _bfgs_with_siip_gate(cka_loss, stitched, gate=gate, use_damping=use_siip, max_iter=12)
    commits += g_commits

    node_w = 0.55 * w_global[None, :] + 0.45 * r_post
    for c_idx, idx in enumerate(chunks):
        node_w[idx] = 0.70 * node_w[idx] + 0.30 * chunk_weights[c_idx][None, :]
    node_w /= np.sum(node_w, axis=1, keepdims=True)

    w_star = np.zeros((n, n))
    for k in range(k_basis):
        col = node_w[:, k : k + 1]
        w_star += np.sqrt(col @ col.T) * basis[k]
    w_star = w_star * (0.75 + 0.25 * minority_pair_boost)
    thr_star = float(np.quantile(w_star[iu, ju], 0.72))
    w_star = np.where(w_star >= thr_star, w_star, 0.10 * w_star) * off_diag

    # ---- Step 6: graph-to-graph alignment metrics and learning bounds ----
    d_diff_v = np.sqrt(np.sum((phi_v[:, None, :] - phi_v[None, :, :]) ** 2, axis=-1))[iu, ju]

    def metrics(w_cand: np.ndarray) -> dict[str, float]:
        kc = _center(w_cand)
        cka = float(np.sum(kc * kc_v)) / (float(np.linalg.norm(kc, "fro")) * norm_kc_v + 1e-12)
        deg_c = np.sum(w_cand, axis=1) + 1e-9
        inv_sq = 1.0 / np.sqrt(deg_c)
        ev_c, evec_c = np.linalg.eigh((w_cand * inv_sq[:, None]) * inv_sq[None, :])
        oc = np.argsort(ev_c)[::-1]
        ev_c, evec_c = ev_c[oc], evec_c[:, oc]
        phi_c = np.zeros((n, p_dim))
        for k in range(1, p_dim + 1):
            vec = inv_sq * evec_c[:, k]
            if float(vec @ phi_v[:, k - 1]) < 0:
                vec = -vec
            phi_c[:, k - 1] = (float(ev_c[k]) ** t_diff) * vec
        d_diff_c = np.sqrt(np.sum((phi_c[:, None, :] - phi_c[None, :, :]) ** 2, axis=-1))[iu, ju]
        part_c = phi_c[:, 0] <= np.median(phi_c[:, 0])
        agree = float(np.mean(part_c == part_v))
        tr_k = float(np.trace(w_cand @ w_cand.T)) / float(n)
        cka_rounded = round(cka, 4)
        return {
            "centered_kernel_graph_alignment_cka": cka_rounded,
            "diffusion_map_isometry_correlation": round(_safe_spearman(d_diff_c, d_diff_v), 4),
            "normalized_cut_fiedler_agreement": round(max(agree, 1.0 - agree), 4),
            "pairwise_value_edge_rank_correlation": round(_safe_spearman(w_cand[iu, ju], w_v[iu, ju]), 4),
            "empirical_rademacher_complexity_bound": round(float(np.linalg.norm(w_global)) * np.sqrt(tr_k) / float(n), 5),
            "tikhonov_replace_one_stability_rate": round(2.0 / (0.03 * float(n)), 5),
            "bayesian_information_criterion_bic": round(
                float(n) * np.log(max(cka_rounded, 1e-4)) - 0.5 * float(k_basis) * np.log(float(n)), 2
            ),
        }

    m_base = metrics(w_r1)
    m_star = metrics(w_star)
    base_cka = m_base["centered_kernel_graph_alignment_cka"]
    cka_gain_pct = (m_star["centered_kernel_graph_alignment_cka"] - base_cka) / max(abs(base_cka), 1e-6) * 100.0
    elbo_view = [elbo_trace[0], elbo_trace[min(2, len(elbo_trace) - 1)], elbo_trace[-1]]

    S.value_graph_policy_alignment = {
        "value_representational_network_graph_G_V": {
            "vertices_N": n,
            "knn_vr_edges_E_V": len(e_v_set),
            "filled_2simplices_triangles_T_V": t_v_count,
            "normalized_cut_ncut_V": round(ncut_v, 4),
            "diffusion_map_top_eigenvalues": [round(float(x), 4) for x in evals_v[1:5]],
        },
        "policies_enabled": list(enabled),
        "adaptive_policies_executed": {
            "pi_1_zigzag_knn_vr_inter_graph_persistence": {BASIS_NAMES[k]: round(float(zz_scores[k]), 4) for k in range(k_basis)},
            "pi_1_births_relative_frequency_B1": [round(float(x), 4) for x in births],
            "pi_2_adaboost_edge_alphas": {BASIS_NAMES[k]: round(float(alphas[k]), 4) for k in range(k_basis)},
            "pi_2_adaboost_exponential_error_bound_prod_Zt": round(adaboost_prod, 4),
            "pi_3_moe_em_variational_free_energy_trajectory": elbo_view,
            "pi_3_moe_learned_prior_pi_k": {BASIS_NAMES[k]: round(float(pi_prior[k]), 4) for k in range(k_basis)},
            "pi_4_gini_impurity_gain_and_ard_weights": [round(float(x), 4) for x in ard_w],
            "pi_5_rlm_repl_recursive_chunks_stitched": len(chunks),
            "pi_5_chunk_sizes": [int(idx.size) for idx in chunks],
            "pi_5_covered_node_count": int(sum(idx.size for idx in chunks)),
            "pi_6_siip_formal_verified_bfgs_commits": commits,
            "pi_6_siip_neuro_adaptive_hesitation_dampings": gate.hesitation_damping_events,
        },
        "unaligned_open_loop_graph_metrics": m_base,
        "policy_aligned_relationship_graph_metrics": m_star,
        "value_graph_cka_alignment_gain_pct": round(cka_gain_pct, 2),
    }

    # The alignment gain is an optimisation outcome on the given data, not a theorem.
    S.record_check(
        "op_21.value_network_graph_policy_alignment_and_stability",
        "empirical",
        bool(
            m_star["centered_kernel_graph_alignment_cka"] > base_cka
            and m_star["pairwise_value_edge_rank_correlation"] > m_base["pairwise_value_edge_rank_correlation"]
            and elbo_trace[-1] >= elbo_trace[0]
        ),
        f"policies {','.join(p.split('_', 2)[0] + '_' + p.split('_', 2)[1] for p in enabled)}: "
        f"CKA {base_cka:.4f} -> {m_star['centered_kernel_graph_alignment_cka']:.4f} ({cka_gain_pct:+.2f}%), "
        f"edge corr {m_base['pairwise_value_edge_rank_correlation']:.4f} -> "
        f"{m_star['pairwise_value_edge_rank_correlation']:.4f}, EM free energy {elbo_trace[0]:.4f} -> {elbo_trace[-1]:.4f}",
    )
    # Bounds that hold by construction are hard invariants.
    S.record_check(
        "op_21.adaboost_bound_and_pi5_coverage",
        "proven",
        bool(0.0 < adaboost_prod <= 1.0 + 1e-9 and (not chunks or sum(idx.size for idx in chunks) == n)),
        f"prod Z_t = {adaboost_prod:.4f} <= 1; pi_5 covers {sum(idx.size for idx in chunks)}/{n} nodes",
    )
    return S


op_21 = op_21_value_network_graph_alignment_policy_engine

__all__ = [
    "BASIS_NAMES",
    "DEFAULT_OP21_POLICIES",
    "OP21_POLICIES",
    "POLICY_ALIASES",
    "op_21",
    "op_21_value_network_graph_alignment_policy_engine",
    "resolve_policy_name",
    "validate_policy_names",
]
