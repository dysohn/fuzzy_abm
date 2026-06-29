import os
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
import networkx as nx
import multiprocessing as mp
from tqdm import tqdm

# ============================================================
# Entropy helpers (Histogram-based Shannon entropy)
# ============================================================
def shannon_entropy_hist(x: np.ndarray, bins: int = 30, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    hist, _ = np.histogram(x, bins=bins)
    p = hist.astype(float)
    s = p.sum()
    if s <= 0:
        return float("nan")
    p = p / s
    p = p[p > 0]
    return float(-(p * np.log(p + eps)).sum())

def shannon_entropy_hist_norm(x: np.ndarray, bins: int = 30, eps: float = 1e-12) -> float:
    H = shannon_entropy_hist(x, bins=bins, eps=eps)
    if not np.isfinite(H):
        return float("nan")
    return float(H / np.log(bins))

# ============================================================
# Vectorized fuzzy membership
# ============================================================
def fuzzy_y(x: float, m: np.ndarray, w: np.ndarray) -> np.ndarray:
    a = m - w / 2
    b = m + w / 2
    y = np.zeros_like(m, dtype=float)
    y[x >= b] = 1.0
    mid = (x > a) & (x < b)
    if np.any(mid):
        y[mid] = (x - a[mid]) / (b[mid] - a[mid])
    return y

# ============================================================
# Precompute edges/degree
# ============================================================
def prep_edges(G: nx.Graph, N: int):
    edges = np.array(G.edges(), dtype=int)
    if edges.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.zeros(N, dtype=int)
    u = edges[:, 0]
    v = edges[:, 1]
    src = np.concatenate([u, v])
    dst = np.concatenate([v, u])
    deg = np.bincount(src, minlength=N)
    return src, dst, deg

def make_graph(
    kind: str,
    N: int,
    avg_k_target: int,
    seed: int,
    ws_beta: float = 0.1,
    # --- LFR params (NEW) ---
    lfr_mu: float = 0.2,
    lfr_tau1: float = 2.5,
    lfr_tau2: float = 1.5,
    lfr_min_community: int = 20,
    lfr_max_community: int = 200,
) -> nx.Graph:

    if kind == "ER":
        p = avg_k_target / (N - 1)
        return nx.erdos_renyi_graph(N, p, seed=seed)

    if kind == "WS":
        k = int(round(avg_k_target))
        if k % 2 == 1:
            k += 1
        k = max(2, min(k, N - 1))
        return nx.watts_strogatz_graph(N, k, ws_beta, seed=seed)

    if kind == "BA":
        m = max(1, int(round(avg_k_target / 2)))
        return nx.barabasi_albert_graph(N, m, seed=seed)

    if kind == "RGG":
        r = math.sqrt(avg_k_target / max(1.0, (N - 1) * math.pi))
        r = float(np.clip(r, 0.0, 0.5))
        return nx.random_geometric_graph(N, r, dim=2, seed=seed)

    if kind == "LFR":
        max_tries = 12
        last_err = None

        # ---- 핵심: k가 크면 작은 커뮤니티는 불가능하므로 자동으로 키움 ----
        # 내부차수는 대략 (1-mu)*k 수준이므로, 커뮤니티는 그보다 충분히 커야 함
        min_comm_base = int(max(lfr_min_community, 2 * avg_k_target + 10))   # 예: k=48 -> 106
        max_comm_base = int(max(lfr_max_community, min_comm_base + 50))

        for attempt in range(max_tries):
            try:
                # 시도할수록 min/max community를 더 키워서 실패 확률을 낮춤
                min_comm = int(min_comm_base * (1.0 + 0.15 * attempt))
                max_comm = int(max_comm_base * (1.0 + 0.15 * attempt))
                if max_comm <= min_comm:
                    max_comm = min_comm + 50

                G0 = nx.LFR_benchmark_graph(
                    n=N,
                    tau1=lfr_tau1,
                    tau2=lfr_tau2,
                    mu=lfr_mu,
                    average_degree=int(avg_k_target),
                    min_community=min_comm,
                    max_community=max_comm,
                    seed=seed + 97 * attempt,
                )

                G1 = nx.Graph(G0)
                G1.remove_edges_from(nx.selfloop_edges(G1))

                if not nx.is_connected(G1):
                    largest_cc = max(nx.connected_components(G1), key=len)
                    G1 = G1.subgraph(largest_cc).copy()

                G1 = nx.convert_node_labels_to_integers(G1, first_label=0)
                n1 = G1.number_of_nodes()
                if n1 < N:
                    G1.add_nodes_from(range(n1, N))

                return G1

            except Exception as e:
                last_err = e

        raise RuntimeError(f"LFR generation failed after {max_tries} tries. Last error: {last_err}")

    if kind == "CP":
        # ----------------------------
        # Core–Periphery (2-block SBM)
        #   - 더 강한 코어 집중 + 퍼리퍼리는 주로 코어에만 의존
        # ----------------------------
        cp_core_frac = 0.12   # 코어를 약간 더 작게 (더 '엘리트 집단' 느낌)
        cp_ratio_cc  = 1.0    # core-core: 거의 완전그래프 수준
        cp_ratio_cp  = 0.35   # core-periphery: BA보다 더 강한 "외연" 연결
        cp_ratio_pp  = 0.04   # periphery-periphery: 거의 없음

        n_core = max(2, int(round(N * cp_core_frac)))
        n_peri = N - n_core
        C, P = n_core, n_peri
        sizes = [C, P]

        denom = (cp_ratio_cc * (C * (C - 1) / 2.0) +
                 cp_ratio_pp * (P * (P - 1) / 2.0) +
                 cp_ratio_cp * (C * P))
        s = (avg_k_target * N / 2.0) / max(1e-12, denom)

        p_cc = float(np.clip(s * cp_ratio_cc, 0.0, 1.0))
        p_pp = float(np.clip(s * cp_ratio_pp, 0.0, 1.0))
        p_cp = float(np.clip(s * cp_ratio_cp, 0.0, 1.0))

        p = [[p_cc, p_cp],
             [p_cp, p_pp]]

        G0 = nx.stochastic_block_model(
            sizes, p, seed=seed, directed=False, selfloops=False
        )

        G1 = nx.Graph(G0)
        G1.remove_edges_from(nx.selfloop_edges(G1))
        G1 = nx.convert_node_labels_to_integers(G1, first_label=0)

        if not nx.is_connected(G1):
            largest_cc = max(nx.connected_components(G1), key=len)
            G1 = G1.subgraph(largest_cc).copy()
            G1 = nx.convert_node_labels_to_integers(G1, first_label=0)
            n1 = G1.number_of_nodes()
            if n1 < N:
                G1.add_nodes_from(range(n1, N))

        return G1
        
    if kind == "DCSBM":
        rng = np.random.default_rng(seed)

        # ---- (기본값) 필요하면 RunConfig로 빼도 됨 ----
        sbm_block_fracs = (0.25, 0.25, 0.25, 0.25)  # 4 blocks
        sbm_ratio_in  = 1.0
        sbm_ratio_out = 0.14
        dc_strength   = 0.65  # 0~1 (클수록 degree 이질성↑)

        # ----- sizes -----
        fracs = np.array(sbm_block_fracs, dtype=float)
        fracs = fracs / fracs.sum()
        sizes = [int(round(N * f)) for f in fracs]
        sizes[-1] += (N - sum(sizes))  # rounding fix
        B = len(sizes)

        # ----- base ratio matrix R -----
        R = np.full((B, B), sbm_ratio_out, dtype=float)
        np.fill_diagonal(R, sbm_ratio_in)

        # ----- scale을 찾아 avg_k_target 맞추기 (expected edges match) -----
        n = np.array(sizes, dtype=float)

        def expected_edges(scale):
            Pmat = np.clip(scale * R, 0.0, 1.0)
            E = 0.0
            for a in range(B):
                E += Pmat[a, a] * (n[a] * (n[a] - 1) / 2.0)
                for b in range(a + 1, B):
                    E += Pmat[a, b] * (n[a] * n[b])
            return E

        target_E = avg_k_target * N / 2.0
        lo, hi = 0.0, 50.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if expected_edges(mid) < target_E:
                lo = mid
            else:
                hi = mid
        scale = hi
        Pmat = np.clip(scale * R, 0.0, 1.0)

        # ----- theta (degree heterogeneity) -----
        # 블록별 lognormal, 평균 1로 정규화
        theta_blocks = []
        idx0 = 0
        for sz in sizes:
            sigma = 0.4 + 1.1 * dc_strength   # 0.4~1.5 정도
            th = rng.lognormal(mean=0.0, sigma=sigma, size=sz)
            th = th / np.mean(th)
            theta_blocks.append(th)
            idx0 += sz
        theta = np.concatenate(theta_blocks)
        theta = theta / np.mean(theta)

        # ----- block membership + block별 node index -----
        groups = np.empty(N, dtype=int)
        start = 0
        block_nodes = []
        for b, sz in enumerate(sizes):
            groups[start:start+sz] = b
            block_nodes.append(np.arange(start, start+sz, dtype=int))
            start += sz

        # ----- weighted sampling helper -----
        def sample_nodes_weighted(nodes, weights, m):
            w = weights / weights.sum()
            return rng.choice(nodes, size=m, replace=True, p=w)

        # ----- generate edges by sampling (O(E)) -----
        G1 = nx.Graph()
        G1.add_nodes_from(range(N))

        # 미리 블록별 theta 합
        theta_sum = [float(theta[nodes].sum()) for nodes in block_nodes]

        for a in range(B):
            Ia = block_nodes[a]
            na = Ia.size
            if na <= 1:
                continue

            # within block (a,a)
            p_aa = float(Pmat[a, a])
            n_pairs = na * (na - 1) // 2
            if p_aa > 0 and n_pairs > 0:
                m_edges = rng.binomial(n_pairs, p_aa)
                if m_edges > 0:
                    i_s = sample_nodes_weighted(Ia, theta[Ia], m_edges)
                    j_s = sample_nodes_weighted(Ia, theta[Ia], m_edges)
                    # self-loop 제거: 같으면 한 번 더 재샘플(간단 처리)
                    same = (i_s == j_s)
                    if np.any(same):
                        j_s[same] = sample_nodes_weighted(Ia, theta[Ia], int(same.sum()))
                        same2 = (i_s == j_s)
                        if np.any(same2):
                            # 그래도 같으면 그냥 버림(확률적으로 매우 적음)
                            keep = ~same2
                            i_s, j_s = i_s[keep], j_s[keep]
                    G1.add_edges_from(zip(i_s.tolist(), j_s.tolist()))

            # between blocks (a,b), a<b
            for b in range(a + 1, B):
                Ib = block_nodes[b]
                nb = Ib.size
                if nb == 0:
                    continue
                p_ab = float(Pmat[a, b])
                n_pairs = na * nb
                if p_ab <= 0 or n_pairs <= 0:
                    continue

                m_edges = rng.binomial(n_pairs, p_ab)
                if m_edges <= 0:
                    continue

                i_s = sample_nodes_weighted(Ia, theta[Ia], m_edges)
                j_s = sample_nodes_weighted(Ib, theta[Ib], m_edges)
                G1.add_edges_from(zip(i_s.tolist(), j_s.tolist()))

        # cleanup
        G1.remove_edges_from(nx.selfloop_edges(G1))
        G1 = nx.convert_node_labels_to_integers(G1, first_label=0)

        # (optional) largest CC + padding isolates (당신 파이프라인 호환)
        if not nx.is_connected(G1):
            largest_cc = max(nx.connected_components(G1), key=len)
            G1 = G1.subgraph(largest_cc).copy()
            G1 = nx.convert_node_labels_to_integers(G1, first_label=0)
            n1 = G1.number_of_nodes()
            if n1 < N:
                G1.add_nodes_from(range(n1, N))

        return G1
    
    raise ValueError(f"Unknown kind: {kind}")
    
# ============================================================
# Config
# ============================================================
@dataclass
class RunConfig:
    N: int = 1000
    T: int = 1000

    # x fixed (no sweep)
    x: float = 0.55

    # w update + clipping
    w_floor: float = 0.05
    w_min: float = 0.03
    w_max: float = 0.60
    alpha_dd: float = 1.0   # α : internal consistency / Δd sensitivity
    beta_var: float = 1.0   # β : external info sensitivity (neighbor variance)
    d_smooth: float = 0.33  # λ : EWMA smoothing for d (0=no smoothing)

    # init ranges
    m_lo: float = 0.30
    m_hi: float = 0.70
    w0_lo: float = 0.20
    w0_hi: float = 0.40

    # heterogeneity
    rho_a: float = 2.0
    rho_b: float = 5.0
    eta_a: float = 2.0
    eta_b: float = 8.0

    # EWMA (memory) heterogeneity
    gamma_a: float = 2.0
    gamma_b: float = 5.0

    ws_beta: float = 0.1

    # influencer fixed
    influencer_ratio: float = 0.01

    # ---- Mono-polar influencer (single pole) ----
    inf_mu_mono: float = 0.9
    inf_w: float = 0.05

    # ---- Bi-polar influencer (two poles) ----
    inf_mu_low: float = 0.1
    inf_mu_high: float = 0.9

    # 인플루언서 업데이트 강도 스케일 (0이면 완전 고정, 1이면 일반 에이전트와 동일)
    inf_rho_scale: float = 0   # 이웃 영향
    inf_eta_scale: float = 0   # w 업데이트 속도
    inf_gamma_scale: float = 0 # mu 업데이트 속도

    # ============================================================
    # LFR parameters
    #   - lfr_mu: mixing parameter (0.1~0.3 추천)
    #   - tau1: degree distribution exponent (보통 2~3)
    #   - tau2: community size exponent (보통 1~2)
    #   - min/max community size: N에 맞게 조절
    # ============================================================
    lfr_mu: float = 0.2
    lfr_tau1: float = 2.5
    lfr_tau2: float = 1.5
    lfr_min_community: int = 20
    lfr_max_community: int = 200


def simulate_one(kind, avg_k_target, rep, inf_mode, base_seed, cfg: RunConfig, timeseries_stride=10):
    """
    inf_mode: "Control" | "Mono" | "Bi"
      - Control: no influencer behavior applied
      - Mono:    influencer nodes fixed at mu=inf_mu_mono
      - Bi:      influencer nodes split into low/high poles

    Influencer selection:
      - Top cfg.influencer_ratio by eigenvector centrality (EVC)  ✅ 유지

    Width update (REVERTED to previous competitive form):
      d_i(t)=|y_soc - mu_prev|, Δd_i(t)=d_sm(t)-d_sm(t-1)
      w_update_term = w_floor + alpha_dd*Δd_i(t) + beta_var*Var_N[y]_i(t)
      w_i(t+1) = (1-eta_i)*w_i(t) + eta_i*w_update_term
      then clip to [w_min, w_max]
    """
    N, T = cfg.N, cfg.T
    inf_mode = str(inf_mode)
    if inf_mode not in ("Control", "Mono", "Bi"):
        raise ValueError(f"Unknown inf_mode: {inf_mode}")

    with_inf = (inf_mode != "Control")

    # seeds
    kind_id = {"ER": 101, "WS": 202, "BA": 303, "RGG": 404, "LFR": 505,
           "CP": 606, "DCSBM": 707}[kind]
    seed_g   = base_seed + 100000 * rep + 997 * avg_k_target + 13 * kind_id
    seed_sim = base_seed + 200000 * rep + 541 * avg_k_target + 17 * kind_id
    rng = np.random.default_rng(seed_sim)

    # graph
    G = make_graph(
        kind, N, avg_k_target, seed_g,
        ws_beta=cfg.ws_beta,
        lfr_mu=cfg.lfr_mu,
        lfr_tau1=cfg.lfr_tau1,
        lfr_tau2=cfg.lfr_tau2,
        lfr_min_community=cfg.lfr_min_community,
        lfr_max_community=cfg.lfr_max_community,
    )
    src, dst, deg = prep_edges(G, N)

    # ------------------------------------------------------------
    # Connectivity diagnostics
    # ------------------------------------------------------------
    n_components = nx.number_connected_components(G)

    if n_components > 0:
        largest_cc_size = len(max(nx.connected_components(G), key=len))
        gcc_ratio = largest_cc_size / N
    else:
        largest_cc_size = 0
        gcc_ratio = 0.0

    # ------------------------------------------------------------
    # Structural metrics
    # ------------------------------------------------------------
    deg_arr = np.array([d for _, d in G.degree()], dtype=float)
    avg_deg_all = float(np.mean(deg_arr)) if deg_arr.size > 0 else float("nan")

    m_edges = G.number_of_edges()
    density_val = (2.0 * m_edges) / (N * (N - 1)) if N > 1 else float("nan")

    clustering_val = nx.average_clustering(G)
    try:
        if nx.is_connected(G):
            path_len_val = nx.average_shortest_path_length(G)
        else:
            largest_cc = max(nx.connected_components(G), key=len)
            path_len_val = nx.average_shortest_path_length(G.subgraph(largest_cc))
    except Exception:
        path_len_val = np.nan

    def gini_coefficient(x: np.ndarray, eps: float = 1e-12) -> float:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return float("nan")
        x = np.maximum(x, 0.0)
        s = x.sum()
        if s <= eps:
            return 0.0
        x_sorted = np.sort(x)
        n = x_sorted.size
        idx = np.arange(1, n + 1, dtype=float)
        return float((2.0 * np.sum(idx * x_sorted) / (n * s)) - (n + 1.0) / n)

    degree_gini_val = gini_coefficient(deg_arr)

    try:
        from networkx.algorithms.community import greedy_modularity_communities, modularity
        comms = list(greedy_modularity_communities(G))
        modularity_val = float(modularity(G, comms)) if len(comms) > 0 else float("nan")
    except Exception:
        modularity_val = float("nan")

    # ------------------------------------------------------------
    # Influencer pool by eigenvector centrality (ALWAYS compute) ✅ 유지
    # ------------------------------------------------------------
    n_inf = max(1, int(N * cfg.influencer_ratio))

    used_selector = "eigenvector"
    try:
        evc = nx.eigenvector_centrality(G, max_iter=5000, tol=1e-6)
        influencer_nodes = sorted(evc, key=evc.get, reverse=True)[:n_inf]
        avg_evc_inf = float(np.mean([evc[n] for n in influencer_nodes])) if influencer_nodes else float("nan")
    except nx.PowerIterationFailedConvergence:
        used_selector = "degree_fallback"
        degrees = dict(G.degree())
        influencer_nodes = sorted(degrees, key=degrees.get, reverse=True)[:n_inf]
        avg_evc_inf = float("nan")

    avg_deg_inf = float(np.mean(deg_arr[influencer_nodes])) if influencer_nodes else float("nan")

    # ---------- 📌 여기부터 snapshot 설정 추가 ----------
    # x=0.55, Control, k=16, rep=0, 네 개 네트워크만 snapshot 저장
    snapshot_enabled = (
        abs(cfg.x - 0.55) < 1e-9
        and inf_mode == "Control"
        and avg_k_target == 16
        and rep == 0
        and kind in ("BA", "CP", "RGG", "DCSBM")
    )

    # 저장할 시점 (simulate_one 안에서 사용하는 t 인덱스 기준; 0~T-1)
    snapshot_steps = {0, 10, 25, 50}  # T=1000일 때 마지막은 999

    snapshot_rows = []
    inf_set = set(influencer_nodes)
    # ---------- 📌 snapshot 설정 끝 ----------

    # ------------------------------------------------------------
    # init states
    # ------------------------------------------------------------
    m0 = rng.uniform(cfg.m_lo, cfg.m_hi, size=N)
    w = rng.uniform(cfg.w0_lo, cfg.w0_hi, size=N)

    rho = rng.beta(cfg.rho_a, cfg.rho_b, size=N)
    eta = rng.beta(cfg.eta_a, cfg.eta_b, size=N)
    gamma = rng.beta(cfg.gamma_a, cfg.gamma_b, size=N)

    y0 = fuzzy_y(cfg.x, m0, w)
    mu = y0.copy()

    # entropy (init)
    H_w_init = shannon_entropy_hist(w, bins=30)
    H_w_init_norm = shannon_entropy_hist_norm(w, bins=30)
    H_mu_init = shannon_entropy_hist(mu, bins=30)
    H_mu_init_norm = shannon_entropy_hist_norm(mu, bins=30)

    # ------------------------------------------------------------
    # influencer behavior application (ONLY if with_inf)
    # ------------------------------------------------------------
    if with_inf:
        if inf_mode == "Mono":
            for node in influencer_nodes:
                mu[node] = cfg.inf_mu_mono
                w[node] = cfg.inf_w

                # 🟢 수정: 아주 완고하지만 업데이트는 조금 허용
                rho[node]   = rho[node]   * cfg.inf_rho_scale
                eta[node]   = eta[node]   * cfg.inf_eta_scale
                gamma[node] = gamma[node] * cfg.inf_gamma_scale

        elif inf_mode == "Bi":
            half = n_inf // 2
            low_nodes = influencer_nodes[:half]
            high_nodes = influencer_nodes[half:]

            for node in low_nodes:
                mu[node] = cfg.inf_mu_low
                w[node] = cfg.inf_w
                rho[node]   = rho[node]   * cfg.inf_rho_scale
                eta[node]   = eta[node]   * cfg.inf_eta_scale
                gamma[node] = gamma[node] * cfg.inf_gamma_scale

            for node in high_nodes:
                mu[node] = cfg.inf_mu_high
                w[node] = cfg.inf_w
                rho[node]   = rho[node]   * cfg.inf_rho_scale
                eta[node]   = eta[node]   * cfg.inf_eta_scale
                gamma[node] = gamma[node] * cfg.inf_gamma_scale

    # ------------------------------------------------------------
    # run_id includes sweep params (kept for compatibility, but x fixed)
    # ------------------------------------------------------------
    run_id = (
        f"{kind}_k{avg_k_target}_rep{rep}_"
        f"x{cfg.x:.2f}_r{cfg.influencer_ratio:.3f}_inf{inf_mode}"
    )

    ts_data = []
    d_prev = np.zeros(N, dtype=float)

    # ------------------------------------------------------------
    # sim loop
    # ------------------------------------------------------------
    for t in range(T):
        mu_prev = mu.copy()
        y = fuzzy_y(cfg.x, mu_prev, w)

        sum_y = np.zeros(N, dtype=float)
        sum_y2 = np.zeros(N, dtype=float)

        np.add.at(sum_y, src, y[dst])
        np.add.at(sum_y2, src, y[dst] ** 2)

        mask = deg > 0
        ybar = np.zeros(N, dtype=float)
        varN = np.zeros(N, dtype=float)
        ybar[mask] = sum_y[mask] / deg[mask]
        varN[mask] = np.maximum(0.0, (sum_y2[mask] / deg[mask]) - ybar[mask] ** 2)

        y_soc = (1.0 - rho) * y + rho * ybar
        mu = (1.0 - gamma) * mu_prev + gamma * y_soc

        # mismatch + smoothing
        d_raw = np.abs(y_soc - mu_prev)
        if cfg.d_smooth <= 0.0:
            d_sm = d_raw
        else:
            d_sm = (1.0 - cfg.d_smooth) * d_prev + cfg.d_smooth * d_raw

        delta_d = d_sm - d_prev

        # ------------------------------------------------------------
        # Width update (REVERTED): competitive form inside eta bracket
        #   w_update_term = w_floor + alpha_dd*Δd + beta_var*VarN
        #   w <- (1-eta)*w + eta*w_update_term
        # ------------------------------------------------------------
        w_update_term = cfg.w_floor + cfg.alpha_dd * delta_d + cfg.beta_var * varN
        w = (1.0 - eta) * w + eta * w_update_term
        w = np.clip(w, cfg.w_min, cfg.w_max)

        d_prev = d_sm

        if (t % timeseries_stride) == 0 or t == (T - 1):
            H_w_t = shannon_entropy_hist(w, bins=30)
            H_w_t_norm = shannon_entropy_hist_norm(w, bins=30)
            H_mu_t = shannon_entropy_hist(mu, bins=30)
            H_mu_t_norm = shannon_entropy_hist_norm(mu, bins=30)

            ts_data.append(
                {
                    "run_id": run_id,
                    "t": int(t),

                    # condition labels
                    "inf_mode": inf_mode,
                    "with_inf": bool(with_inf),
                    "x": float(cfg.x),
                    "influencer_ratio": float(cfg.influencer_ratio),

                    # moments
                    "var_m": float(np.var(mu)),
                    "mean_m": float(np.mean(mu)),
                    "var_w": float(np.var(w)),
                    "mean_w": float(np.mean(w)),

                    # entropies
                    "H_w": float(H_w_t),
                    "H_w_norm": float(H_w_t_norm),
                    "H_m": float(H_mu_t),
                    "H_m_norm": float(H_mu_t_norm),
                }
            )

        # ---------- 📌 여기 snapshot 저장 코드 추가 ----------
        if snapshot_enabled and t in snapshot_steps:
            for i in range(N):
                snapshot_rows.append(
                    {
                        "net_type": kind,
                        "avg_k_target": int(avg_k_target),
                        "rep": int(rep),
                        "x": float(cfg.x),
                        "inf_mode": inf_mode,
                        "t": int(t),

                        "i": int(i),
                        "mu": float(mu[i]),
                        "w": float(w[i]),
                        "is_influencer": bool(i in inf_set),
                    }
                )
        # ---------- 📌 snapshot 저장 코드 끝 ----------

    # entropy (final)
    H_w_final = shannon_entropy_hist(w, bins=30)
    H_w_final_norm = shannon_entropy_hist_norm(w, bins=30)
    H_mu_final = shannon_entropy_hist(mu, bins=30)
    H_mu_final_norm = shannon_entropy_hist_norm(mu, bins=30)

    summary = {
        "run_id": run_id,
        "net_type": kind,
        "avg_k_target": int(avg_k_target),
        "rep": int(rep),

        # sweep params (x fixed but kept)
        "x": float(cfg.x),
        "influencer_ratio": float(cfg.influencer_ratio),

        # condition
        "inf_mode": inf_mode,
        "with_inf": bool(with_inf),

        # network descriptives
        "density": float(density_val),
        "avg_deg_all": float(avg_deg_all),
        "degree_gini": float(degree_gini_val),
        "clustering": float(clustering_val),
        "path_length": float(path_len_val),
        "modularity": float(modularity_val),

        # connectivity diagnostics
        "n_components": int(n_components),
        "largest_cc_size": int(largest_cc_size),
        "gcc_ratio": float(gcc_ratio),

        # influencer pool descriptives
        "inf_selector": used_selector,
        "n_inf": int(n_inf),
        "avg_deg_inf": float(avg_deg_inf),
        "avg_evc_inf": float(avg_evc_inf),

        # final moments
        "mean_m_final": float(np.mean(mu)),
        "var_m_final": float(np.var(mu)),
        "mean_w_final": float(np.mean(w)),
        "var_w_final": float(np.var(w)),

        # entropies
        "H_w_init": float(H_w_init),
        "H_w_init_norm": float(H_w_init_norm),
        "H_w_final": float(H_w_final),
        "H_w_final_norm": float(H_w_final_norm),

        "H_m_init": float(H_mu_init),
        "H_m_init_norm": float(H_mu_init_norm),
        "H_m_final": float(H_mu_final),
        "H_m_final_norm": float(H_mu_final_norm),
    }

    # ---------- 📌 snapshot_rows 있으면 CSV로 저장 ----------
    if snapshot_enabled and len(snapshot_rows) > 0:
        df_snap = pd.DataFrame(snapshot_rows)
        fname = f"out/snapshot_x{cfg.x:.2f}_k{avg_k_target}_rep{rep}_{kind}_{inf_mode}.csv"
        df_snap.to_csv(fname, index=False)
    # ---------- 📌 snapshot 저장 끝 ----------

    return summary, ts_data


def _simulate_one_star(args):
    kind, avg_k_target, rep, inf_mode, base_seed, cfg = args
    try:
        return simulate_one(kind, avg_k_target, rep, inf_mode, base_seed, cfg)
    except Exception as e:
        # run_id는 simulate_one과 동일 규칙으로 만들어서 추적 가능하게
        run_id = (
            f"{kind}_k{avg_k_target}_rep{rep}_"
            f"x{cfg.x:.2f}_r{cfg.influencer_ratio:.3f}_inf{inf_mode}"
        )
        err_summary = {
            "run_id": run_id,
            "net_type": kind,
            "avg_k_target": int(avg_k_target),
            "rep": int(rep),
            "x": float(cfg.x),
            "influencer_ratio": float(cfg.influencer_ratio),
            "inf_mode": str(inf_mode),
            "with_inf": bool(str(inf_mode) != "Control"),
            "error": f"{type(e).__name__}: {e}",
        }
        return err_summary, []   # ✅ 항상 (dict, list) 형태 유지


def main():
    os.makedirs("out", exist_ok=True)

    # base settings
    N, T, reps = 1000, 1000, 50

    avg_ks = [4, 8, 12, 16, 20, 24, 32, 40, 48]
    net_types = ["BA", "CP", "RGG", "DCSBM"]
    inf_modes = ["Control", "Mono", "Bi"]

    # ------------------------------------------------------------
    # MAIN:
    #   - influencer_ratio fixed at 1%
    #   - x has TWO levels: 0.55 and 0.10
    # ------------------------------------------------------------
    x_levels = [0.45, 0.55, 0.65]
    base_seed = 12345

    jobs = []
    for x_val in x_levels:
        cfg = RunConfig(N=N, T=T, x=float(x_val), influencer_ratio=0.01)

        for kind in net_types:
            for k in avg_ks:
                for rep in range(reps):
                    for inf_mode in inf_modes:
                        # NOTE: base_seed is the same across x levels.
                        # This makes networks/initial states identical across x,
                        # enabling paired comparison across x (recommended).
                        jobs.append((kind, k, rep, inf_mode, base_seed, cfg))

    print(f"시뮬레이션 시작 (총 {len(jobs)} 작업)...")
    results = []

    with mp.Pool(processes=mp.cpu_count()) as pool:
        it = pool.imap_unordered(_simulate_one_star, jobs, chunksize=10)
        for res in tqdm(it, total=len(jobs), desc="Progress"):
            results.append(res)

    print("파일 저장 중...")

    summaries_ok = []
    summaries_err = []
    all_ts = []

    for summary, ts_data in results:
        # summary는 dict 보장(위 wrapper 덕분)
        if "error" in summary and summary["error"]:
            summaries_err.append(summary)
        else:
            summaries_ok.append(summary)

        if ts_data:  # 빈 리스트면 skip
            all_ts.extend(ts_data)

    # 정상 결과
    pd.DataFrame(summaries_ok).to_csv("out/results_summary.csv", index=False)
    pd.DataFrame(all_ts).to_csv("out/results_timeseries.csv", index=False)

    # 에러 로그(있을 때만)
    if len(summaries_err) > 0:
        pd.DataFrame(summaries_err).to_csv("out/results_errors.csv", index=False)

    print(f"완료! summary={len(summaries_ok)}, ts={len(all_ts)}, errors={len(summaries_err)}")

if __name__ == "__main__":
    main()