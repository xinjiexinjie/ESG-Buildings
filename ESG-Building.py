from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
import math
import itertools
import os
import matplotlib.pyplot as plt

PolicyVector = Tuple[int, int, int, int]  # (I, F, P, C)

# =========================
# 1) Config
# =========================

@dataclass
class ModelConfig:
    # Population & time
    n_agents: int = 600   # 600--800
    n_steps: int = 60     # 60--80

    # Network (Small-world, degree-preserving)
    ws_k: int = 10
    ws_p_rewire: float = 0.08

    # Income groups
    income_shares: Tuple[float, float, float] = (0.35, 0.45, 0.20)
    income_levels: Tuple[float, float, float] = (1.0, 1.8, 3.0)

    # Baseline energy
    base_energy_mean: float = 1.0
    base_energy_sd: float = 0.25

    # Tech economics (single source of truth)
    adopt_cost_base: float = 2.8
    adopt_energy_reduction: float = 0.12

    # Price and shock (resilience)
    energy_unit_price: float = 0.12
    shock_step: int = 30
    shock_duration: int = 10
    shock_multiplier: float = 1.8

    # Decision and learning
    decision_temperature: float = 0.95
    base_learning_rate: float = 0.10
    feedback_learning_boost: float = 0.16
    belief_noise_sd: float = 0.10
    feedback_noise_sd: float = 0.05

    # F improves action certainty (lower temp)
    feedback_reduces_temperature: float = 0.15

    # Social influence
    base_social_weight: float = 0.45
    participation_social_boost: float = 0.25
    neighbor_sample: int = 10

    # Participation (coordination) economics
    participation_cost: float = 0.01
    participation_cost_reduction: float = 0.10

    # Incentive
    subsidy_rate: float = 0.25

    # Means-tested support (distributional correction)
    means_test_strength: float = 0.35   # 0=no targeting; 0.35 moderate; 0.6 strong
    low_income_credit_boost: float = 0.20  # extra installment line boost for low-income

    # Compliance (baseline)
    compliance_penalty: float = 0.10
    compliance_min_standard: float = 0.03

    # Admin costs
    compliance_admin_cost_per_step: float = 0.02
    participation_admin_cost_per_step: float = 0.01
    feedback_admin_cost_per_step: float = 0.008

    # Enforcement & fines
    enforcement_prob: float = 0.25
    enforcement_strength: float = 1.0
    enforcement_cost_per_case: float = 0.05
    fine_per_noncompliance: float = 0.08
    enforcement_capacity: float = 1.0

    # whether fines hit household welfare accounts
    fines_affect_households: bool = True

    # Emissions factor
    emission_factor: float = 0.55

    # Social indicators
    affordability_threshold: float = 0.10

    # Adoption frictions
    hassle_cost_mean: float = 0.28
    hassle_cost_sd: float = 0.08
    taste_sd: float = 0.10

    # initial belief uncertainty so F can matter
    belief_init_sd: float = 0.12

    # Shock recovery dynamics: exponential decay after shock
    shock_decay_tau: float = 4.0
    shock_floor_multiplier: float = 1.0

    # Wealth / cashflow dynamics
    income_flow_per_step: float = 0.12
    consumption_share: float = 0.70
    saving_rate_base: float = 0.10
    feedback_saving_boost: float = 0.06
    max_debt_ratio: float = 0.20
    interest_rate: float = 0.01

    # (F) information makes people value long-run more + reduces perceived friction
    feedback_reduces_hassle: float = 0.30
    npv_horizon_base: int = 12
    npv_horizon_feedback: int = 18
    npv_discount_base: float = 0.03
    npv_discount_feedback: float = 0.02

    # (P) collective-action threshold (switch-like coordination)
    collective_threshold: float = 0.35
    collective_slope: float = 10.0
    groupbuy_discount: float = 0.20
    groupbuy_extra_social: float = 0.25

    # (C) tightening standard + escalating penalty (path dependence)
    standard_ramp_rate: float = 0.0015
    standard_max: float = 0.14
    penalty_escalation: float = 0.015
    enforcement_target_bias: float = 0.4

    # =========================
    # Robustness A - Installment financing
    # =========================
    enable_installment_financing: bool = True
    installment_extra_debt_ratio: float = 0.35
    debt_hard_cap_ratio: float = 1.20
    debt_repayment_share: float = 0.35
    installment_friction: float = 0.05

    # =========================
    # Robustness B - Replacement / renovation window
    # =========================
    enable_replacement_window: bool = True
    replacement_window_prob: float = 0.012
    replacement_cost_discount: float = 0.55
    replacement_window_duration: int = 3

    income_group_labels: Tuple[str, str, str] = ("low", "mid", "high")
# =========================
# 2) Network (degree-preserving small-world)
# =========================

def degree_preserving_small_world(n: int, k: int, p: float, rng: np.random.Generator) -> List[List[int]]:
    """
    Degree-preserving small-world network construction:
      1) Start from a regular ring lattice with degree k (k must be even).
      2) Perform n_swaps edge swaps (double-edge rewiring) to introduce shortcuts
         while preserving every node's degree exactly.
    Constraints enforced:
      - no self-loops
      - no multi-edges (duplicate connections)
      - swap only if all 4 endpoints are distinct
    This yields a small-world-like topology with unchanged degree distribution.
    """
    if k % 2 != 0:
        raise ValueError("ws_k must be even.")

    adj = [set() for _ in range(n)]
    half = k // 2
    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            adj[i].add(j)
            adj[j].add(i)

    m_edges = n * k // 2
    n_swaps = int(max(1, p * m_edges))

    def sample_edge():
        u = int(rng.integers(0, n))
        if not adj[u]:
            return None
        v = int(rng.choice(list(adj[u])))
        if u == v:
            return None
        return (u, v) if u < v else (v, u)

    swaps_done = 0
    tries = 0
    max_tries = n_swaps * 50

    while swaps_done < n_swaps and tries < max_tries:
        tries += 1
        e1 = sample_edge()
        e2 = sample_edge()
        if e1 is None or e2 is None:
            continue
        a, b = e1
        c, d = e2

        if len({a, b, c, d}) < 4:
            continue

        new1 = (a, d) if a < d else (d, a)
        new2 = (c, b) if c < b else (b, c)

        if new1[0] == new1[1] or new2[0] == new2[1]:
            continue
        if new1[1] in adj[new1[0]] or new2[1] in adj[new2[0]]:
            continue

        adj[a].remove(b); adj[b].remove(a)
        adj[c].remove(d); adj[d].remove(c)

        x, y = new1
        adj[x].add(y); adj[y].add(x)
        x, y = new2
        adj[x].add(y); adj[y].add(x)

        swaps_done += 1

    return [sorted(list(s)) for s in adj]


def watts_strogatz_graph(n: int, k: int, p: float, rng: np.random.Generator) -> List[List[int]]:
    return degree_preserving_small_world(n, k, p, rng)


# =========================
# 3) Agent state
# =========================

@dataclass
class AgentState:
    income_group: int
    income: float
    base_energy: float
    adopted: bool
    belief_saving: float
    hassle: float
    taste: float
    wealth: float
    debt: float
    noncomp_count: int

    replacement_timer: int
    used_borrow_for_adoption: int
    used_extra_installment_line: int


def agent_vector(a: AgentState, cfg: ModelConfig) -> np.ndarray:
    """
    Agent state vector (for SI / reproducibility):
      [income_group, income, base_energy, adopted,
       belief_saving, hassle, taste, wealth, debt, noncomp_count,
       replacement_timer, used_borrow_for_adoption, used_extra_installment_line]
    Notes:
      - adopted is cast to {0,1}
      - all monetary values are in 'income-normalized units' consistent with cfg.income_levels
    """
    return np.array([
        a.income_group,
        a.income,
        a.base_energy,
        int(a.adopted),
        a.belief_saving,
        a.hassle,
        a.taste,
        a.wealth,
        a.debt,
        a.noncomp_count,
        a.replacement_timer,
        a.used_borrow_for_adoption,
        a.used_extra_installment_line,
    ], dtype=float)


def init_agents(cfg: ModelConfig, rng: np.random.Generator) -> List[AgentState]:
    n = cfg.n_agents
    groups = rng.choice([0, 1, 2], size=n, p=np.array(cfg.income_shares) / np.sum(cfg.income_shares))
    incomes = np.array([cfg.income_levels[g] for g in groups], dtype=float)

    base_energy = rng.normal(cfg.base_energy_mean, cfg.base_energy_sd, size=n)
    base_energy = np.clip(base_energy, 0.15, None)

    adopted0 = rng.random(n) < 0.08

    true_save = cfg.adopt_energy_reduction
    belief = rng.normal(true_save, cfg.belief_init_sd, size=n)
    belief = np.clip(belief, 0.02, 0.60)

    hassle = rng.normal(cfg.hassle_cost_mean, cfg.hassle_cost_sd, size=n)
    hassle = np.clip(hassle, 0.0, None)
    taste = rng.normal(0.0, cfg.taste_sd, size=n)

    # --- revised wealth initialization: weaker income-to-wealth elasticity ---
    # (reduces structural adoption gap while preserving heterogeneity)
    wealth_mean = 0.45 * incomes + 0.20
    sigma_w = 0.25
    mu_w = np.log(wealth_mean) - 0.5 * (sigma_w ** 2)
    wealth0 = rng.lognormal(mean=mu_w, sigma=sigma_w, size=n)
    debt0 = np.zeros(n, dtype=float)
    noncomp0 = np.zeros(n, dtype=int)

    rep_timer0 = np.zeros(n, dtype=int)
    borrow0 = np.zeros(n, dtype=int)
    extra0 = np.zeros(n, dtype=int)

    return [
        AgentState(
            int(groups[i]),
            float(incomes[i]),
            float(base_energy[i]),
            bool(adopted0[i]),
            float(belief[i]),
            float(hassle[i]),
            float(taste[i]),
            float(wealth0[i]),
            float(debt0[i]),
            int(noncomp0[i]),
            int(rep_timer0[i]),
            int(borrow0[i]),
            int(extra0[i]),
        )
        for i in range(n)
    ]


def summarize_initialization(agents: List[AgentState], cfg: ModelConfig) -> pd.DataFrame:
    df = pd.DataFrame([{
        "income_group": a.income_group,
        "income": a.income,
        "base_energy": a.base_energy,
        "adopted0": int(a.adopted),
        "belief_saving0": a.belief_saving,
        "hassle": a.hassle,
        "taste": a.taste,
        "wealth0": a.wealth,
        "debt0": a.debt,
    } for a in agents])
    out = df.describe(percentiles=[.1,.25,.5,.75,.9]).T
    out["cfg_base_energy_mean"] = cfg.base_energy_mean
    out["cfg_base_energy_sd"] = cfg.base_energy_sd
    out["cfg_belief_init_sd"] = cfg.belief_init_sd
    return out.reset_index().rename(columns={"index":"var"})


# =========================
# 4) Helpers
# =========================

def sigmoid(x: float) -> float:
    x = max(min(x, 50.0), -50.0)
    return 1.0 / (1.0 + math.exp(-x))


def gini(x: np.ndarray) -> float:
    x = np.array(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    if np.allclose(x, 0):
        return 0.0
    x = np.sort(x)
    n = x.size
    cumx = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n)


def adoption_clustering(adj: List[List[int]], adopted: np.ndarray) -> float:
    overall = float(np.mean(adopted))
    if overall in (0.0, 1.0):
        return 0.0
    adopted_nodes = np.where(adopted)[0]
    if adopted_nodes.size == 0:
        return 0.0

    neigh_rates = []
    for i in adopted_nodes:
        neigh = adj[i]
        if neigh:
            # ✅ key fix: ensure numpy interprets as fancy indexing list, not multi-axis tuple
            neigh_idx = list(neigh)
            neigh_rates.append(float(np.mean(adopted[neigh_idx])))

    if not neigh_rates:
        return 0.0
    return float(np.mean(neigh_rates) - overall)


def group_adoption_gap(agents: List[AgentState], adopted: np.ndarray) -> float:
    groups = np.array([a.income_group for a in agents], dtype=int)
    low = adopted[groups == 0]
    high = adopted[groups == 2]
    if low.size == 0 or high.size == 0:
        return float("nan")
    return float(np.mean(high) - np.mean(low))


def coordination_switch(local_rate: float, thr: float, slope: float) -> float:
    z = slope * (local_rate - thr)
    z = max(min(z, 50.0), -50.0)
    return 1.0 / (1.0 + math.exp(-z))

def clamp_debt(a: AgentState, cfg: ModelConfig):
    """
    Hard debt constraint:
      debt_t ∈ [0, debt_hard_cap_ratio * income]
    Applied after interest accrual, repayments, borrowing for adoption, and fine borrowing.
    """
    cap = cfg.debt_hard_cap_ratio * a.income
    a.debt = float(min(max(a.debt, 0.0), cap))


# =========================
# 4.5) Network sanity check (for SI)
# =========================

def _avg_local_clustering(adj: List[List[int]]) -> float:
    n = len(adj)
    neigh_sets = [set(nei) for nei in adj]
    clust = []
    for i in range(n):
        nei = adj[i]
        k = len(nei)
        if k < 2:
            continue
        links = 0
        for a_idx in range(k):
            a = nei[a_idx]
            for b_idx in range(a_idx + 1, k):
                b = nei[b_idx]
                if b in neigh_sets[a]:
                    links += 1
        clust.append(2.0 * links / (k * (k - 1)))
    return float(np.mean(clust)) if clust else float("nan")


def _bfs_distances(adj: List[List[int]], src: int) -> np.ndarray:
    n = len(adj)
    dist = -np.ones(n, dtype=int)
    dist[src] = 0
    q = [src]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        du = dist[u] + 1
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = du
                q.append(v)
    return dist


def _avg_shortest_path_length(adj: List[List[int]], rng: np.random.Generator, n_sources: int = 60) -> float:
    n = len(adj)
    n_sources = int(min(max(2, n_sources), n))
    sources = rng.choice(np.arange(n), size=n_sources, replace=False)

    all_d = []
    for s in sources:
        dist = _bfs_distances(adj, int(s))
        dd = dist[dist > 0]
        if dd.size > 0:
            all_d.append(dd.astype(float))
    if not all_d:
        return float("nan")
    return float(np.mean(np.concatenate(all_d)))


def network_sanity_check(
    adj: List[List[int]],
    cfg: ModelConfig,
    out_dir: str,
    prefix: str = "network",
    seed: int = 123,
    bfs_sources: int = 60,
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    n = len(adj)
    degrees = np.array([len(nei) for nei in adj], dtype=int)

    seen = np.zeros(n, dtype=bool)
    comp_sizes = []
    for i in range(n):
        if seen[i]:
            continue
        dist = _bfs_distances(adj, i)
        comp = dist >= 0
        size = int(np.sum(comp))
        comp_sizes.append(size)
        seen |= comp
    lcc = int(max(comp_sizes)) if comp_sizes else 0
    lcc_share = float(lcc / n) if n > 0 else float("nan")

    clustering = _avg_local_clustering(adj)
    aspl = _avg_shortest_path_length(adj, rng=rng, n_sources=bfs_sources)

    stats = {
        "n_nodes": n,
        "target_k": cfg.ws_k,
        "ws_p_rewire": cfg.ws_p_rewire,
        "mean_degree": float(np.mean(degrees)),
        "sd_degree": float(np.std(degrees)),
        "min_degree": int(np.min(degrees)) if n > 0 else np.nan,
        "max_degree": int(np.max(degrees)) if n > 0 else np.nan,
        "avg_local_clustering": float(clustering),
        "avg_shortest_path_length_sampled": float(aspl),
        "bfs_sources": int(bfs_sources),
        "lcc_share": float(lcc_share),
        "n_components": int(len(comp_sizes)),
    }
    df_stats = pd.DataFrame([stats])
    df_stats.to_csv(os.path.join(out_dir, f"{prefix}_stats.csv"), index=False)

    if np.isfinite(lcc_share) and lcc_share < 0.99:
        print(f"[WARN] LCC share < 0.99: {lcc_share:.3f} (prefix={prefix})")

    plt.figure(figsize=(6.6, 4.2))
    plt.hist(degrees, bins=np.arange(degrees.min(), degrees.max() + 2) - 0.5)
    plt.xlabel("Degree")
    plt.ylabel("Count of nodes")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_degree_hist.png"), dpi=300, bbox_inches="tight")
    plt.close()

    target = int(np.argmin(np.abs(degrees - np.mean(degrees))))
    dist = _bfs_distances(adj, target)
    dpos = dist[dist > 0]
    plt.figure(figsize=(6.6, 4.2))
    if dpos.size > 0:
        plt.hist(dpos, bins=np.arange(dpos.min(), dpos.max() + 2) - 0.5)
    plt.xlabel("Shortest-path distance from representative node")
    plt.ylabel("Count of nodes")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{prefix}_bfs_distance_hist.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return df_stats

# =========================
# 4.6) Table S1: One-table network diagnostics (ring vs SW vs random)
# =========================

def _ring_lattice_adj(n: int, k: int) -> List[List[int]]:
    """Deterministic ring lattice with degree k (k must be even)."""
    if k % 2 != 0:
        raise ValueError("ws_k must be even.")
    adj = [set() for _ in range(n)]
    half = k // 2
    for i in range(n):
        for d in range(1, half + 1):
            j = (i + d) % n
            adj[i].add(j)
            adj[j].add(i)
    return [sorted(list(s)) for s in adj]


def make_network_table_s1(
    cfg: ModelConfig,
    out_dir: str,
    seed: int = 2026,
    bfs_sources: int = 80,
    sw_p: Optional[float] = None,
    random_p_multiplier: float = 12.0,
    prefix: str = "tableS1_network",
    export_latex: bool = True,
) -> pd.DataFrame:
    """
    Create ONE paper-ready table:
      1) ring lattice (p=0)
      2) degree-preserving small-world (swap-rate p=cfg.ws_p_rewire or sw_p)
      3) degree-preserving randomized counterpart (same algo but larger swap-rate)

    Exports:
      - {out_dir}/{prefix}.csv
      - {out_dir}/{prefix}.tex (optional)

    Notes:
      - 'p' here is swap-rate scalar in your edge-swap procedure (not classic WS rewire prob).
      - L is sampled avg shortest path length (BFS from sampled sources).
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    p_sw = cfg.ws_p_rewire if sw_p is None else float(sw_p)
    p_rand = float(min(1.0, max(0.0, p_sw * random_p_multiplier)))

    # --- Build three graphs ---
    adj_ring = _ring_lattice_adj(cfg.n_agents, cfg.ws_k)
    # Use independent RNG streams for reproducibility
    rng_sw = np.random.default_rng(seed + 1)
    rng_rand = np.random.default_rng(seed + 2)

    adj_sw = degree_preserving_small_world(cfg.n_agents, cfg.ws_k, p_sw, rng_sw)
    adj_rand = degree_preserving_small_world(cfg.n_agents, cfg.ws_k, p_rand, rng_rand)

    def _stats(adj: List[List[int]], label: str, p_used: float) -> Dict[str, float]:
        n = len(adj)
        degrees = np.array([len(nei) for nei in adj], dtype=int)

        # components / LCC share
        seen = np.zeros(n, dtype=bool)
        comp_sizes = []
        for i in range(n):
            if seen[i]:
                continue
            dist = _bfs_distances(adj, i)
            comp = dist >= 0
            size = int(np.sum(comp))
            comp_sizes.append(size)
            seen |= comp
        lcc = int(max(comp_sizes)) if comp_sizes else 0
        lcc_share = float(lcc / n) if n > 0 else float("nan")

        C = _avg_local_clustering(adj)
        L = _avg_shortest_path_length(adj, rng=np.random.default_rng(seed + 123), n_sources=bfs_sources)

        return {
            "Network": label,
            "n": n,
            "k_target": cfg.ws_k,
            "mean_degree": float(np.mean(degrees)),
            "sd_degree": float(np.std(degrees)),
            "min_degree": int(np.min(degrees)) if n > 0 else np.nan,
            "max_degree": int(np.max(degrees)) if n > 0 else np.nan,
            "swap_rate_p": float(p_used),
            "lcc_share": float(lcc_share),
            "avg_local_clustering_C": float(C),
            "avg_shortest_path_L": float(L),
            "bfs_sources": int(bfs_sources),
        }

    s_ring = _stats(adj_ring, "Ring lattice (p=0)", 0.0)
    s_sw = _stats(adj_sw, f"Degree-preserving SW (p={p_sw:.3f})", p_sw)
    s_rand = _stats(adj_rand, f"Degree-preserving random (p={p_rand:.3f})", p_rand)

    df = pd.DataFrame([s_ring, s_sw, s_rand])

    # --- small-world evidence relative to randomized counterpart ---
    # Use rand as reference for ratios
    Crand = float(df.loc[df["Network"].str.contains("random"), "avg_local_clustering_C"].iloc[0])
    Lrand = float(df.loc[df["Network"].str.contains("random"), "avg_shortest_path_L"].iloc[0])

    df["C_over_Crand"] = df["avg_local_clustering_C"] / (Crand + 1e-12)
    df["L_over_Lrand"] = df["avg_shortest_path_L"] / (Lrand + 1e-12)
    df["small_worldness_S"] = df["C_over_Crand"] / (df["L_over_Lrand"] + 1e-12)

    # Save CSV
    csv_path = os.path.join(out_dir, f"{prefix}.csv")
    df.to_csv(csv_path, index=False)


    return df

# =========================
# 5) Price trajectory
# =========================

def energy_price_at_t(cfg: ModelConfig, t: int) -> float:
    base = cfg.energy_unit_price
    shock_start = cfg.shock_step
    shock_end = cfg.shock_step + cfg.shock_duration

    if shock_start <= t < shock_end:
        return base * cfg.shock_multiplier

    if t >= shock_end:
        floor = cfg.shock_floor_multiplier
        peak = cfg.shock_multiplier
        tau = max(cfg.shock_decay_tau, 1e-6)
        dt = t - shock_end
        mult = floor + (peak - floor) * math.exp(-dt / tau)
        return base * mult

    return base


# =========================
# 6) Core step
# =========================

def step(
    agents: List[AgentState],
    adj: List[List[int]],
    cfg: ModelConfig,
    policy: PolicyVector,
    t: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    I, F, P, C = policy
    n = len(agents)

    # -------------------------
    # localize frequently-used cfg fields (faster than cfg.xxx in hot loops)
    # -------------------------
    neighbor_sample = int(cfg.neighbor_sample)
    adopt_red = float(cfg.adopt_energy_reduction)
    subsidy_rate = float(cfg.subsidy_rate)
    decision_temp0 = float(cfg.decision_temperature)
    base_lr = float(cfg.base_learning_rate)
    lr_boost = float(cfg.feedback_learning_boost)
    belief_noise = float(cfg.belief_noise_sd)
    feedback_noise = float(cfg.feedback_noise_sd)
    temp_reduce = float(cfg.feedback_reduces_temperature)
    base_social_w = float(cfg.base_social_weight)
    part_social_boost = float(cfg.participation_social_boost)
    part_cost = float(cfg.participation_cost)
    part_cost_red = float(cfg.participation_cost_reduction)
    groupbuy_disc = float(cfg.groupbuy_discount)
    groupbuy_extra_social = float(cfg.groupbuy_extra_social)
    coll_thr = float(cfg.collective_threshold)
    coll_slope = float(cfg.collective_slope)

    hassle_red = float(cfg.feedback_reduces_hassle)
    inst_friction = float(cfg.installment_friction)

    npv_h_base = int(cfg.npv_horizon_base)
    npv_h_F = int(cfg.npv_horizon_feedback)
    npv_r_base = float(cfg.npv_discount_base)
    npv_r_F = float(cfg.npv_discount_feedback)

    max_debt_ratio = float(cfg.max_debt_ratio)
    debt_hard_cap_ratio = float(cfg.debt_hard_cap_ratio)
    inst_extra_ratio = float(cfg.installment_extra_debt_ratio)

    # -------------------------
    # cache adjacency as numpy array (once per process, keyed by id(adj))
    # NOTE: degree-preserving => each node degree approx fixed (k)
    # -------------------------
    if not hasattr(step, "_adj_cache"):
        step._adj_cache = {}

    # ✅ prevent unbounded growth when many different adj objects are used (e.g., sensitivity draws)
    if len(step._adj_cache) > 32:
        step._adj_cache.clear()

    key_adj = id(adj)
    adj_np = step._adj_cache.get(key_adj)

    if adj_np is None:
        # ragged -> object array; but since degrees are fixed, we can store as 2D int array
        k = max(len(nei) for nei in adj)
        adj_np = np.full((n, k), -1, dtype=int)
        for i in range(n):
            nei = adj[i]
            adj_np[i, :len(nei)] = np.array(nei, dtype=int)
        step._adj_cache[key_adj] = adj_np

    # -------------------------
    # arrays derived from agents (build once per call, but avoid duplicates)
    # -------------------------
    adopted_prev = np.fromiter((a.adopted for a in agents), dtype=bool, count=n)
    beliefs_prev = np.fromiter((a.belief_saving for a in agents), dtype=float, count=n)

    incomes = np.fromiter((a.income for a in agents), dtype=float, count=n)
    base_energy_arr = np.fromiter((a.base_energy for a in agents), dtype=float, count=n)
    groups = np.fromiter((a.income_group for a in agents), dtype=int, count=n)

    # -------------------------
    # admin cost
    # -------------------------
    admin_cost = 0.0
    if F:
        admin_cost += cfg.feedback_admin_cost_per_step * n
    if P:
        admin_cost += cfg.participation_admin_cost_per_step * n
    if C:
        admin_cost += cfg.compliance_admin_cost_per_step * n

    price = energy_price_at_t(cfg, t)

    # -------------------------
    # Wealth / debt update (same logic, but vector-friendly inputs)
    # -------------------------
    income_flow = cfg.income_flow_per_step * incomes
    essential = cfg.consumption_share * income_flow

    energy_prev = base_energy_arr * (1.0 - adopt_red * adopted_prev.astype(float))
    bill_prev = energy_prev * price

    for i, a in enumerate(agents):
        a.debt = max(0.0, a.debt * (1.0 + cfg.interest_rate))
        clamp_debt(a, cfg)

        disposable = income_flow[i] - essential[i] - bill_prev[i]

        if disposable > 0 and a.debt > 0:
            pay = min(a.debt, cfg.debt_repayment_share * disposable)
            a.debt -= pay
            disposable -= pay
            clamp_debt(a, cfg)

        save_rate = cfg.saving_rate_base + (cfg.feedback_saving_boost if F else 0.0)
        if disposable > 0:
            a.wealth = max(0.0, a.wealth + disposable * save_rate)
        else:
            a.wealth = max(0.0, a.wealth)

    # -------------------------
    # Replacement window dynamics (unchanged)
    # -------------------------
    if cfg.enable_replacement_window:
        dur = max(1, int(cfg.replacement_window_duration))
        for a in agents:
            if a.adopted:
                a.replacement_timer = 0
                continue
            if a.replacement_timer <= 0:
                if rng.random() < cfg.replacement_window_prob:
                    a.replacement_timer = dur

    # =========================================================
    # ✅ Key speedup: pre-sample neighbor indices once per step
    # =========================================================
    # sample size s = min(k, neighbor_sample), no replace.
    # Since k typically == neighbor_sample == 10, this becomes a fast permutation.
    k = adj_np.shape[1]
    s = min(k, neighbor_sample)

    # For each i, pick s columns from 0..k-1 without replacement
    # Use argsort on random keys (fast enough at n<=800, k<=14)
    rkeys = rng.random((n, k))
    cols = np.argpartition(rkeys, kth=s-1, axis=1)[:, :s]  # n x s
    neigh_ids = np.take_along_axis(adj_np, cols, axis=1)   # n x s (node ids)

    # compute neighbor adoption rate for each i on this sample
    # neigh_ids may contain -1 (if ragged), guard:
    valid = neigh_ids >= 0
    neigh_adopt = np.zeros((n, s), dtype=float)
    neigh_adopt[valid] = adopted_prev[neigh_ids[valid]].astype(float)
    # rate = mean over valid positions
    denom = np.maximum(valid.sum(axis=1), 1)
    neigh_rate = neigh_adopt.sum(axis=1) / denom  # shape (n,)

    # -------------------------
    # Belief updating (same formula, but use neigh_rate)
    # -------------------------
    lr = base_lr + (lr_boost if F else 0.0)
    noise_sd = feedback_noise if F else belief_noise

    overall_adopt = float(np.mean(adopted_prev))
    benchmark = adopt_red * (0.75 + 0.25 * overall_adopt)

    # signal per i
    signal = adopt_red * (0.85 + 0.30 * neigh_rate)
    if F:
        signal = 0.55 * signal + 0.45 * benchmark
    signal = signal + rng.normal(0.0, noise_sd, size=n)
    signal = np.clip(signal, 0.02, 0.60)

    new_beliefs = (1.0 - lr) * beliefs_prev + lr * signal
    new_beliefs = np.clip(new_beliefs, 0.02, 0.60)

    for i, a in enumerate(agents):
        a.belief_saving = float(new_beliefs[i])

    # -------------------------
    # C: ramping minimum standard (unchanged)
    # -------------------------
    min_standard_t = 0.0
    if C:
        min_standard_t = min(cfg.compliance_min_standard + cfg.standard_ramp_rate * t, cfg.standard_max)

    # -------------------------
    # Adoption decision (use neigh_rate; coord if P)
    # -------------------------
    adopted_new = adopted_prev.copy()
    new_adopters = np.zeros(n, dtype=bool)
    new_adopters_borrow = np.zeros(n, dtype=bool)
    new_adopters_extra_line = np.zeros(n, dtype=bool)

    # ✅ public subsidy spend (step-level), accumulate at adoption success
    subsidy_spend = 0.0

    # precompute coord for all i (only if P)
    if P:
        z = coll_slope * (neigh_rate - coll_thr)
        z = np.clip(z, -50.0, 50.0)
        coord = 1.0 / (1.0 + np.exp(-z))
    else:
        coord = np.zeros(n, dtype=float)

    for i, a in enumerate(agents):
        if a.adopted:
            continue

        # --- means-tested subsidy (agent-specific; FIXED) ---
        subsidy_i = 0.0
        if I:
            # income_group: 0 low, 1 mid, 2 high -> g in {0,0.5,1}
            g = float(a.income_group) / 2.0
            # low gets +strength, high gets -strength
            subsidy_i = subsidy_rate * (1.0 + cfg.means_test_strength * (1.0 - 2.0 * g))
            subsidy_i = float(np.clip(subsidy_i, 0.0, 0.80))

        H = npv_h_F if F else npv_h_base
        r = npv_r_F if F else npv_r_base

        one_step_save = price * a.base_energy * a.belief_saving
        npv_benefit = one_step_save * (1.0 - (1.0 + r) ** (-H)) / max(r, 1e-9)
        npv_benefit_norm = npv_benefit / max(a.income, 0.5)

        social_weight = base_social_w
        if P:
            social_weight = base_social_w * (1.0 + part_social_boost * coord[i])
        social = social_weight * float(neigh_rate[i])
        if P:
            social += groupbuy_extra_social * float(coord[i]) * float(neigh_rate[i])

        upfront_cost = cfg.adopt_cost_base * (1.0 - subsidy_i)
        if P:
            unlocked_reduction = part_cost_red * float(coord[i])
            upfront_cost *= (1.0 - unlocked_reduction)
            upfront_cost *= (1.0 - groupbuy_disc * float(coord[i]))

        if cfg.enable_replacement_window and (a.replacement_timer > 0):
            upfront_cost *= (1.0 - cfg.replacement_cost_discount)

        base_credit_limit = max_debt_ratio * a.income
        debt_cap = debt_hard_cap_ratio * a.income
        base_credit_limit = min(base_credit_limit, debt_cap)

        available_base = a.wealth + max(0.0, base_credit_limit - a.debt)

        used_extra_line = False
        if upfront_cost > available_base:
            if not cfg.enable_installment_financing:
                continue
            # --- targeted installment credit: boost low-income extra line ---
            g = float(a.income_group) / 2.0  # 0 low -> 1 high
            extra_mult = 1.0 + cfg.low_income_credit_boost * (1.0 - g)  # low gets more
            extra_credit = inst_extra_ratio * a.income * extra_mult
            credit_limit = min(base_credit_limit + extra_credit, debt_cap)
            available = a.wealth + max(0.0, credit_limit - a.debt)
            if upfront_cost > available:
                continue
            used_extra_line = True
        else:
            available = available_base

        cost = upfront_cost / max(a.income, 0.5)

        friction = a.hassle - a.taste
        if F:
            friction *= (1.0 - hassle_red)
        if used_extra_line:
            friction += inst_friction

        p_cost = part_cost if P else 0.0

        compliance_pen_i = 0.0
        if C:
            compliance_pen_i = cfg.compliance_penalty + cfg.penalty_escalation * a.noncomp_count

        delta_u = (npv_benefit_norm + social - cost - p_cost - friction) - (-compliance_pen_i)

        temp = decision_temp0
        if F:
            temp = max(1e-6, temp * (1.0 - temp_reduce))

        p_adopt = sigmoid(float(delta_u) / max(float(temp), 1e-6))
        if rng.random() < p_adopt:
            adopted_new[i] = True
            new_adopters[i] = True
            new_adopters_extra_line[i] = used_extra_line

            pay_from_wealth = min(a.wealth, upfront_cost)
            a.wealth -= pay_from_wealth
            remaining = upfront_cost - pay_from_wealth

            if remaining > 0:
                room = max(0.0, debt_cap - a.debt)
                borrow = min(remaining, room)
                if borrow > 0:
                    a.debt += borrow
                    clamp_debt(a, cfg)
                    new_adopters_borrow[i] = True

                if borrow + 1e-12 < remaining:
                    adopted_new[i] = False
                    new_adopters[i] = False
                    new_adopters_extra_line[i] = False
                    new_adopters_borrow[i] = False
                    a.wealth += pay_from_wealth
                    continue

                # ✅ only after success (no rollback): accumulate public subsidy spend
            if I:
                subsidy_spend += cfg.adopt_cost_base * subsidy_i

            if new_adopters_borrow[i]:
                a.used_borrow_for_adoption += 1
            if new_adopters_extra_line[i]:
                a.used_extra_installment_line += 1

    for i, a in enumerate(agents):
        a.adopted = bool(adopted_new[i])

    if cfg.enable_replacement_window:
        for a in agents:
            if a.adopted:
                a.replacement_timer = 0
            else:
                if a.replacement_timer > 0:
                    a.replacement_timer -= 1

    # -------------------------
    # Compute energy (vector)
    # -------------------------
    energy = base_energy_arr * (1.0 - adopt_red * adopted_new.astype(float))

    # -------------------------
    # Enforcement & compliance (kept same; minor cleanups only)
    # -------------------------
    enforced = np.zeros(n, dtype=bool)
    enforcement_cost = 0.0
    fine_assessed = 0.0
    fine_collected = 0.0
    fines_paid = 0.0
    fines_unpaid = 0.0
    policy_compliance_rate = float("nan")

    if C and min_standard_t > 0:
        non = ~adopted_new
        base_p = float(np.clip(cfg.enforcement_prob * cfg.enforcement_capacity, 0.0, 1.0))

        factor = 1.0 + cfg.enforcement_target_bias * (1.0 - groups.astype(float) / 2.0)
        p_vec = np.clip(base_p * factor, 0.0, 1.0)

        enforced = non & (rng.random(n) < p_vec)

        energy[enforced] *= (1.0 - min_standard_t * cfg.enforcement_strength)
        policy_compliance_rate = float(np.mean(adopted_new | enforced))

        for i, a in enumerate(agents):
            if adopted_new[i] or enforced[i]:
                a.noncomp_count = max(0, a.noncomp_count - 1)
            else:
                a.noncomp_count += 1

        enforcement_cost = cfg.enforcement_cost_per_case * float(np.sum(enforced))

        noncompliant = non & (~enforced)
        n_noncomp = int(np.sum(noncompliant))
        fine_assessed = cfg.fine_per_noncompliance * float(n_noncomp)

        if cfg.fines_affect_households and n_noncomp > 0:
            for i, a in enumerate(agents):
                if noncompliant[i]:
                    fine = cfg.fine_per_noncompliance

                    pay_w = min(a.wealth, fine)
                    a.wealth -= pay_w
                    rem = fine - pay_w

                    if rem > 0:
                        cap = cfg.debt_hard_cap_ratio * a.income
                        room = max(0.0, cap - a.debt)
                        borrow = min(rem, room)
                        if borrow > 0:
                            a.debt += borrow
                            clamp_debt(a, cfg)
                        rem = rem - borrow

                    paid = fine - rem
                    fine_collected += paid
                    fines_paid += paid
                    fines_unpaid += rem
        else:
            fine_collected = fine_assessed

    total_energy = float(np.sum(energy))
    total_emissions = total_energy * cfg.emission_factor

    burden = (energy * price) / np.maximum(incomes, 1e-6)

    over_burden_share = float(np.mean(burden > cfg.affordability_threshold))
    gini_burden = gini(burden)
    mean_burden = float(np.mean(burden))
    sd_burden = float(np.std(burden))
    social_accept_rate = float(np.mean(burden <= cfg.affordability_threshold))

    adoption_rate = float(np.mean(adopted_new))
    clustering = adoption_clustering(adj, adopted_new)
    gap_hi_lo = group_adoption_gap(agents, adopted_new)

    new_adopters_count = int(np.sum(new_adopters))
    new_adopters_rate = float(new_adopters_count / max(n, 1))
    new_adopters_borrow_count = int(np.sum(new_adopters_borrow))
    new_adopters_extra_count = int(np.sum(new_adopters_extra_line))
    new_adopters_borrow_share = float(new_adopters_borrow_count / max(new_adopters_count, 1))
    new_adopters_extra_share = float(new_adopters_extra_count / max(new_adopters_count, 1))

    # subsidy_spend is accumulated during successful adoptions (agent-level)

    G_budget_cost = float(admin_cost + subsidy_spend + enforcement_cost - fine_collected)
    G_gross_spend = float(admin_cost + subsidy_spend + enforcement_cost)

    return {
        "t": t,
        "price": price,

        "E_total_energy": total_energy,
        "E_total_emissions": total_emissions,

        "S_mean_burden": mean_burden,
        "S_sd_burden": sd_burden,
        "S_over_burden_share": over_burden_share,
        "S_gini_burden": gini_burden,
        "S_social_accept_rate": social_accept_rate,

        "G_adoption_rate": adoption_rate,
        "G_policy_compliance_rate": policy_compliance_rate,
        "G_adoption_clustering": clustering,
        "G_adoption_gap_hi_lo": gap_hi_lo,

        "G_new_adopters_rate": new_adopters_rate,
        "G_new_adopters_count": float(new_adopters_count),
        "G_new_adopters_borrow_share": new_adopters_borrow_share,
        "G_new_adopters_extra_installment_share": new_adopters_extra_share,

        "G_policy_cost": G_budget_cost,
        "G_budget_cost": G_budget_cost,
        "G_gross_spend": G_gross_spend,
        "G_admin_cost": float(admin_cost),
        "G_subsidy_spend": float(subsidy_spend),
        "G_enforcement_cost": float(enforcement_cost),

        "G_fine_assessed": float(fine_assessed),
        "G_fine_income": float(fine_collected),
        "G_fines_paid_by_households": float(fines_paid),
        "G_fines_unpaid": float(fines_unpaid),

        "C_min_standard_t": float(min_standard_t) if C else float("nan"),
    }

# =========================
# 7) Runner
# =========================

def run_one_sim(cfg: ModelConfig, policy: PolicyVector, seed: int, adj: Optional[List[List[int]]] = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    agents = init_agents(cfg, rng)

    # after agents = init_agents(...)
    # init_stats = summarize_initialization(agents, cfg)
    # init_stats.to_csv("init_stats_seed_%d.csv" % seed, index=False)

    if adj is None:
        adj = watts_strogatz_graph(cfg.n_agents, cfg.ws_k, cfg.ws_p_rewire, rng)

    rows = []
    for t in range(cfg.n_steps):
        m = step(agents, adj, cfg, policy, t, rng)
        m.update({
            "seed": seed,
            "policy_I": policy[0],
            "policy_F": policy[1],
            "policy_P": policy[2],
            "policy_C": policy[3],
        })
        rows.append(m)
    return pd.DataFrame(rows)


def paper_subset_9() -> List[PolicyVector]:
    return [
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (1, 1, 0, 0),
        (1, 0, 1, 0),
        (0, 1, 1, 0),
        (1, 1, 1, 1),
    ]


def run_grid(
    cfg: ModelConfig,
    seeds_per_policy: int = 10,
    seed0: int = 1000,
    policies: Optional[List[PolicyVector]] = None,
    adj: Optional[List[List[int]]] = None,
) -> pd.DataFrame:
    """
    ✅ CRN version: for the same rep index, all policies share the same seed.
    This improves cross-policy comparability and reduces Monte Carlo noise.
    """
    if policies is None:
        policies = list(itertools.product([0, 1], repeat=4))

    # common random numbers across policies
    seeds = [int(seed0 + r) for r in range(int(seeds_per_policy))]

    dfs = []
    for pol in policies:
        for rep, seed in enumerate(seeds):
            df = run_one_sim(cfg, pol, seed, adj=adj)
            df["rep"] = int(rep)
            dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


# =========================
# 7.1) FAST: summary-only runner (no long df)
# =========================

CUM_KEYS = [
    "G_budget_cost", "G_gross_spend", "G_admin_cost", "G_subsidy_spend",
    "G_enforcement_cost", "G_fine_income", "G_fine_assessed",
    "G_fines_paid_by_households", "G_fines_unpaid"
]

END_KEYS = ["G_adoption_rate", "E_total_emissions", "S_mean_burden", "S_gini_burden", "S_over_burden_share", "G_adoption_gap_hi_lo"]

def run_one_sim_summary(
    cfg: ModelConfig,
    policy: PolicyVector,
    seed: int,
    adj: List[List[int]],
) -> Dict[str, float]:
    """
    Run one simulation but only return endpoint + cumulative costs (1 row).
    This avoids creating a long time-series DataFrame.
    """
    rng = np.random.default_rng(seed)
    agents = init_agents(cfg, rng)

    cum = {k: 0.0 for k in CUM_KEYS}
    last = None

    for t in range(cfg.n_steps):
        m = step(agents, adj, cfg, policy, t, rng)
        last = m
        for k in CUM_KEYS:
            if k in m:
                cum[k] += float(m[k])

    out = {
        "seed": seed,
        "policy_I": policy[0],
        "policy_F": policy[1],
        "policy_P": policy[2],
        "policy_C": policy[3],
    }

    # endpoint
    for k in END_KEYS:
        out[k] = float(last[k]) if (last is not None and k in last) else np.nan

    # cumulative (match your column naming in sensitivity keep list)
    out["G_budget_cost_cum"] = float(cum["G_budget_cost"])

    # 如果想保留更多 cum 指标，也可以加：
    # out["G_gross_spend_cum"] = float(cum["G_gross_spend"])
    # out["G_admin_cost_cum"]  = float(cum["G_admin_cost"])
    # ... 按需

    return out


def run_grid_summary(
    cfg: ModelConfig,
    policies: List[PolicyVector],
    seeds_per_policy: int,
    seed0: int,
    adj: List[List[int]],
) -> pd.DataFrame:
    """
    ✅ CRN version: for the same rep index, all policies share the same seed.
    Returns one row per (policy, seed).
    """
    s = int(seeds_per_policy)
    seeds = [int(seed0 + r) for r in range(s)]

    rows = []
    for pol in policies:
        for seed in seeds:
            rows.append(run_one_sim_summary(cfg, pol, seed, adj))

    return pd.DataFrame(rows)


# =========================
# 7.2  calibration-lite (REPLACE ALL)  -- FAST VERSION (DROP-IN)
# =========================

import json
import time
import numpy as np
import pandas as pd
from dataclasses import replace
from functools import lru_cache
from typing import Dict, Tuple, Optional

# ---- calibration targets (fit) + validation (check) ----
TARGETS = {
    "G_adoption_rate": (0.10, 0.35),
    "S_mean_burden": (0.04, 0.10),
    "S_over_burden_share": (0.10, 0.30),
}

VALIDATION = {
    "S_gini_burden": (0.15, 0.45),
    "G_adoption_gap_hi_lo": (0.05, 0.40),
}

# 你在校准里真正会用到/写回 cfg 的参数（只存这几个，别存 cfg.__dict__ 全量）
CALIB_PARAM_KEYS = (
    "adopt_cost_base",
    "energy_unit_price",
    "adopt_energy_reduction",
    "hassle_cost_mean",
    "decision_temperature",
    "base_social_weight",
    "max_debt_ratio",
    "debt_hard_cap_ratio",
    # NEW (distributional correction)
    "means_test_strength",
    "low_income_credit_boost",
)

# baseline metrics 需要的 key（median across seeds）
WANT_KEYS = (
    "G_adoption_rate",
    "S_mean_burden",
    "S_over_burden_share",
    "S_gini_burden",
    "G_adoption_gap_hi_lo",
    "E_total_emissions",
)

def interval_penalty(x: float, lo: float, hi: float) -> float:
    if not np.isfinite(x):
        return 1e6
    if x < lo:
        return (lo - x) / max(lo, 1e-6)
    if x > hi:
        return (x - hi) / max(hi, 1e-6)
    return 0.0

def score_cfg(metrics: Dict[str, float], w_targets: float = 1.0, w_valid: float = 0.6) -> float:
    s = 0.0
    for k, (lo, hi) in TARGETS.items():
        s += w_targets * interval_penalty(metrics.get(k, np.nan), lo, hi)
    for k, (lo, hi) in VALIDATION.items():
        s += w_valid * interval_penalty(metrics.get(k, np.nan), lo, hi)
    return float(s)

def _apply_calibration_draw(cfg: ModelConfig, rng: np.random.Generator) -> None:
    """
    仅在这里随机扰动你要校准的参数范围（你原来那套范围照搬）。
    """
    cfg.adopt_cost_base = float(rng.uniform(1.6, 4.2))
    cfg.energy_unit_price = float(rng.uniform(0.08, 0.22))
    cfg.adopt_energy_reduction = float(rng.uniform(0.08, 0.22))

    cfg.hassle_cost_mean = float(rng.uniform(0.05, 0.65))
    cfg.decision_temperature = float(rng.uniform(0.6, 1.6))
    cfg.base_social_weight = float(rng.uniform(0.25, 1.6))

    cfg.max_debt_ratio = float(rng.uniform(0.05, 0.35))
    cfg.debt_hard_cap_ratio = float(rng.uniform(0.8, 1.4))

    cfg.means_test_strength = float(rng.uniform(0.0, 0.7))
    cfg.low_income_credit_boost = float(rng.uniform(0.0, 0.5))
# -------------------------
# ✅ 关键提速：网络缓存（同一 n/k/p/seed 下只建一次）
# -------------------------
@lru_cache(maxsize=64)
def _cached_adj(n_agents: int, ws_k: int, ws_p_rewire: float, adj_seed: int):
    """
    Cached network (immutable): returns tuple-of-tuples to avoid accidental mutation
    that would corrupt cached objects and harm reproducibility.
    """
    rng_net = np.random.default_rng(int(adj_seed))
    adj_list = watts_strogatz_graph(int(n_agents), int(ws_k), float(ws_p_rewire), rng_net)
    return tuple(tuple(nei) for nei in adj_list)

# -------------------------
# ✅ baseline evaluator：summary-only + median (no long df)
# -------------------------
def eval_baseline_metrics(
    cfg: ModelConfig,
    seeds: int = 10,
    seed0: int = 9000,
    adj_seed: int = 2026,
    policy: PolicyVector = (0, 0, 0, 0),
) -> Dict[str, float]:
    """
    Evaluate baseline endpoint metrics under a fixed (cached) network.
    Returns MEDIAN across seeds for WANT_KEYS.
    """
    adj = _cached_adj(cfg.n_agents, cfg.ws_k, float(cfg.ws_p_rewire), int(adj_seed))

    s = int(seeds)
    vals = {k: np.empty(s, dtype=float) for k in WANT_KEYS}

    base = int(seed0)
    for j in range(s):
        seed = base + j
        outj = run_one_sim_summary(cfg, policy, seed, adj)
        for k in WANT_KEYS:
            vals[k][j] = float(outj.get(k, np.nan))

    return {k: float(np.nanmedian(vals[k])) for k in WANT_KEYS}

# -------------------------
# ✅ two-stage calibration with early-stop + timers
# -------------------------
def calibrate_two_stage(
    base_cfg: ModelConfig,
    n_trials_stage1: int = 200,
    seeds_stage1: int = 4,
    top_k: int = 20,
    seeds_stage2: int = 12,
    adj_seed: int = 2026,
    seed0: int = 9000,
    save_prefix: str = "calibration",
    # printing / speed knobs
    stage1_print_every: int = 10,
    early_stop_multiplier: float = 3.0,  # 先跑1个seed粗估，若>best*mult就不补齐剩余seeds
) -> Tuple[pd.DataFrame, ModelConfig]:
    """
    Stage1: random search (coarse), with early-stop to skip bad trials.
    Stage2: evaluate top-K with more seeds.
    Returns df2 (sorted by score) and best_cfg.
    """
    rng = np.random.default_rng(12345)

    # ---- Stage 1 ----
    rows1 = []
    best_score_so_far: Optional[float] = None

    n1 = int(n_trials_stage1)
    for t in range(n1):
        t0 = time.time()

        cfg = ModelConfig(**base_cfg.__dict__)
        _apply_calibration_draw(cfg, rng)

        # 先跑 1 seed 粗估（快），用于 early-stop
        m1 = eval_baseline_metrics(
            cfg,
            seeds=1,
            seed0=int(seed0 + 50 * t),
            adj_seed=int(adj_seed),
            policy=(0, 0, 0, 0),
        )
        sc1 = score_cfg(m1)

        # early-stop：明显差就不补齐剩余seeds
        if best_score_so_far is not None and sc1 > best_score_so_far * float(early_stop_multiplier):
            used_seeds = 1
            m = m1
            sc = float(sc1)
        else:
            used_seeds = int(seeds_stage1)
            m = eval_baseline_metrics(
                cfg,
                seeds=used_seeds,
                seed0=int(seed0 + 50 * t),
                adj_seed=int(adj_seed),
                policy=(0, 0, 0, 0),
            )
            sc = float(score_cfg(m))

        if best_score_so_far is None or sc < best_score_so_far:
            best_score_so_far = float(sc)

        # Stage1：只存必要字段（别存 cfg.__dict__ 全量）
        row = {"trial": int(t), "score": float(sc), "used_seeds": int(used_seeds)}
        for k in CALIB_PARAM_KEYS:
            row[k] = float(getattr(cfg, k))
        for k in WANT_KEYS:
            row[k] = float(m.get(k, np.nan))
        rows1.append(row)

        dt = time.time() - t0
        if (t % int(stage1_print_every) == 0) or (t == n1 - 1):
            print(
                f"[stage1] trial={t:4d}/{n1}  sec={dt:6.2f}  seeds={used_seeds:2d}  "
                f"score={sc:8.4f}  best={best_score_so_far:8.4f}",
                flush=True
            )

    df1 = pd.DataFrame(rows1).sort_values("score").reset_index(drop=True)
    df1.to_csv(f"{save_prefix}_stage1.csv", index=False)

    # ---- Stage 2 ----
    rows2 = []
    k2 = int(top_k)
    for rank, row in df1.head(k2).iterrows():
        t0 = time.time()

        cfg = ModelConfig(**base_cfg.__dict__)
        for k in CALIB_PARAM_KEYS:
            setattr(cfg, k, float(row[k]))

        m = eval_baseline_metrics(
            cfg,
            seeds=int(seeds_stage2),
            seed0=int(seed0 + 99999 + 200 * int(rank)),
            adj_seed=int(adj_seed),
            policy=(0, 0, 0, 0),
        )
        sc = float(score_cfg(m))

        out = {"trial": int(row["trial"]), "stage2_rank": int(rank), "score": float(sc)}
        for k in CALIB_PARAM_KEYS:
            out[k] = float(getattr(cfg, k))
        for k in WANT_KEYS:
            out[k] = float(m.get(k, np.nan))
        rows2.append(out)

        dt = time.time() - t0
        print(f"[stage2] rank={rank:3d}/{k2}  sec={dt:6.2f}  score={sc:8.4f}", flush=True)

    df2 = pd.DataFrame(rows2).sort_values("score").reset_index(drop=True)
    df2.to_csv(f"{save_prefix}_stage2.csv", index=False)

    # ---- build best_cfg ----
    best = df2.iloc[0].to_dict()
    best_cfg = ModelConfig(**base_cfg.__dict__)
    for k in CALIB_PARAM_KEYS:
        setattr(best_cfg, k, float(best[k]))

    with open(f"{save_prefix}_best_cfg.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg.__dict__, f, ensure_ascii=False, indent=2)

    return df2, best_cfg



# =========================
# 8) Summaries
# =========================

def summarize_costs_over_time(df: pd.DataFrame, how: str = "cumulative", agg_over_seeds: str = "mean") -> pd.DataFrame:
    """
    Summarize public cost components by policy.

    IMPORTANT:
      - If df includes multiple seeds (and reps), summing directly across the whole df will
        scale linearly with the number of seeds.
      - This function therefore aggregates costs per (policy, seed) first, then aggregates
        across seeds using `agg_over_seeds` ("mean" or "median").

    Parameters
    ----------
    how : {"cumulative","mean_per_step"}
      cumulative: sum over time within each seed
      mean_per_step: average per step within each seed
    agg_over_seeds : {"mean","median"}
      how to aggregate across seeds after seed-level aggregation
    """
    group_pol = ["policy_I", "policy_F", "policy_P", "policy_C"]
    group_seed = group_pol + (["seed"] if "seed" in df.columns else [])

    cost_cols = [
        "G_budget_cost",
        "G_gross_spend",
        "G_admin_cost",
        "G_subsidy_spend",
        "G_enforcement_cost",
        "G_fine_income",
        "G_fine_assessed",
        "G_fines_paid_by_households",
        "G_fines_unpaid",
    ]
    cost_cols = [c for c in cost_cols if c in df.columns]

    if how == "cumulative":
        seed_level = df.groupby(group_seed)[cost_cols].sum().reset_index()
        seed_level = seed_level.rename(columns={c: f"{c}_cum" for c in cost_cols})
    elif how == "mean_per_step":
        seed_level = df.groupby(group_seed)[cost_cols].mean().reset_index()
        seed_level = seed_level.rename(columns={c: f"{c}_avg" for c in cost_cols})
    else:
        raise ValueError("how must be 'cumulative' or 'mean_per_step'")

    # aggregate across seeds if seed exists
    if "seed" in seed_level.columns:
        metric_cols = [c for c in seed_level.columns if c not in group_pol + ["seed"]]
        if agg_over_seeds == "mean":
            out = seed_level.groupby(group_pol)[metric_cols].mean().reset_index()
        elif agg_over_seeds == "median":
            out = seed_level.groupby(group_pol)[metric_cols].median().reset_index()
        else:
            raise ValueError("agg_over_seeds must be 'mean' or 'median'")
        return out

    return seed_level


def summarize_resilience(df: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    group_cols = ["policy_I", "policy_F", "policy_P", "policy_C"]
    traj = df.groupby(group_cols + ["t"])["S_mean_burden"].mean().reset_index()

    out_rows = []
    for key, sub in traj.groupby(group_cols):
        sub = sub.sort_values("t")
        pre = sub[(sub["t"] >= max(0, cfg.shock_step - 10)) & (sub["t"] < cfg.shock_step)]["S_mean_burden"]
        if pre.empty:
            continue
        pre_mean = float(pre.mean())

        shock = sub[(sub["t"] >= cfg.shock_step) & (sub["t"] < cfg.shock_step + cfg.shock_duration)]["S_mean_burden"]
        peak = float(shock.max()) if not shock.empty else float("nan")
        overshoot = float(peak - pre_mean) if np.isfinite(peak) else float("nan")

        post = sub[sub["t"] >= cfg.shock_step + cfg.shock_duration][["t", "S_mean_burden"]]
        threshold = 1.05 * pre_mean
        rec_t = None
        for _, r in post.iterrows():
            if float(r["S_mean_burden"]) <= threshold:
                rec_t = int(r["t"])
                break

        recovery_time = float(rec_t - (cfg.shock_step + cfg.shock_duration)) if rec_t is not None else float("nan")
        post_vol = float(post["S_mean_burden"].std()) if not post.empty else float("nan")

        out_rows.append({
            "policy_I": key[0],
            "policy_F": key[1],
            "policy_P": key[2],
            "policy_C": key[3],
            "S_pre_burden": pre_mean,
            "S_peak_burden": peak,
            "S_overshoot": overshoot,
            "S_recovery_time": recovery_time,
            "S_post_volatility": post_vol,
        })

    return pd.DataFrame(out_rows)


def summarize_endpoints(df: pd.DataFrame, t_end: Optional[int] = None) -> pd.DataFrame:
    if t_end is None:
        t_end = int(df["t"].max())
    d = df[df["t"] == t_end].copy()
    group_cols = ["policy_I", "policy_F", "policy_P", "policy_C"]
    metrics = [c for c in df.columns if c.startswith(("E_", "S_", "G_", "C_"))]
    return d.groupby(group_cols)[metrics].mean().reset_index()

# =========================
# 8.1 Seed-level summaries for tables (median + IQR)
# =========================

def _iqr_str(x: np.ndarray, digits: int = 3) -> str:
    """Format as median (p25–p75)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return ""
    p25, p50, p75 = np.nanpercentile(x, [25, 50, 75])
    fmt = f"{{:.{digits}f}}"
    return f"{fmt.format(p50)} ({fmt.format(p25)}--{fmt.format(p75)})"


def _policy_label_underscore(I: int, F: int, P: int, C: int) -> str:
    """Match your Table style: I0_F1_P0_C1."""
    return f"I{I}_F{F}_P{P}_C{C}"


def summarize_resilience_seedlevel(df_long: pd.DataFrame, cfg: ModelConfig) -> pd.DataFrame:
    """
    Compute shock resilience metrics per (policy, seed) using S_mean_burden time series:
      - pre-shock mean (window: [shock_step-10, shock_step))
      - peak burden during shock window
      - overshoot = peak - pre
      - recovery_time = first t after shock_end where burden <= 1.05 * pre
      - post_volatility = std of post-shock burden
    Returns one row per (policy, seed).
    """
    group_cols = ["policy_I", "policy_F", "policy_P", "policy_C", "seed"]

    # IMPORTANT: use seed-level trajectory (mean over agents already inside S_mean_burden)
    traj = (df_long
            .groupby(group_cols + ["t"])["S_mean_burden"]
            .mean()
            .reset_index())

    out = []
    shock_start = int(cfg.shock_step)
    shock_end = int(cfg.shock_step + cfg.shock_duration)

    pre_lo = max(0, shock_start - 10)
    pre_hi = shock_start

    for key, sub in traj.groupby(group_cols):
        sub = sub.sort_values("t")

        pre = sub[(sub["t"] >= pre_lo) & (sub["t"] < pre_hi)]["S_mean_burden"]
        if pre.empty:
            continue
        pre_mean = float(pre.mean())

        shock = sub[(sub["t"] >= shock_start) & (sub["t"] < shock_end)]["S_mean_burden"]
        peak = float(shock.max()) if not shock.empty else float("nan")
        overshoot = float(peak - pre_mean) if np.isfinite(peak) else float("nan")

        post = sub[sub["t"] >= shock_end][["t", "S_mean_burden"]]
        threshold = 1.05 * pre_mean

        rec_t = None
        for _, r in post.iterrows():
            if float(r["S_mean_burden"]) <= threshold:
                rec_t = int(r["t"])
                break
        recovery_time = int(rec_t - (cfg.shock_step + cfg.shock_duration)) if rec_t is not None else np.nan

        post_vol = float(post["S_mean_burden"].std()) if not post.empty else float("nan")

        out.append({
            "policy_I": key[0],
            "policy_F": key[1],
            "policy_P": key[2],
            "policy_C": key[3],
            "seed": key[4],
            "S_pre_burden": pre_mean,
            "S_peak_burden": peak,
            "S_overshoot": overshoot,
            "S_recovery_time": recovery_time,
            "S_post_volatility": post_vol,
        })

    return pd.DataFrame(out)


def summarize_resilience_table_median_iqr(df_long: pd.DataFrame, cfg: ModelConfig, digits: int = 3) -> pd.DataFrame:
    """
    Table-ready: median (IQR) across seeds for each policy.
    """
    seed_df = summarize_resilience_seedlevel(df_long, cfg)
    if seed_df.empty:
        return seed_df

    group_cols = ["policy_I", "policy_F", "policy_P", "policy_C"]
    metrics = ["S_pre_burden", "S_peak_burden", "S_overshoot", "S_recovery_time", "S_post_volatility"]

    rows = []
    for key, sub in seed_df.groupby(group_cols):
        row = dict(zip(group_cols, key))
        row["Scenario"] = _policy_label_underscore(*key)
        for m in metrics:
            row[m] = _iqr_str(sub[m].to_numpy(), digits=digits)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)
    # nicer column order for exporting
    return out[["Scenario"] + group_cols + metrics]



def summarize_endpoint_cost_seedlevel(df_long: pd.DataFrame, t_end: Optional[int] = None) -> pd.DataFrame:
    """
    For each (policy, seed):
      - endpoint metrics at t_end (mean over reps; usually 1 rep per seed)
      - cumulative costs over time (sum over t of cost columns)
    Returns one row per (policy, seed).
    """
    if t_end is None:
        t_end = int(df_long["t"].max())

    group_cols = ["policy_I", "policy_F", "policy_P", "policy_C", "seed"]

    # endpoint at t_end
    d_end = df_long[df_long["t"] == t_end].copy()
    metrics_end = [c for c in d_end.columns if c.startswith(("E_", "S_", "G_", "C_"))]

    # remove any purely-identifying columns if present
    drop_like = set(["rep"])
    metrics_end = [c for c in metrics_end if c not in drop_like]

    end_by_seed = (d_end
                   .groupby(group_cols)[metrics_end]
                   .mean()
                   .reset_index())

    # cumulative costs by seed (use the same columns as your cost summary)
    cost_cols = [
        "G_budget_cost",
        "G_gross_spend",
        "G_admin_cost",
        "G_subsidy_spend",
        "G_enforcement_cost",
        "G_fine_income",
        "G_fine_assessed",
        "G_fines_paid_by_households",
        "G_fines_unpaid",
    ]
    cost_cols = [c for c in cost_cols if c in df_long.columns]

    cost_by_seed = (df_long
                    .groupby(group_cols)[cost_cols]
                    .sum()
                    .reset_index()
                    .rename(columns={c: f"{c}_cum" for c in cost_cols}))

    out = end_by_seed.merge(cost_by_seed, on=group_cols, how="left")
    out["Scenario"] = out.apply(
        lambda r: _policy_label_underscore(int(r["policy_I"]), int(r["policy_F"]), int(r["policy_P"]), int(r["policy_C"])),
        axis=1
    )
    return out


def summarize_table_median_iqr(df_seed: pd.DataFrame, digits: int = 3, keep_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Generic: take a seed-level dataframe with policy cols and numeric metrics,
    aggregate across seeds to median (IQR) strings for each policy.
    """
    if df_seed.empty:
        return df_seed

    group_cols = ["policy_I", "policy_F", "policy_P", "policy_C"]
    # choose metrics
    if keep_cols is None:
        metrics = [c for c in df_seed.columns if c not in (group_cols + ["seed", "Scenario"])]
        # keep only numeric-like
        numeric_metrics = []
        for c in metrics:
            if pd.api.types.is_numeric_dtype(df_seed[c]):
                numeric_metrics.append(c)
        metrics = numeric_metrics
    else:
        metrics = keep_cols

    rows = []
    for key, sub in df_seed.groupby(group_cols):
        row = dict(zip(group_cols, key))
        row["Scenario"] = _policy_label_underscore(*key)
        for m in metrics:
            row[m] = _iqr_str(sub[m].to_numpy(), digits=digits)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)
    return out[["Scenario"] + group_cols + metrics]

# -------------------------
# 8.2 Sensitivity: parameter sampler
# -------------------------

def sample_cfg(base: ModelConfig, rng: np.random.Generator) -> ModelConfig:
    """
    Extended global-sensitivity sampler.
    Goal: cover Table S2 "Range tested" in a reproducible, bounded way.

    Design principles:
      - Use explicit ranges for key structural params (k, mu_E, sigma_E, alpha, p0, shock duration),
        because these are commonly reported as absolute ranges in tables.
      - Use multiplicative ranges for strictly-positive behavioural/economic params where relative
        uncertainty is more natural.
      - Clip probabilities into [0,1] and keep model constraints valid:
          * ws_k must be even
          * shock window must fit inside horizon T
    """
    cfg = ModelConfig(**base.__dict__)  # shallow copy

    # -------------------------
    # (A) Population & horizon (optional: keep fixed unless you really want to vary)
    # -------------------------
    # If you want to reflect "600--800" and "60--80" in the table as actually tested, enable:
    # cfg.n_agents = int(rng.integers(600, 801))
    # cfg.n_steps  = int(rng.integers(60, 81))

    # -------------------------
    # (B) Network: degree k and swap intensity p
    # -------------------------
    # k in [6,14], must be even
    k_draw = int(rng.integers(6, 15))   # 6..14 inclusive
    if k_draw % 2 == 1:
        k_draw += 1 if k_draw < 14 else -1
    cfg.ws_k = int(np.clip(k_draw, 6, 14))

    # swap intensity p in [0.00, 0.20] (table-style absolute range)
    cfg.ws_p_rewire = float(np.clip(rng.uniform(0.00, 0.20), 0.0, 1.0))

    # -------------------------
    # (C) Baseline energy distribution (mu_E, sigma_E)
    # -------------------------
    cfg.base_energy_mean = float(rng.uniform(0.8, 1.2))
    cfg.base_energy_sd   = float(rng.uniform(0.15, 0.35))

    # -------------------------
    # (D) Tech & price fundamentals
    # -------------------------
    # Upfront cost base C0 in [1.0, 3.5]
    cfg.adopt_cost_base = float(rng.uniform(1.0, 3.5))

    # Technical reduction alpha in [0.08, 0.25]
    cfg.adopt_energy_reduction = float(rng.uniform(0.08, 0.25))

    # Base energy price p0 in [0.08, 0.20]
    cfg.energy_unit_price = float(rng.uniform(0.08, 0.20))

    # -------------------------
    # (E) Shock & recovery (m, Δt, tau_s)
    # -------------------------
    # Shock multiplier m in [1.2, 2.5]
    cfg.shock_multiplier = float(rng.uniform(1.2, 2.5))

    # Shock duration Δt in [5, 15]
    cfg.shock_duration = int(rng.integers(5, 16))

    # Recovery constant tau_s in [2, 8]
    cfg.shock_decay_tau = float(rng.uniform(2.0, 8.0))

    # Ensure shock window fits within horizon:
    # keep shock_step as base unless it violates; otherwise move it earlier.
    shock_end = int(cfg.shock_step + cfg.shock_duration)
    if shock_end >= cfg.n_steps:
        # place shock so it ends before the last 10% of the horizon (buffer for recovery)
        buffer = max(5, int(0.10 * cfg.n_steps))
        latest_start = max(0, cfg.n_steps - buffer - cfg.shock_duration)
        cfg.shock_step = int(np.clip(cfg.shock_step, 0, latest_start))

    # -------------------------
    # (F) Learning / decision (table-like ranges)
    # -------------------------
    # Learning rate λ0 in [0.05, 0.25]
    cfg.base_learning_rate = float(rng.uniform(0.05, 0.25))

    # Learning boost Δλ in [0.05, 0.25]
    cfg.feedback_learning_boost = float(rng.uniform(0.05, 0.25))

    # Belief noise σ_b in [0.05, 0.20]
    cfg.belief_noise_sd = float(rng.uniform(0.05, 0.20))

    # Belief noise under F in [0.02, 0.10]
    cfg.feedback_noise_sd = float(rng.uniform(0.02, 0.10))

    # Decision temperature T_dec in [0.4, 1.6]
    cfg.decision_temperature = float(rng.uniform(0.4, 1.6))

    # Temp reduction δ_T in [0.05, 0.30]
    cfg.feedback_reduces_temperature = float(rng.uniform(0.05, 0.30))

    # -------------------------
    # (G) Social influence (table-like ranges)
    # -------------------------
    # Social weight ω in [0.3, 1.5]
    cfg.base_social_weight = float(rng.uniform(0.3, 1.5))

    # Participation social boost Δω_P in [0.10, 0.60]
    cfg.participation_social_boost = float(rng.uniform(0.10, 0.60))

    # neighbor_sample typically fixed; leave as is.

    # -------------------------
    # (H) Policy levers: subsidies, participation costs, compliance, enforcement, fines
    # -------------------------
    # Subsidy rate σ in [0.10, 0.50] (and clip to [0,0.8] just to be safe)
    cfg.subsidy_rate = float(np.clip(rng.uniform(0.10, 0.50), 0.0, 0.8))

    # Participation cost c_P in [0.00, 0.03]
    cfg.participation_cost = float(np.clip(rng.uniform(0.00, 0.03), 0.0, None))

    # Participation cost reduction δ_C in [0.05, 0.25]
    cfg.participation_cost_reduction = float(np.clip(rng.uniform(0.05, 0.25), 0.0, 1.0))

    # Compliance penalty Π0 in [0.05, 0.20]
    cfg.compliance_penalty = float(np.clip(rng.uniform(0.05, 0.20), 0.0, None))

    # Standard base s0 in [0.00, 0.05]
    cfg.compliance_min_standard = float(np.clip(rng.uniform(0.00, 0.05), 0.0, 1.0))

    # Standard ramp ρ in [0.001, 0.004]
    cfg.standard_ramp_rate = float(rng.uniform(0.001, 0.004))

    # Standard max s̄ in [0.10, 0.25]
    cfg.standard_max = float(rng.uniform(0.10, 0.25))

    # Enforcement probability p_e in [0.10, 0.60]
    cfg.enforcement_prob = float(np.clip(rng.uniform(0.10, 0.60), 0.0, 1.0))

    # Fine per noncompliance f in [0.03, 0.15]
    cfg.fine_per_noncompliance = float(np.clip(rng.uniform(0.03, 0.15), 0.0, None))

    # -------------------------
    # (I) Optional: keep “robustness switches” fixed unless you want to test them too
    # -------------------------
    # cfg.enable_installment_financing = bool(rng.integers(0, 2))
    # cfg.enable_replacement_window    = bool(rng.integers(0, 2))

    return cfg


def evaluate_one_cfg(
    cfg: ModelConfig,
    policies: List[PolicyVector],
    seeds_per_policy: int,
    seed0: int,
    adj_seed: int = 2026,
) -> pd.DataFrame:
    # network per cfg draw
    rng_net = np.random.default_rng(adj_seed)
    adj = watts_strogatz_graph(cfg.n_agents, cfg.ws_k, cfg.ws_p_rewire, rng_net)

    # ✅ FAST: no long df
    df_seed = run_grid_summary(cfg, policies, seeds_per_policy, seed0, adj)

    keep = ["G_adoption_rate", "E_total_emissions", "S_mean_burden", "S_gini_burden", "G_budget_cost_cum"]
    keep = [c for c in keep if c in df_seed.columns]
    return df_seed[["policy_I", "policy_F", "policy_P", "policy_C", "seed"] + keep]


def rank_stability(df_seed: pd.DataFrame) -> pd.DataFrame:
    """
    For each outcome metric, compute which scenario is best (top-1) under each cfg draw.
    Assumes df_seed contains one cfg draw worth of seed-level rows (policy x seed).
    We'll aggregate across seeds first (mean), then rank policies.
    """
    group_pol = ["policy_I","policy_F","policy_P","policy_C"]
    pol_mean = df_seed.groupby(group_pol).mean(numeric_only=True).reset_index()

    # define direction: + means higher is better, - means lower is better
    direction = {
        "G_adoption_rate": +1,
        "E_total_emissions": -1,
        "S_mean_burden": -1,
        "S_gini_burden": -1,
        "G_budget_cost_cum": -1,
    }

    out = []
    for m, sgn in direction.items():
        if m not in pol_mean.columns:
            continue
        pol_mean["_score"] = sgn * pol_mean[m]
        best = pol_mean.sort_values("_score", ascending=False).iloc[0]
        out.append({
            "metric": m,
            "best_policy": f"I{int(best.policy_I)}F{int(best.policy_F)}P{int(best.policy_P)}C{int(best.policy_C)}"
        })
    return pd.DataFrame(out)

from concurrent.futures import ProcessPoolExecutor, as_completed
import os

def _one_draw_worker(
    d: int,
    base_cfg: ModelConfig,
    policies: List[PolicyVector],
    seeds_per_policy: int,
    seed0: int,
    adj_seed_base: int = 2026,
) -> pd.DataFrame:
    """
    One draw = one sampled cfg + all (policy, seeds) evaluations + winners table.
    IMPORTANT: cfg sampling must be deterministic per draw.
    """
    # ✅ 每个 draw 自己的 RNG，保证并行/串行一致（给定 d）
    rng = np.random.default_rng(42 + d)
    cfg_d = sample_cfg(base_cfg, rng)

    # network seed: keep deterministic per draw (可固定，也可随 draw 变化)
    adj_seed = adj_seed_base + d  # 如果你想每个 draw 网络也跟着变，就用 +d
    # 如果你希望网络不随 draw 变（更稳），就用 adj_seed = adj_seed_base

    df_seed = evaluate_one_cfg(cfg_d, policies, seeds_per_policy, seed0 + d * 999, adj_seed=adj_seed)
    winners = rank_stability(df_seed)
    winners["draw"] = d
    return winners

def run_global_sensitivity(
    base_cfg: ModelConfig,
    n_draws: int = 200,
    seeds_per_policy: int = 4,
    seed0: int = 10000,
    policies: Optional[List[PolicyVector]] = None,
) -> pd.DataFrame:
    if policies is None:
        policies = paper_subset_9()

    rng = np.random.default_rng(42)
    rows = []
    for d in range(n_draws):
        cfg_d = sample_cfg(base_cfg, rng)
        df_seed = evaluate_one_cfg(cfg_d, policies, seeds_per_policy, seed0 + d*999)
        winners = rank_stability(df_seed)
        winners["draw"] = d
        rows.append(winners)
    return pd.concat(rows, ignore_index=True)

def run_global_sensitivity_parallel(
    base_cfg: ModelConfig,
    n_draws: int = 200,
    seeds_per_policy: int = 4,
    seed0: int = 10000,
    policies: Optional[List[PolicyVector]] = None,
    max_workers: Optional[int] = None,
    adj_seed_base: int = 2026,
) -> pd.DataFrame:
    if policies is None:
        policies = paper_subset_9()

    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 2) - 1)

    outs = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [
            ex.submit(
                _one_draw_worker,
                d, base_cfg, policies, seeds_per_policy, seed0, adj_seed_base
            )
            for d in range(n_draws)
        ]
        for fut in as_completed(futs):
            outs.append(fut.result())

    return pd.concat(outs, ignore_index=True)

def summarize_winner_frequency(winners: pd.DataFrame) -> pd.DataFrame:
    return (winners
            .groupby(["metric","best_policy"])
            .size()
            .reset_index(name="count")
            .sort_values(["metric","count"], ascending=[True, False]))


# =========================
# 8.5) Figures (FIXED)
# =========================

def policy_label(I: int, F: int, P: int, C: int) -> str:
    return f"I{I}F{F}P{P}C{C}"


def policy_pretty_label(lab: str) -> str:
    """
    Paper-friendly labels (Scheme C).
    Works for paper_subset_9() scenarios.
    """
    name_map = {
        "I0F0P0C0": "Baseline",
        "I1F0P0C0": "I only",
        "I0F1P0C0": "F only",
        "I0F0P1C0": "P only",
        "I0F0P0C1": "C only",
        "I1F1P0C0": "I+F",
        "I1F0P1C0": "I+P",
        "I0F1P1C0": "F+P",
        "I1F1P1C1": "I+F+P+C",
    }
    return name_map.get(lab, lab)


def add_shock_markers(ax, cfg, mode="lines", show=True):
    if not show or mode == "none":
        return

    s = int(cfg.shock_step)
    e = int(cfg.shock_step + cfg.shock_duration)

    if mode in ("shade", "both"):
        ax.axvspan(s, e, alpha=0.10, zorder=0)
    if mode in ("lines", "both"):
        ax.axvline(s, linestyle="--", linewidth=1.0)
        ax.axvline(e, linestyle="--", linewidth=1.0)


def median_iqr_trajectories(df_long: pd.DataFrame) -> pd.DataFrame:
    df = df_long.copy()
    df["policy_label"] = df.apply(
        lambda r: policy_label(int(r["policy_I"]), int(r["policy_F"]), int(r["policy_P"]), int(r["policy_C"])),
        axis=1
    )

    metrics = [
        "E_total_emissions",
        "E_total_energy",
        "S_mean_burden",
        "S_over_burden_share",
        "S_gini_burden",
        "G_adoption_rate",
        "G_adoption_gap_hi_lo",
        "G_policy_compliance_rate",
        "G_new_adopters_rate",
        "G_budget_cost",
        "G_gross_spend",
        "G_admin_cost",
        "G_subsidy_spend",
        "G_enforcement_cost",
        "G_fine_income",
        "G_fine_assessed",
        "G_fines_paid_by_households",
        "G_fines_unpaid",
    ]
    metrics = [m for m in metrics if m in df.columns]

    def q25(x): return np.nanpercentile(x, 25)
    def q50(x): return np.nanpercentile(x, 50)
    def q75(x): return np.nanpercentile(x, 75)

    agg_dict = {}
    for m in metrics:
        agg_dict[f"{m}_p25"] = (m, q25)
        agg_dict[f"{m}_p50"] = (m, q50)
        agg_dict[f"{m}_p75"] = (m, q75)

    out = (df.groupby(["policy_label", "t"])
             .agg(**agg_dict)
             .reset_index())
    return out


def save_timeseries_with_band(
    df_traj: pd.DataFrame,
    cfg,
    y: str,
    ylabel: str,
    outpath: str,
    labels: list,
    show_shock=True,
    shock_mode="lines",
    drawstyle="default",
    legend_outside=False,

    inset_xlim=None,
    inset_ylim=None,
    inset_loc="upper left",

    show_band=True,
    band_alpha=0.18,

    show_markers=True,
    markevery=2,
    markersize=3.2,

    smooth_window: int = 1,
):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))

    has_band = all(f"{y}_{s}" in df_traj.columns for s in ("p25", "p50", "p75"))

    def _smooth(arr: np.ndarray, w: int) -> np.ndarray:
        if w is None or int(w) <= 1:
            return arr
        w = int(w)
        s = pd.Series(arr)
        return s.rolling(window=w, center=True, min_periods=1).mean().to_numpy()

    ds = None if (drawstyle is None or drawstyle == "default") else drawstyle

    for lab in labels:
        sub = df_traj[df_traj["policy_label"] == lab].sort_values("t")
        if sub.empty:
            continue
        t = sub["t"].to_numpy()

        marker = "o" if show_markers else None
        pretty_lab = policy_pretty_label(lab)

        if has_band:
            y50 = sub[f"{y}_p50"].to_numpy()
            y25 = sub[f"{y}_p25"].to_numpy()
            y75 = sub[f"{y}_p75"].to_numpy()

            y50s = _smooth(y50, smooth_window)
            y25s = _smooth(y25, smooth_window)
            y75s = _smooth(y75, smooth_window)

            ax.plot(
                t, y50s, label=pretty_lab,
                linewidth=1.7,
                marker=marker,
                markevery=markevery,
                markersize=markersize,
                drawstyle=ds
            )

            if show_band:
                ax.fill_between(t, y25s, y75s, alpha=band_alpha)
        else:
            yy = sub[y].to_numpy()
            yys = _smooth(yy, smooth_window)

            # ✅ 修复：这里必须是 label=pretty_lab，不能把 pretty_lab 当 format string
            ax.plot(
                t, yys, label=pretty_lab,
                linewidth=1.7,
                marker=marker,
                markevery=markevery,
                markersize=markersize,
                drawstyle=ds
            )

    add_shock_markers(ax, cfg, mode=shock_mode, show=show_shock)

    # ✅ 论文版 X 轴名
    ax.set_xlabel("Simulation time (t)")
    ax.set_ylabel(ylabel)

    if legend_outside:
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0)
        fig.subplots_adjust(right=0.78)
    else:
        ax.legend(fontsize=8)

    if inset_xlim is not None:
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        axins = inset_axes(ax, width="42%", height="45%", loc=inset_loc, borderpad=1.0)

        for lab in labels:
            sub = df_traj[df_traj["policy_label"] == lab].sort_values("t")
            if sub.empty:
                continue
            t = sub["t"].to_numpy()

            if has_band:
                y50 = _smooth(sub[f"{y}_p50"].to_numpy(), smooth_window)
                axins.plot(t, y50, linewidth=1.1, drawstyle=ds)
                if show_band:
                    y25 = _smooth(sub[f"{y}_p25"].to_numpy(), smooth_window)
                    y75 = _smooth(sub[f"{y}_p75"].to_numpy(), smooth_window)
                    axins.fill_between(t, y25, y75, alpha=band_alpha)
            else:
                yy = _smooth(sub[y].to_numpy(), smooth_window)
                axins.plot(t, yy, linewidth=1.1, drawstyle=ds)

        axins.set_xlim(inset_xlim)
        if inset_ylim is not None:
            axins.set_ylim(inset_ylim)
        axins.grid(False)

    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_tradeoff_scatter(df_end: pd.DataFrame, x: str, y: str, outpath: str):
    df = df_end.copy()
    df["policy_label"] = df.apply(
        lambda r: policy_label(int(r["policy_I"]), int(r["policy_F"]), int(r["policy_P"]), int(r["policy_C"])),
        axis=1
    )

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.scatter(df[x], df[y])

    # --- Add right padding so labels won't hit the right frame ---
    xmin, xmax = float(df[x].min()), float(df[x].max())
    xpad = 0.06 * (xmax - xmin + 1e-12)  # 6% padding
    ax.set_xlim(xmin - 0.02 * (xmax - xmin + 1e-12), xmax + xpad)

    ymin, ymax = float(df[y].min()), float(df[y].max())
    ypad = 0.04 * (ymax - ymin + 1e-12)
    ax.set_ylim(ymin - 0.02 * (ymax - ymin + 1e-12), ymax + ypad)

    # annotate with adaptive alignment to avoid overflow
    xr = ax.get_xlim()
    for _, r in df.iterrows():
        lab_raw = str(r["policy_label"])
        lab = policy_pretty_label(lab_raw)
        x0, y0 = float(r[x]), float(r[y])

        # if point is in the right half, align text to the right (so it goes leftwards)
        is_right = x0 > (xr[0] + xr[1]) / 2.0
        ha = "right" if is_right else "left"
        dx = -4 if is_right else 4

        ax.annotate(
            lab, (x0, y0),
            fontsize=8,
            xytext=(dx, 2),
            textcoords="offset points",
            ha=ha,
            va="center",
            clip_on=True
        )

    ax.set_xlabel("Aggregate emissions at simulation end")
    ax.set_ylabel("Gini coefficient of energy burden")

    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_cost_breakdown_over_time(df_long: pd.DataFrame, outpath: str, how: str = "cumulative"):
    d = df_long.copy()
    d["policy_label"] = d.apply(
        lambda r: policy_label(int(r["policy_I"]), int(r["policy_F"]), int(r["policy_P"]), int(r["policy_C"])),
        axis=1
    )

    cols = ["G_budget_cost", "G_gross_spend", "G_admin_cost", "G_subsidy_spend", "G_enforcement_cost", "G_fine_income", "G_fine_assessed"]
    cols = [c for c in cols if c in d.columns]

    if how == "cumulative":
        g = d.groupby("policy_label")[cols].sum().reset_index().sort_values("policy_label")
        ylab = "Cumulative public budget cost"
    elif how == "mean_per_step":
        g = d.groupby("policy_label")[cols].mean().reset_index().sort_values("policy_label")
        ylab = "Public budget cost per period"
    else:
        raise ValueError("how must be 'cumulative' or 'mean_per_step'")

    # ✅ xticks 用 pretty labels
    x = np.arange(len(g))
    xt = [policy_pretty_label(lab) for lab in g["policy_label"].tolist()]

    plt.figure(figsize=(7.6, 4.2))
    plt.bar(x, g["G_budget_cost"])
    plt.xticks(x, xt, rotation=45, ha="right")
    plt.xlabel("Policy scenario")
    plt.ylabel(ylab)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def make_paper_figures(df_long: pd.DataFrame, df_end: pd.DataFrame, df_res: pd.DataFrame, cfg, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    key_labels = [
        "I0F0P0C0",
        "I1F0P0C0",
        "I0F1P0C0",
        "I0F0P1C0",
        "I0F0P0C1",
        "I1F1P0C0",
        "I1F0P1C0",
        "I0F1P1C0",
        "I1F1P1C1",
    ]

    traj = median_iqr_trajectories(df_long)

    # Fig1: adoption (stock)
    save_timeseries_with_band(
        traj, cfg,
        y="G_adoption_rate",
        ylabel="Adoption share",
        outpath=os.path.join(out_dir, "Fig1_adoption_timeseries_key.png"),
        labels=key_labels,
        show_shock=False,
        shock_mode="none",
        drawstyle="default",
        show_markers=True,
        markevery=2,
        legend_outside=False,
        inset_xlim=None
    )

    # Fig1b: new adopters (flow)
    save_timeseries_with_band(
        traj, cfg,
        y="G_new_adopters_rate",
        ylabel="New adoption rate per period",
        outpath=os.path.join(out_dir, "Fig1b_new_adopters_timeseries_key.png"),
        labels=key_labels,
        show_shock=False,
        shock_mode="none",
        drawstyle="default",
        show_markers=True,
        markevery=1,
        legend_outside=True,
        inset_xlim=(0, 8),
        inset_loc="upper right"
    )

    # Fig2: emissions
    save_timeseries_with_band(
        traj, cfg,
        y="E_total_emissions",
        ylabel="Aggregate emissions per period",
        outpath=os.path.join(out_dir, "Fig2_emissions_timeseries_key.png"),
        labels=key_labels,
        show_shock=False,
        shock_mode="none",
        drawstyle="default",
        show_markers=True,
        markevery=2,
        legend_outside=False,
        inset_xlim=None
    )

    # Fig3: burden (shock window meaningful)
    save_timeseries_with_band(
        traj, cfg,
        y="S_mean_burden",
        ylabel="Average household energy burden",
        outpath=os.path.join(out_dir, "Fig3_burden_timeseries_key.png"),
        labels=key_labels,
        show_shock=True,
        shock_mode="both",
        drawstyle="default",
        show_markers=True,
        markevery=2,
        legend_outside=False,
        inset_xlim=None
    )

    # Fig4: trade-off scatter
    save_tradeoff_scatter(
        df_end, x="E_total_emissions", y="S_gini_burden",
        outpath=os.path.join(out_dir, "Fig4_tradeoff_emissions_vs_gini_endpoint.png")
    )

    # Fig5: cumulative budget cost bar
    save_cost_breakdown_over_time(
        df_long, os.path.join(out_dir, "Fig5_budget_cost_cumulative_bar.png"),
        how="cumulative"
    )


# =========================
# 9) Example usage
# =========================
if __name__ == "__main__":
    import time

    t_all = time.time()

    def _tick(tag, t0):
        dt = time.time() - t0
        print(f"[TIMER] {tag}: {dt:.2f}s")
        return time.time()

    # =========================
    # A) Base config (rough prior)
    # =========================
    cfg0 = ModelConfig(
        n_agents=600,
        n_steps=60,
        ws_k=10,
        ws_p_rewire=0.08,
        shock_step=30,
        shock_duration=10,
        shock_multiplier=1.8,
        replacement_window_duration=3,
        debt_hard_cap_ratio=1.20,
    )

    # =========================
    # B) Calibration-lite FIRST (two-stage)
    # =========================
    t0 = time.time()
    df_cal, cfg_cal = calibrate_two_stage(
        base_cfg=cfg0,
        n_trials_stage1=1000,
        seeds_stage1=4,
        top_k=100,
        seeds_stage2=12,
        adj_seed=2026,
        seed0=9000,
        save_prefix="calibration"
    )
    t0 = _tick("Calibration (two-stage)", t0)

    print(df_cal.head(10))
    best = df_cal.iloc[0]
    print("Best score:", float(best["score"]))
    print("Best metrics:", {k: float(best[k]) for k in [
        "G_adoption_rate", "S_mean_burden", "S_over_burden_share",
        "S_gini_burden", "G_adoption_gap_hi_lo"
    ] if k in df_cal.columns})

    cfg = cfg_cal

    # =========================
    # C) Fixed network (use calibrated cfg)
    # =========================
    rng_net = np.random.default_rng(2026)
    adj_fixed = watts_strogatz_graph(cfg.n_agents, cfg.ws_k, cfg.ws_p_rewire, rng_net)

    # (optional) network diagnostics for SI
    network_sanity_check(
        adj=adj_fixed,
        cfg=cfg,
        out_dir="figures_network_check",
        prefix="neighbourhood_network",
        seed=2026,
        bfs_sources=80,
    )

    df_s1 = make_network_table_s1(
        cfg=cfg,
        out_dir="figures_network_check",
        seed=2026,
        bfs_sources=80,
        sw_p=cfg.ws_p_rewire,
        random_p_multiplier=12.0,
        prefix="tableS1_network_diagnostics",
    )
    print(df_s1)

    t0 = _tick("Fixed network + diagnostics", t0)

    # =========================
    # D) Main experiments (NOW calibrated)
    # =========================
    df_all = run_grid(cfg, seeds_per_policy=10, seed0=1000, adj=adj_fixed)
    df_all.to_csv("abm_esg_all16_long.csv", index=False)

    df_9 = run_grid(cfg, seeds_per_policy=10, seed0=5000, policies=paper_subset_9(), adj=adj_fixed)
    df_9.to_csv("abm_esg_paper9_long.csv", index=False)

    summary_all_end = summarize_endpoints(df_all)
    summary_all_end.to_csv("abm_esg_all16_endpoint_summary.csv", index=False)

    summary_9_end = summarize_endpoints(df_9)
    summary_9_end.to_csv("abm_esg_paper9_endpoint_summary.csv", index=False)

    res_all = summarize_resilience(df_all, cfg)
    res_all.to_csv("abm_esg_all16_resilience_summary.csv", index=False)

    res_9 = summarize_resilience(df_9, cfg)
    res_9.to_csv("abm_esg_paper9_resilience_summary.csv", index=False)

    costs_all_cum = summarize_costs_over_time(df_all, how="cumulative")
    costs_all_cum.to_csv("abm_esg_all16_costs_cumulative.csv", index=False)

    costs_all_avg = summarize_costs_over_time(df_all, how="mean_per_step")
    costs_all_avg.to_csv("abm_esg_all16_costs_mean_per_step.csv", index=False)

    costs_9_cum = summarize_costs_over_time(df_9, how="cumulative")
    costs_9_cum.to_csv("abm_esg_paper9_costs_cumulative.csv", index=False)

    costs_9_avg = summarize_costs_over_time(df_9, how="mean_per_step")
    costs_9_avg.to_csv("abm_esg_paper9_costs_mean_per_step.csv", index=False)

    summary_all_plus = summary_all_end.merge(
        costs_all_cum, on=["policy_I", "policy_F", "policy_P", "policy_C"], how="left"
    )
    summary_all_plus.to_csv("abm_esg_all16_endpoint_plus_costs.csv", index=False)

    summary_9_plus = summary_9_end.merge(
        costs_9_cum, on=["policy_I", "policy_F", "policy_P", "policy_C"], how="left"
    )
    summary_9_plus.to_csv("abm_esg_paper9_endpoint_plus_costs.csv", index=False)

    t0 = _tick("Main experiments + endpoint summaries", t0)

    # =========================
    # E) Table-ready outputs
    # =========================
    table2_9 = summarize_resilience_table_median_iqr(df_9, cfg, digits=3)
    table2_9.to_csv("table2_shock_resilience_median_iqr_paper9.csv", index=False)

    table2_all = summarize_resilience_table_median_iqr(df_all, cfg, digits=3)
    table2_all.to_csv("table2_shock_resilience_median_iqr_all16.csv", index=False)

    seed_endcost_9 = summarize_endpoint_cost_seedlevel(df_9)
    table3_keep = [
        "G_adoption_rate",
        "E_total_emissions",
        "S_mean_burden",
        "S_gini_burden",
        "G_budget_cost_cum",
    ]
    table3_keep = [c for c in table3_keep if c in seed_endcost_9.columns]
    table3_9 = summarize_table_median_iqr(seed_endcost_9, digits=3, keep_cols=table3_keep)
    table3_9.to_csv("table3_endpoint_plus_costs_median_iqr_paper9.csv", index=False)

    seed_endcost_all = summarize_endpoint_cost_seedlevel(df_all)
    table3_keep_all = [c for c in table3_keep if c in seed_endcost_all.columns]
    table3_all = summarize_table_median_iqr(seed_endcost_all, digits=3, keep_cols=table3_keep_all)
    table3_all.to_csv("table3_endpoint_plus_costs_median_iqr_all16.csv", index=False)

    print("Done. Files written.")

    make_paper_figures(df_long=df_9, df_end=summary_9_end, df_res=res_9, cfg=cfg, out_dir="figures_paper9")
    make_paper_figures(df_long=df_all, df_end=summary_all_end, df_res=res_all, cfg=cfg, out_dir="figures_all16")

    t0 = _tick("Tables + figures", t0)

    # =========================
    # F) Sensitivity (IMPORTANT: use calibrated cfg)
    # =========================
    t_sens = time.time()
    winners = run_global_sensitivity_parallel(
        base_cfg=cfg,
        n_draws=200,
        seeds_per_policy=4,
        seed0=20000,
        policies=paper_subset_9(),
        max_workers=None,
        adj_seed_base=2026,
    )
    print("elapsed_sec (sensitivity):", time.time() - t_sens)

    freq = summarize_winner_frequency(winners)
    print(freq.head(20))

    winners.to_csv("sens_winners_long.csv", index=False)
    freq.to_csv("tableSx_rank_stability_winner_frequency.csv", index=False)

    print(f"[TIMER] TOTAL: {time.time() - t_all:.2f}s")