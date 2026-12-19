"""
Optimization algorithms and multi-fidelity budget tracking for RAGSmith+:
  - Random_Search      : Uniform random search baseline
  - RAGSmith_GA        : Original discrete-only, accuracy-only GA baseline
  - RAGSmithPlus_GA    : Cost-aware GA in full 8D mixed space
  - Memetic_GA_SA      : Hybrid algorithm #1 (outer GA + inner multi-fidelity SA on continuous theta)
  - RAGSmith_GA_PSO    : Hybrid algorithm #2 (outer GA + inner multi-fidelity PSO on continuous theta)
  - RAGSmith_IA_SA     : Single-solution Index-Aware SA (asymmetric neighborhood p_fast=0.80)
"""
import copy
import math
import time
import random
import numpy as np

from config import NAIVE_RAG_CONFIG, PER_DOC_FAST, PER_DOC_FULL, SEARCH_SPACE


def repair_config(cfg):
    """Enforces valid discrete domains, 0 <= O < C, and 0.1-step continuous rounding."""
    c = copy.deepcopy(cfg)
    c["C"] = int(c["C"])
    valid_o = [o for o in SEARCH_SPACE["O"] if o < c["C"]]
    if int(c["O"]) not in valid_o:
        c["O"] = max([o for o in valid_o if o <= int(c["O"])], default=0)
    else:
        c["O"] = int(c["O"])
    c["K"] = int(c["K"])
    c["R"] = int(c["R"])
    c["P_o"] = str(c["P_o"])

    for p in ["alpha", "tau", "rho"]:
        lo, hi = SEARCH_SPACE[p]
        c[p] = round(float(np.clip(c[p], lo, hi)), 1)
    return c


def sample_random_config(rng, discrete_only_fixed_cont=False):
    """Samples one valid configuration uniformly from the 8D search space."""
    C = rng.choice(SEARCH_SPACE["C"])
    valid_o = [o for o in SEARCH_SPACE["O"] if o < C]
    O = rng.choice(valid_o)
    K = rng.choice(SEARCH_SPACE["K"])
    R = rng.choice(SEARCH_SPACE["R"])
    P_o = rng.choice(SEARCH_SPACE["P_o"])

    if discrete_only_fixed_cont:
        alpha, tau, rho = 1.0, 0.0, 0.0
    else:
        alpha = round(rng.uniform(*SEARCH_SPACE["alpha"]), 1)
        tau = round(rng.uniform(*SEARCH_SPACE["tau"]), 1)
        rho = round(rng.uniform(*SEARCH_SPACE["rho"]), 1)

    return repair_config({
        "C": C, "O": O, "K": K, "R": R, "P_o": P_o,
        "alpha": alpha, "tau": tau, "rho": rho,
    })


class BudgetTracker:
    """
    Unified multi-fidelity budget tracker:
      - Full evaluation (per_doc=2, 10 OPT questions) costs 1.0 budget unit.
      - Fast evaluation (per_doc=1, 5 OPT questions) costs 0.5 budget units.
      - Layer-2 C_eval cache hits return without deducting budget (capped by max_total_calls).
    """

    def __init__(
        self,
        evaluator,
        B_max=16.0,
        per_doc_full=PER_DOC_FULL,
        per_doc_fast=PER_DOC_FAST,
        optimize_acc_only=False,
    ):
        self.evaluator = evaluator
        self.B_max = float(B_max)
        self.per_doc_full = per_doc_full
        self.per_doc_fast = per_doc_fast
        self.fast_cost = per_doc_fast / float(per_doc_full)
        self.optimize_acc_only = optimize_acc_only

        self.budget_used = 0.0
        self.total_calls = 0
        self.max_total_calls = int(B_max * 4)
        self.best_score = float("inf")
        self.best_config = None
        self.best_res = None
        self.history = []
        self.t0 = time.perf_counter()

    def remaining(self):
        return max(0.0, self.B_max - self.budget_used)

    def can_afford(self, fast=False):
        cost = self.fast_cost if fast else 1.0
        return (self.budget_used + cost <= self.B_max + 1e-9) and (self.total_calls < self.max_total_calls)

    def score_of(self, res):
        return (1.0 - res["acc_only"]) if self.optimize_acc_only else res["fitness"]

    def evaluate(self, cfg, fast=False):
        cfg = repair_config(cfg)
        per_doc = self.per_doc_fast if fast else self.per_doc_full
        cost = self.fast_cost if fast else 1.0

        self.total_calls += 1
        res = self.evaluator.evaluate(cfg, per_doc=per_doc)

        if not res["from_eval_cache"]:
            self.budget_used = round(self.budget_used + cost, 4)

        obj_val = self.score_of(res)

        if not fast and obj_val < self.best_score:
            self.best_score = obj_val
            self.best_config = copy.deepcopy(cfg)
            self.best_res = copy.deepcopy(res)

        self.history.append({
            "budget_used": self.budget_used,
            "fast": fast,
            "from_cache": res["from_eval_cache"],
            "fitness_5obj": res["fitness"],
            "acc_only": res["acc_only"],
            "best_5obj": self.best_res["fitness"] if self.best_res else res["fitness"],
            "tokens": res["tokens"],
            "index_time_s": res["index_time_s"],
        })
        return obj_val, res

    def summary(self, algo_name, seed):
        wall_time = time.perf_counter() - self.t0
        idx_stats = self.evaluator.idx_cache.stats()
        total_eval = self.evaluator.eval_hits + self.evaluator.eval_misses
        return {
            "algorithm": algo_name,
            "seed": seed,
            "best_config": self.best_config,
            "best_opt_result": self.best_res,
            "budget_used": self.budget_used,
            "wall_time_s": round(wall_time, 2),
            "eval_hits": self.evaluator.eval_hits,
            "eval_misses": self.evaluator.eval_misses,
            "eval_hit_rate": round(self.evaluator.eval_hits / max(1, total_eval), 4),
            **idx_stats,
            "history": self.history,
        }


def crossover_configs(p1, p2, rng, include_continuous=True):
    """Uniform crossover on discrete genes and convex weighted blend on continuous genes."""
    child = {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in ["C", "O", "K", "R", "P_o"]}
    if include_continuous:
        for k in ["alpha", "tau", "rho"]:
            w = rng.random()
            child[k] = w * p1[k] + (1.0 - w) * p2[k]
    else:
        for k in ["alpha", "tau", "rho"]:
            child[k] = p1[k]
    return repair_config(child)


def mutate_config(cfg, rng, mut_rate=0.30, include_continuous=True):
    """Type-aware mutation with automatic constraint repair."""
    c = copy.deepcopy(cfg)
    if rng.random() < mut_rate:
        c["C"] = rng.choice(SEARCH_SPACE["C"])
    if rng.random() < mut_rate:
        c["O"] = rng.choice(SEARCH_SPACE["O"])
    if rng.random() < mut_rate:
        c["K"] = rng.choice(SEARCH_SPACE["K"])
    if rng.random() < mut_rate:
        c["R"] = 1 - c["R"]
    if rng.random() < mut_rate:
        c["P_o"] = "u_shape" if c["P_o"] == "desc" else "desc"
    if include_continuous:
        for k in ["alpha", "tau", "rho"]:
            if rng.random() < mut_rate:
                c[k] = c[k] + rng.choice([-0.2, -0.1, 0.1, 0.2])
    return repair_config(c)


# ==============================================================================
# OPTIMIZATION ALGORITHMS
# ==============================================================================

def run_random_search(evaluator, seed, B_max=16.0):
    rng = random.Random(seed)
    tracker = BudgetTracker(evaluator, B_max=B_max)
    while tracker.can_afford(fast=False):
        cfg = sample_random_config(rng, discrete_only_fixed_cont=False)
        tracker.evaluate(cfg, fast=False)
    return tracker.summary("Random_Search", seed)


def run_ragsmith_ga(evaluator, seed, B_max=16.0, pop_size=4):
    """Original RAGSmith baseline: discrete-only space with accuracy-only objective."""
    rng = random.Random(seed)
    tracker = BudgetTracker(evaluator, B_max=B_max, optimize_acc_only=True)

    population = []
    for _ in range(pop_size):
        if not tracker.can_afford(fast=False):
            break
        cfg = sample_random_config(rng, discrete_only_fixed_cont=True)
        sc, _ = tracker.evaluate(cfg, fast=False)
        population.append((sc, cfg))

    while tracker.can_afford(fast=False):
        population.sort(key=lambda x: x[0])
        elites = population[:2]
        next_pop = list(elites)
        while len(next_pop) < pop_size and tracker.can_afford(fast=False):
            p1, p2 = rng.choice(elites)[1], rng.choice(population)[1]
            child = crossover_configs(p1, p2, rng, include_continuous=False)
            child = mutate_config(child, rng, mut_rate=0.35, include_continuous=False)
            sc, _ = tracker.evaluate(child, fast=False)
            next_pop.append((sc, child))
        population = next_pop
    return tracker.summary("RAGSmith_GA", seed)


def run_ragsmith_plus_ga(evaluator, seed, B_max=16.0, pop_size=4):
    """Cost-aware GA in full 8D mixed search space."""
    rng = random.Random(seed)
    tracker = BudgetTracker(evaluator, B_max=B_max, optimize_acc_only=False)

    population = []
    for _ in range(pop_size):
        if not tracker.can_afford(fast=False):
            break
        cfg = sample_random_config(rng, discrete_only_fixed_cont=False)
        sc, _ = tracker.evaluate(cfg, fast=False)
        population.append((sc, cfg))

    while tracker.can_afford(fast=False):
        population.sort(key=lambda x: x[0])
        elites = population[:2]
        next_pop = list(elites)
        while len(next_pop) < pop_size and tracker.can_afford(fast=False):
            p1, p2 = rng.choice(elites)[1], rng.choice(population)[1]
            child = crossover_configs(p1, p2, rng, include_continuous=True)
            child = mutate_config(child, rng, mut_rate=0.30, include_continuous=True)
            sc, _ = tracker.evaluate(child, fast=False)
            next_pop.append((sc, child))
        population = next_pop
    return tracker.summary("RAGSmithPlus_GA", seed)


def run_memetic_ga_sa(evaluator, seed, B_max=16.0, pop_size=4, sa_steps=3, warm_start=False):
    """Hybrid Memetic GA-SA: outer GA + inner multi-fidelity SA on continuous (alpha, tau, rho)."""
    rng = random.Random(seed)
    tracker = BudgetTracker(evaluator, B_max=B_max, optimize_acc_only=False)

    if warm_start:
        init_cfgs = [copy.deepcopy(NAIVE_RAG_CONFIG)] + [
            sample_random_config(rng, discrete_only_fixed_cont=False) for _ in range(pop_size - 1)
        ]
    else:
        init_cfgs = [
            sample_random_config(rng, discrete_only_fixed_cont=False) for _ in range(pop_size)
        ]

    population = []
    for cfg in init_cfgs:
        if not tracker.can_afford(fast=False):
            break
        sc, _ = tracker.evaluate(cfg, fast=False)
        population.append((sc, cfg))

    while tracker.can_afford(fast=False):
        population.sort(key=lambda x: x[0])
        elite_cfg = copy.deepcopy(population[0][1])
        cur_cfg = copy.deepcopy(elite_cfg)
        best_local_cfg = copy.deepcopy(elite_cfg)

        if tracker.can_afford(fast=True):
            cur_fast, _ = tracker.evaluate(cur_cfg, fast=True)
            best_local_fast = cur_fast
            T = 0.08
            for _ in range(sa_steps):
                if not tracker.can_afford(fast=True):
                    break
                cand = copy.deepcopy(cur_cfg)
                p_name = rng.choice(["alpha", "tau", "rho"])
                cand[p_name] += rng.choice([-0.2, -0.1, 0.1, 0.2])
                cand = repair_config(cand)

                cand_fast, _ = tracker.evaluate(cand, fast=True)
                delta = cand_fast - cur_fast
                if delta < 0 or rng.random() < math.exp(-delta / max(1e-6, T)):
                    cur_cfg, cur_fast = cand, cand_fast
                if cand_fast < best_local_fast:
                    best_local_cfg, best_local_fast = copy.deepcopy(cand), cand_fast
                T *= 0.75

            if best_local_cfg != elite_cfg and tracker.can_afford(fast=False):
                full_sc, _ = tracker.evaluate(best_local_cfg, fast=False)
                if full_sc < population[0][0]:
                    population[0] = (full_sc, best_local_cfg)

        population.sort(key=lambda x: x[0])
        elites = population[:2]
        next_pop = list(elites)
        while len(next_pop) < pop_size and tracker.can_afford(fast=False):
            p1, p2 = rng.choice(elites)[1], rng.choice(population)[1]
            child = crossover_configs(p1, p2, rng, include_continuous=True)
            child = mutate_config(child, rng, mut_rate=0.30, include_continuous=False)
            sc, _ = tracker.evaluate(child, fast=False)
            next_pop.append((sc, child))
        population = next_pop

    return tracker.summary("Memetic_GA_SA", seed)


def run_ragsmith_ga_pso(
    evaluator, seed, B_max=16.0, pop_size=4, n_particles=3, pso_iters=2, warm_start=False
):
    """Hybrid Two-Level GA-PSO: outer GA + inner multi-fidelity PSO on continuous (alpha, tau, rho)."""
    rng = random.Random(seed)
    tracker = BudgetTracker(evaluator, B_max=B_max, optimize_acc_only=False)

    if warm_start:
        init_cfgs = [copy.deepcopy(NAIVE_RAG_CONFIG)] + [
            sample_random_config(rng, discrete_only_fixed_cont=False) for _ in range(pop_size - 1)
        ]
    else:
        init_cfgs = [
            sample_random_config(rng, discrete_only_fixed_cont=False) for _ in range(pop_size)
        ]

    population = []
    for cfg in init_cfgs:
        if not tracker.can_afford(fast=False):
            break
        sc, _ = tracker.evaluate(cfg, fast=False)
        population.append((sc, cfg))

    bounds_lo = np.array([0.0, 0.0, 0.0])
    bounds_hi = np.array([1.0, 0.5, 0.5])
    v_max = 0.2

    while tracker.can_afford(fast=False):
        population.sort(key=lambda x: x[0])
        elite_cfg = copy.deepcopy(population[0][1])

        particles_pos = [
            np.array([elite_cfg["alpha"], elite_cfg["tau"], elite_cfg["rho"]], dtype=float)
        ]
        for _ in range(n_particles - 1):
            particles_pos.append(np.array([
                rng.uniform(0.0, 1.0), rng.uniform(0.0, 0.5), rng.uniform(0.0, 0.5)
            ], dtype=float))
        particles_vel = [np.zeros(3) for _ in range(n_particles)]
        pbest_pos = [p.copy() for p in particles_pos]
        pbest_val = [float("inf")] * n_particles
        gbest_pos = particles_pos[0].copy()
        gbest_val = float("inf")

        for _ in range(pso_iters):
            for idx in range(n_particles):
                if not tracker.can_afford(fast=True):
                    break
                cand = copy.deepcopy(elite_cfg)
                cand["alpha"], cand["tau"], cand["rho"] = particles_pos[idx]
                cand = repair_config(cand)
                val, _ = tracker.evaluate(cand, fast=True)

                if val < pbest_val[idx]:
                    pbest_val[idx] = val
                    pbest_pos[idx] = particles_pos[idx].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = particles_pos[idx].copy()

            for idx in range(n_particles):
                r1, r2 = rng.random(), rng.random()
                vel = (
                    0.6 * particles_vel[idx]
                    + 1.4 * r1 * (pbest_pos[idx] - particles_pos[idx])
                    + 1.4 * r2 * (gbest_pos - particles_pos[idx])
                )
                vel = np.clip(vel, -v_max, v_max)
                particles_vel[idx] = vel
                particles_pos[idx] = np.clip(particles_pos[idx] + vel, bounds_lo, bounds_hi)

        refined_cfg = copy.deepcopy(elite_cfg)
        refined_cfg["alpha"], refined_cfg["tau"], refined_cfg["rho"] = gbest_pos
        refined_cfg = repair_config(refined_cfg)

        if refined_cfg != elite_cfg and tracker.can_afford(fast=False):
            full_sc, _ = tracker.evaluate(refined_cfg, fast=False)
            if full_sc < population[0][0]:
                population[0] = (full_sc, refined_cfg)

        population.sort(key=lambda x: x[0])
        elites = population[:2]
        next_pop = list(elites)
        while len(next_pop) < pop_size and tracker.can_afford(fast=False):
            p1, p2 = rng.choice(elites)[1], rng.choice(population)[1]
            child = crossover_configs(p1, p2, rng, include_continuous=True)
            child = mutate_config(child, rng, mut_rate=0.30, include_continuous=False)
            sc, _ = tracker.evaluate(child, fast=False)
            next_pop.append((sc, child))
        population = next_pop

    return tracker.summary("RAGSmith_GA_PSO", seed)


def run_ragsmith_ia_sa(evaluator, seed, B_max=16.0, p_fast=0.80):
    """Single-solution Index-Aware Simulated Annealing with asymmetric neighborhood (80% online moves)."""
    rng = random.Random(seed)
    tracker = BudgetTracker(evaluator, B_max=B_max, optimize_acc_only=False)

    cur_cfg = sample_random_config(rng, discrete_only_fixed_cont=False)
    cur_sc, _ = tracker.evaluate(cur_cfg, fast=False)
    T = 0.10

    while tracker.can_afford(fast=False):
        cand = copy.deepcopy(cur_cfg)
        if rng.random() < p_fast:
            n_changes = rng.choice([1, 2])
            for param in rng.sample(["K", "R", "P_o", "alpha", "tau", "rho"], n_changes):
                if param == "K":
                    cand["K"] = rng.choice(SEARCH_SPACE["K"])
                elif param == "R":
                    cand["R"] = 1 - cand["R"]
                elif param == "P_o":
                    cand["P_o"] = "u_shape" if cand["P_o"] == "desc" else "desc"
                else:
                    cand[param] += rng.choice([-0.2, -0.1, 0.1, 0.2])
        else:
            cand["C"] = rng.choice(SEARCH_SPACE["C"])
            valid_o = [o for o in SEARCH_SPACE["O"] if o < cand["C"]]
            cand["O"] = rng.choice(valid_o)

        cand = repair_config(cand)
        cand_sc, _ = tracker.evaluate(cand, fast=False)

        delta = cand_sc - cur_sc
        if delta < 0 or rng.random() < math.exp(-delta / max(1e-6, T)):
            cur_cfg, cur_sc = cand, cand_sc
        T *= 0.85

    return tracker.summary("RAGSmith_IA_SA", seed)


ALGORITHMS_B16 = {
    "Random_Search": run_random_search,
    "RAGSmith_GA": run_ragsmith_ga,
    "RAGSmithPlus_GA": run_ragsmith_plus_ga,
    "Memetic_GA_SA": run_memetic_ga_sa,
    "RAGSmith_GA_PSO": run_ragsmith_ga_pso,
    "RAGSmith_IA_SA": run_ragsmith_ia_sa,
}
