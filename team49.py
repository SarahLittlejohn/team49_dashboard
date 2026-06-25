"""
team49.py — Agentic Job Scheduling QUBO: shared solver code.


ORBIT imports are lazy (inside the orbit_* functions) so this module imports fine
on machines without the proprietary `orbit` package — greedy / SA / ILP all work.
"""

import numpy as np
import dimod
from dwave.samplers import SimulatedAnnealingSampler

SEED = 42
B = 1.0


# ----- Hamiltonian builders -------------------------------------------------

def build_cost(c, B):
    N, A = c.shape
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for i in range(N):
        for a in range(A):
            bqm.add_linear((i, a), float(B * c[i, a]))
    return bqm


def build_assign(N, A, A1):
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for i in range(N):
        for a in range(A):
            bqm.add_linear((i, a), -1.0 * A1)
        for a in range(A):
            for b in range(a + 1, A):
                bqm.add_quadratic((i, a), (i, b), 2.0 * A1)
        bqm.offset += 1.0 * A1
    return bqm


def build_conflict(C, A, A2):
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for (i, j) in C:
        for a in range(A):
            bqm.add_quadratic((i, a), (j, a), 1.0 * A2)
    return bqm


def build_capacity_soft(N, A, A3):
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for a in range(A):
        for i in range(N):
            bqm.add_linear((i, a), 1.0 * A3)
        for i in range(N):
            for j in range(i + 1, N):
                bqm.add_quadratic((i, a), (j, a), 2.0 * A3)
    return bqm


def build_capacity_hard(N, A, K, A3):
    if np.isscalar(K):
        K = [int(K)] * A
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for a in range(A):
        Ka = int(K[a])
        n_bits = max(1, int(np.floor(np.log2(Ka))) + 1) if Ka > 0 else 0
        terms = [((i, a), 1.0) for i in range(N)]
        terms += [(("slack", a, k), float(2 ** k)) for k in range(n_bits)]
        for (v, w) in terms:
            bqm.add_linear(v, A3 * (w * w - 2.0 * Ka * w))
        for idx, (v1, w1) in enumerate(terms):
            for (v2, w2) in terms[idx + 1:]:
                bqm.add_quadratic(v1, v2, A3 * 2.0 * w1 * w2)
        bqm.offset += A3 * Ka * Ka
    return bqm


def build_prioritisation(w, r, A4):
    N, A = r.shape
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for i in range(N):
        for a in range(A):
            bqm.add_linear((i, a), -1.0 * A4 * float(w[i]) * float(r[i, a]))
    return bqm


def build_qubo(c, C, B=1.0, A3=None, K=None, capacity="none",
               w=None, r=None, A4=None, prioritise=False, A1=None, A2=None):
    N, A = c.shape
    A1 = float(B * c.max() + 1) if A1 is None else float(A1)
    A2 = float(B * c.max() + 1) if A2 is None else float(A2)
    bqm = build_cost(c, B) + build_assign(N, A, A1) + build_conflict(C, A, A2)
    if capacity == "soft":
        A3 = A3 if A3 is not None else 1.0
        bqm = bqm + build_capacity_soft(N, A, A3)
    elif capacity == "hard":
        A3 = A3 if A3 is not None else float(B * c.max() + 1)
        bqm = bqm + build_capacity_hard(N, A, K, A3)
    if prioritise:
        A4 = A4 if A4 is not None else 0.5
        bqm = bqm + build_prioritisation(w, r, A4)
    return bqm, A1, A2


# ----- Instances & feasibility ---------------------------------------------

def make_instance(N, A, n_conflicts, seed=SEED):
    rng = np.random.default_rng(seed)
    c = rng.integers(1, 9, size=(N, A))
    pairs = set()
    max_pairs = N * (N - 1) // 2
    target = min(n_conflicts, max_pairs)
    while len(pairs) < target:
        i, j = rng.integers(0, N, size=2)
        if i != j:
            pairs.add((min(int(i), int(j)), max(int(i), int(j))))
    return c, list(pairs)


def feasibility(sample, c, C):
    N, A = c.shape
    asg = {i: [a for a in range(A) if sample[(i, a)] == 1] for i in range(N)}
    one_each = all(len(asg[i]) == 1 for i in range(N))
    no_conf = one_each and all(asg[i][0] != asg[j][0] for (i, j) in C)
    cost = sum(c[i, asg[i][0]] for i in range(N)) if one_each else None
    return asg, one_each, no_conf, cost


def feasibility_cap(sample, c, C, K=None):
    N, A = c.shape
    asg = {i: [a for a in range(A) if sample.get((i, a), 0) == 1] for i in range(N)}
    one_each = all(len(asg[i]) == 1 for i in range(N))
    no_conf = one_each and all(asg[i][0] != asg[j][0] for (i, j) in C)
    cap_ok = True
    if K is not None and one_each:
        load = np.zeros(A, dtype=int)
        for i in range(N):
            load[asg[i][0]] += 1
        Kvec = [K] * A if np.isscalar(K) else K
        cap_ok = all(load[a] <= Kvec[a] for a in range(A))
    cost = sum(int(c[i, asg[i][0]]) for i in range(N)) if one_each else None
    return asg, (one_each and no_conf and cap_ok), cost


# ----- Classical baseline + exact optimum ----------------------------------

def greedy_solve(c, C, K=None):
    N, A = c.shape
    Kvec = None if K is None else ([K] * A if np.isscalar(K) else list(K))
    load = np.zeros(A, dtype=int)
    conflicts = {i: set() for i in range(N)}
    for (i, j) in C:
        conflicts[i].add(j); conflicts[j].add(i)
    order = sorted(range(N), key=lambda i: c[i].max() - c[i].min(), reverse=True)
    assignment, cost = {}, 0
    for i in order:
        blocked = {assignment[j] for j in conflicts[i] if j in assignment}
        best_agent, best_cost = None, float("inf")
        for a in range(A):
            if a in blocked:
                continue
            if Kvec is not None and load[a] >= Kvec[a]:
                continue
            if c[i, a] < best_cost:
                best_agent, best_cost = a, c[i, a]
        if best_agent is None:
            assignment[i] = None
            return assignment, float("inf")
        assignment[i] = best_agent
        load[best_agent] += 1
        cost += best_cost
    return assignment, cost


def greedy_eval(c, C, K=None):
    asg, cost = greedy_solve(c, C, K)
    feasible = np.isfinite(cost)
    clean = {i: asg[i] for i in asg} if feasible else None
    return (int(cost) if feasible else None), feasible, clean


def best_from_sampleset(ss, c, C):
    best_cost, n_feas, n_tot = np.inf, 0, 0
    for d in ss.data(fields=["sample", "num_occurrences"]):
        occ = int(d.num_occurrences); n_tot += occ
        _, one_each, no_conf, cost = feasibility(d.sample, c, C)
        if one_each and no_conf:
            n_feas += occ
            if cost < best_cost:
                best_cost = cost
    return (None if np.isinf(best_cost) else int(best_cost),
            n_feas / n_tot if n_tot else 0.0)


def sa_best(bqm, c, C, num_reads=200, num_sweeps=2000, seed=SEED):
    ss = SimulatedAnnealingSampler().sample(
        bqm, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
    return best_from_sampleset(ss, c, C)


def sa_assignment(c, C, num_reads=50, num_sweeps=2000, seed=SEED, **qubo_kw):
    bqm, _, _ = build_qubo(c, C, **qubo_kw)
    ss = SimulatedAnnealingSampler().sample(
        bqm, num_reads=num_reads, num_sweeps=num_sweeps, seed=seed)
    best_cost, best_asg = np.inf, None
    for d in ss.data(fields=["sample"]):
        asg, oe, nc, cost = feasibility(d.sample, c, C)
        if oe and nc and cost < best_cost:
            best_cost = cost
            best_asg = {i: asg[i][0] for i in range(c.shape[0])}
    return best_asg, (None if np.isinf(best_cost) else int(best_cost))


def true_optimum(c, C, K=None, time_limit=30):
    import pulp
    N, A = c.shape
    p = pulp.LpProblem("sched", pulp.LpMinimize)
    x = {(i, a): pulp.LpVariable(f"x_{i}_{a}", cat="Binary")
         for i in range(N) for a in range(A)}
    p += pulp.lpSum(int(c[i, a]) * x[(i, a)] for i in range(N) for a in range(A))
    for i in range(N):
        p += pulp.lpSum(x[(i, a)] for a in range(A)) == 1
    for (i, j) in C:
        for a in range(A):
            p += x[(i, a)] + x[(j, a)] <= 1
    if K is not None:
        Kvec = [K] * A if np.isscalar(K) else K
        for a in range(A):
            p += pulp.lpSum(x[(i, a)] for i in range(N)) <= Kvec[a]
    p.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit))
    if pulp.LpStatus[p.status] != "Optimal":
        return None
    return int(round(pulp.value(p.objective)))


# ----- Log (binary) encoding — A=4 only ------------------------------------

def build_log_qubo(c, C, A2=None, P_and=None):
    N, A = c.shape
    assert A == 4, "log encoding build is A=4 (nb=2)"
    nb = 2
    A2 = float(c.max() + 1) if A2 is None else float(A2)
    P_and = 10 * A2 if P_and is None else float(P_and)
    nreal, naux = N * nb, 2 * len(C)
    n = nreal + naux
    Q = np.zeros((n, n)); offset = 0.0
    def L(v, co): Q[v, v] += co
    def Qd(u, v, co):
        if u == v: Q[u, u] += co
        else: Q[min(u, v), max(u, v)] += co
    for i in range(N):
        a0, a1, a2, a3 = (float(c[i, k]) for k in range(4))
        b0, b1 = i * nb, i * nb + 1
        L(b0, a1 - a0); L(b1, a2 - a0); Qd(b0, b1, a3 - a1 - a2 + a0); offset += a0
    for ci, (i, j) in enumerate(C):
        i0, i1, j0, j1 = i * nb, i * nb + 1, j * nb, j * nb + 1
        ap, aq = nreal + ci * 2, nreal + ci * 2 + 1
        offset += A2
        for v in (i0, j0, i1, j1): L(v, -A2)
        L(ap, 2 * A2); L(aq, 2 * A2)
        Qd(i0, i1, A2); Qd(i0, j1, A2); Qd(i0, aq, -2 * A2)
        Qd(j0, i1, A2); Qd(j0, j1, A2); Qd(j0, aq, -2 * A2)
        Qd(ap, i1, -2 * A2); Qd(ap, j1, -2 * A2); Qd(ap, aq, 4 * A2)
        Qd(i0, j0, P_and); Qd(i0, ap, -2 * P_and); Qd(j0, ap, -2 * P_and); L(ap, 3 * P_and)
        Qd(i1, j1, P_and); Qd(i1, aq, -2 * P_and); Qd(j1, aq, -2 * P_and); L(aq, 3 * P_and)
    return Q, offset, nreal, nb


# ----- ORBIT solvers (lazy import) -----------------------------------------

ORBIT_PARAMS = dict(full_sweeps=8000, beta_start=0.5, beta_end=3.5, beta_step_interval=10)


def orbit_available():
    try:
        import orbit  # noqa: F401
        return True
    except Exception:
        return False


def _orbit_run(Q, n_replicas=64):
    from orbit.problems import QuboProblem
    from orbit.solvers import LocalSolver
    from orbit.models import SolverParams, AdvancedSolverParams
    adv = AdvancedSolverParams(n_replicas=n_replicas, n_processes=1, log_level="WARNING")
    sol = LocalSolver(); sol.connect()
    try:
        res = sol.solve(QuboProblem(Q=Q), SolverParams(advanced=adv, **ORBIT_PARAMS)).result()
    finally:
        sol.disconnect()
    return res.samples


def orbit_log(c, C, n_replicas=64, return_assignment=False):
    N, A = c.shape
    A2 = float(c.max() + 1)
    Q, off, nreal, nb = build_log_qubo(c, C, A2=A2)
    try:
        samples = _orbit_run(Q / abs(Q).max(), n_replicas)
    except OverflowError:
        return (None, None) if return_assignment else None
    best, best_asg = np.inf, None
    for s in samples:
        ag = [int(s[i * nb] + 2 * s[i * nb + 1]) for i in range(N)]
        if any(ag[i] == ag[j] for (i, j) in C):
            continue
        cost = sum(int(c[i, ag[i]]) for i in range(N))
        if cost < best:
            best, best_asg = cost, {i: ag[i] for i in range(N)}
    best = None if np.isinf(best) else int(best)
    return (best, best_asg) if return_assignment else best


def orbit_onehot(c, C, n_replicas=64, return_assignment=False):
    N, A = c.shape
    bqm, _, _ = build_qubo(c, C)
    vl = sorted(bqm.variables, key=lambda v: str(v))
    idx = {v: k for k, v in enumerate(vl)}
    Q = np.zeros((len(vl), len(vl)))
    for v, b in bqm.linear.items():
        Q[idx[v], idx[v]] += b
    for (u, v), b in bqm.quadratic.items():
        a, bb = idx[u], idx[v]
        Q[min(a, bb), max(a, bb)] += b
    try:
        samples = _orbit_run(Q / float(c.max() + 1), n_replicas)
    except OverflowError:
        return (None, None) if return_assignment else None
    best, best_asg = np.inf, None
    for s in samples:
        sample = {(i, a): int(s[idx[(i, a)]]) for i in range(N) for a in range(A)}
        asg, oe, nc, cost = feasibility(sample, c, C)
        if oe and nc and cost < best:
            best, best_asg = cost, {i: asg[i][0] for i in range(N)}
    best = None if np.isinf(best) else int(best)
    return (best, best_asg) if return_assignment else best
