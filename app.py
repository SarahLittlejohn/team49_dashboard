"""
Team 49 — Agentic Job Scheduling: interactive dashboard.

Run locally (ORBIT must be installed in the same environment):
    streamlit run app.py

Three tabs:
  1. Solve            — set up a workload, compare greedy / SA / ORBIT, see the schedule
  2. Tune the QUBO    — move penalty weights and watch feasibility break
  3. Encoding fix     — one-hot vs log encoding: how the encoding rescues ORBIT
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import team49 as t

st.set_page_config(page_title="Team 49 — Agentic Scheduler", layout="wide")

ORBIT_OK = t.orbit_available()

# Palette
# Tiger Flame  #f46036  — greedy baseline, heatmap rings
# Space Indigo #2e294e  — primary UI accent
# Verdigris    #1b998b  — SA solver, bar charts, line plots
# Punch Red    #e71d36  — constraint boundary lines / warnings in charts
# Lime Cream   #c5d86d  — exact optimum
GREEDY_C = "#f46036"   # Tiger Flame
SA_C     = "#1b998b"   # Verdigris
ORBIT_C  = "#2e294e"   # Space Indigo
OPT_C    = "#c5d86d"   # Lime Cream
BOUND_C  = "#e71d36"   # Punch Red  (chart boundary / safe-bound lines)


# --------------------------------------------------------------------------- #
# Cached solver calls (keyed on instance + knobs so re-runs are instant)      #
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False)
def make(N, A, conf, seed):
    c, C = t.make_instance(N, A, conf, seed)
    return c, [tuple(p) for p in C]

@st.cache_data(show_spinner=False)
def solve_all(N, A, conf, seed, use_orbit):
    c, C = make(N, A, conf, seed)
    opt = t.true_optimum(c, C, time_limit=10)
    g_asg, g_cost = t.greedy_solve(c, C)
    g_cost = int(g_cost) if np.isfinite(g_cost) else None
    g_asg = g_asg if g_cost is not None else None
    sa_asg, sa_cost = t.sa_assignment(c, C, num_reads=40, seed=seed)
    out = {"c": c, "C": C, "opt": opt,
           "greedy": (g_cost, g_asg), "sa": (sa_cost, sa_asg)}
    if use_orbit and ORBIT_OK and A == 4:
        oc, oasg = t.orbit_log(c, C, n_replicas=64, return_assignment=True)
        out["orbit"] = (oc, oasg)
    return out

@st.cache_data(show_spinner=False)
def solve_orbit_both(N, conf, seed):
    """One-hot vs log ORBIT on the same A=4 instance (for the encoding tab)."""
    c, C = make(N, 4, conf, seed)
    opt = t.true_optimum(c, C, time_limit=10)
    oh = t.orbit_onehot(c, C, n_replicas=64) if ORBIT_OK else None
    lg = t.orbit_log(c, C, n_replicas=64) if ORBIT_OK else None
    return opt, oh, lg


# --------------------------------------------------------------------------- #
# Shared drawing helpers                                                       #
# --------------------------------------------------------------------------- #

def draw_assignment(c, C, asg, title):
    """Heatmap subtask -> agent, with the chosen cell ringed and conflicts noted."""
    N, A = c.shape
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * N + 1))
    ax.imshow(c, cmap="Blues", aspect="auto", alpha=0.55)
    for i in range(N):
        for a in range(A):
            ax.text(a, i, int(c[i, a]), ha="center", va="center", fontsize=8, color="#333")
    if asg:
        for i in range(N):
            a = asg[i]
            if a is not None:
                ax.add_patch(plt.Rectangle((a - .5, i - .5), 1, 1, fill=False,
                                           edgecolor=GREEDY_C, lw=2.5))
    ax.set_xticks(range(A)); ax.set_xticklabels([f"Agent {a}" for a in range(A)], fontsize=8)
    ax.set_yticks(range(N)); ax.set_yticklabels([f"Job {i}" for i in range(N)], fontsize=8)
    ax.set_title(title, fontsize=10)
    plt.tight_layout()
    return fig


def draw_loads(c, A, asg, K=None):
    """Per-agent load bar chart, with capacity ceiling if K given."""
    loads = np.zeros(A, dtype=int)
    if asg:
        for i, a in asg.items():
            if a is not None:
                loads[a] += 1
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.bar(range(A), loads, color=SA_C)
    if K is not None:
        ax.axhline(K, color=BOUND_C, ls="--", lw=2, label=f"capacity K={K}")
        ax.legend(fontsize=8)
    ax.set_xticks(range(A)); ax.set_xticklabels([f"Agent {a}" for a in range(A)], fontsize=8)
    ax.set_ylabel("jobs assigned", fontsize=9)
    ax.set_title("Load per agent", fontsize=10)
    plt.tight_layout()
    return fig


def gap(cost, opt):
    if cost is None or opt is None or opt == 0:
        return None
    return round(100 * (cost - opt) / opt, 1)


# --------------------------------------------------------------------------- #
# Header                                                                        #
# --------------------------------------------------------------------------- #

st.title("Agentic Job Scheduler — Team 49")
st.caption("Assign jobs (subtasks) to agents, minimising cost while respecting "
           "conflicts and capacity. Compare a classical heuristic, simulated "
           "annealing, and the ORBIT probabilistic solver.")

if not ORBIT_OK:
    st.warning("ORBIT package not found in this environment — ORBIT results are "
               "disabled. Greedy, SA and the exact optimum still work.")

tab1, tab2, tab3 = st.tabs(["Solving the QUBO", "Tuning the QUBO", "Two types of Orbit encoding"])


# =========================================================================== #
# TAB 1 — SOLVE                                                                #
# =========================================================================== #
with tab1:
    st.subheader("Set up a workload and compare solvers")
    cc = st.columns(4)
    N    = cc[0].slider("Jobs (N)", 4, 12, 8, key="t1N")
    A    = cc[1].selectbox("Agents (A)", [3, 4, 5], index=1, key="t1A",
                           help="ORBIT (log encoding) requires A=4.")
    conf = cc[2].slider("Conflicts", 0, N * (N - 1) // 2, min(N // 2, 5), key="t1conf",
                        help="Pairs of jobs that may not share an agent.")
    seed = cc[3].number_input("Seed", 0, 999, 0, key="t1seed")

    use_orbit = st.checkbox("Run ORBIT (log encoding, A=4 only)", value=(ORBIT_OK and A == 4),
                            disabled=not (ORBIT_OK and A == 4))

    if st.button("Solve", type="primary", key="t1solve"):
        with st.spinner("Solving…"):
            r = solve_all(N, A, conf, seed, use_orbit)
        c, C, opt = r["c"], r["C"], r["opt"]

        rows = []
        g_cost, g_asg = r["greedy"]
        rows.append(("Greedy", g_cost, gap(g_cost, opt), g_cost is not None))
        sa_cost, sa_asg = r["sa"]
        rows.append(("Simulated annealing", sa_cost, gap(sa_cost, opt), sa_cost is not None))
        chosen_asg, chosen_title = sa_asg, "SA assignment"
        if "orbit" in r:
            o_cost, o_asg = r["orbit"]
            rows.append(("ORBIT (log)", o_cost, gap(o_cost, opt), o_cost is not None))
            if o_asg:
                chosen_asg, chosen_title = o_asg, "ORBIT assignment"
        rows.append(("Exact optimum (ILP)", opt, 0.0 if opt else None, opt is not None))

        df = pd.DataFrame(rows, columns=["Solver", "Cost", "Gap %", "Feasible"])
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("**Results**")
            st.dataframe(df, hide_index=True, use_container_width=True)
            best = chosen_asg
            if best:
                st.pyplot(draw_loads(c, A, best))
        with right:
            if chosen_asg:
                st.pyplot(draw_assignment(c, C, chosen_asg, chosen_title))
            else:
                st.info("No feasible assignment to display.")


# =========================================================================== #
# TAB 2 — TUNE THE QUBO                                                        #
# =========================================================================== #
with tab2:
    st.subheader("How penalty weights control feasibility")
    st.caption("The QUBO turns hard constraints into energy penalties. If the "
               "assignment penalty is too weak relative to the cost, the solver "
               "'saves money' by leaving jobs unassigned.")

    cc = st.columns(3)
    N2    = cc[0].slider("Jobs (N)", 4, 12, 8, key="t2N")
    conf2 = cc[1].slider("Conflicts", 0, 20, 4, key="t2conf")
    seed2 = cc[2].number_input("Seed", 0, 999, 0, key="t2seed")

    c2, C2 = make(N2, 4, conf2, seed2)
    cmax = int(c2.max())
    st.markdown(f"Cost range is 1–{cmax}. The **safe** assignment penalty "
                f"(Lucas bound) is **A1 = {cmax + 1}** — at or above this, "
                f"violating a constraint never pays.")

    A1 = st.slider("Assignment / conflict penalty  A1 = A2",
                   1.0, float(2 * (cmax + 1)), float(cmax + 1), 0.5, key="t2A1")

    with st.spinner("Solving at this penalty…"):
        bqm, _, _ = t.build_qubo(c2, C2, A1=A1, A2=A1)
        ss = t.SimulatedAnnealingSampler().sample(bqm, num_reads=60, num_sweeps=2000, seed=seed2)
        n_feas, n_tot, best = 0, 0, np.inf
        for d in ss.data(fields=["sample", "num_occurrences"]):
            occ = int(d.num_occurrences); n_tot += occ
            _, oe, nc, cost = t.feasibility(d.sample, c2, C2)
            if oe and nc:
                n_feas += occ
                if cost < best:
                    best = cost
        feas_rate = n_feas / n_tot if n_tot else 0.0
        best = None if np.isinf(best) else int(best)
        opt2 = t.true_optimum(c2, C2, time_limit=8)

    m = st.columns(3)
    m[0].metric("Feasibility rate", f"{100*feas_rate:.0f}%")
    m[1].metric("Best feasible cost", "—" if best is None else best)
    m[2].metric("Gap to optimum", "—" if (best is None or not opt2) else f"{gap(best, opt2)}%")

    # Red/green validation boxes — kept as-is per user request
    if A1 < cmax + 1:
        st.error(f"A1 = {A1:.1f} is **below** the safe bound ({cmax + 1}). "
                 "Expect feasibility to fall — the penalty is too weak to force "
                 "every job to be assigned.")
    else:
        st.success(f"A1 = {A1:.1f} is at/above the safe bound — feasibility should hold.")

    # small sweep so the relationship is a curve, not a point
    if st.checkbox("Show full penalty sweep", key="t2sweep"):
        A1_grid = np.linspace(1, 2 * (cmax + 1), 12)
        rates = []
        for a1 in A1_grid:
            bqm, _, _ = t.build_qubo(c2, C2, A1=a1, A2=a1)
            ss = t.SimulatedAnnealingSampler().sample(bqm, num_reads=40, num_sweeps=1500, seed=seed2)
            nf = sum(int(d.num_occurrences) for d in ss.data(fields=["sample", "num_occurrences"])
                     if all(t.feasibility(d.sample, c2, C2)[1:3]))
            nt = sum(int(d.num_occurrences) for d in ss.data(fields=["num_occurrences"]))
            rates.append(100 * nf / nt if nt else 0)
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(A1_grid, rates, "o-", color=SA_C)
        ax.axvline(cmax + 1, color=BOUND_C, ls="--", label=f"safe bound = {cmax+1}")
        ax.set_xlabel("penalty weight A1"); ax.set_ylabel("feasibility %")
        ax.set_ylim(-5, 105); ax.legend(); ax.grid(alpha=0.3)
        st.pyplot(fig)


# =========================================================================== #
# TAB 3 — ENCODING FIX                                                         #
# =========================================================================== #
with tab3:
    st.subheader("The encoding fix: one-hot vs log")
    st.caption("ORBIT flips one bit at a time. The one-hot encoding ties A bits "
               "together per job, so ORBIT gets trapped and lands well above "
               "optimal. The log encoding uses ⌈log₂A⌉ bits where every pattern "
               "is valid.")

    cc = st.columns(3)
    N3    = cc[0].slider("Jobs (N)", 4, 18, 10, key="t3N")
    conf3 = cc[1].slider("Conflicts", 0, 20, 5, key="t3conf")
    seed3 = cc[2].number_input("Seed", 0, 999, 0, key="t3seed")

    if not ORBIT_OK:
        st.info("ORBIT is required for this tab. Install it locally to see the comparison.")
    elif st.button("Run both encodings", type="primary", key="t3run"):
        with st.spinner("Running ORBIT on both encodings…"):
            opt, oh, lg = solve_orbit_both(N3, conf3, seed3)
        m = st.columns(3)
        m[0].metric("Exact optimum", "—" if opt is None else opt)
        m[1].metric("ORBIT one-hot", "—" if oh is None else oh,
                    None if (oh is None or not opt) else f"+{gap(oh, opt)}%")
        m[2].metric("ORBIT log", "—" if lg is None else lg,
                    None if (lg is None or not opt) else f"+{gap(lg, opt)}%")

        fig, ax = plt.subplots(figsize=(6, 3.4))
        labels, vals, cols = [], [], []
        if opt is not None: labels.append("Exact\noptimum"); vals.append(opt); cols.append(OPT_C)
        if lg  is not None: labels.append("ORBIT\nlog");     vals.append(lg);  cols.append(ORBIT_C)
        if oh  is not None: labels.append("ORBIT\none-hot"); vals.append(oh);  cols.append(GREEDY_C)
        ax.bar(labels, vals, color=cols)
        ax.set_ylabel("solution cost (lower = better)")
        ax.set_title("Same instance, same solver — only the encoding differs")
        st.pyplot(fig)
        if opt is not None and lg is not None and oh is not None:
            st.success(f"Log encoding lands {gap(lg, opt)}% from optimal vs "
                       f"{gap(oh, opt)}% for one-hot — the encoding, not the "
                       "hardware, was the limitation.")