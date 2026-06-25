# Team 49 — Agentic Scheduler Dashboard

Interactive demo of the QUBO job-scheduling solution.

## Setup (local, with ORBIT)
```bash
pip install -r requirements.txt
pip install -e ./orbit-0.6.0      # the challenge-provided ORBIT package
python3 -m streamlit run app.py
```

`team49.py` holds all solver code (shared with the notebook). `app.py` is the UI.
If ORBIT isn't installed, the app still runs — greedy / SA / exact optimum work,
and ORBIT panels show a notice.

## Tabs
1. **Solve** — set a workload (N jobs, A agents, conflicts), compare greedy /
   simulated annealing / ORBIT, and see the assignment heatmap + per-agent load.
2. **Tune the QUBO** — move the penalty weight and watch feasibility break when it
   drops below the safe Lucas bound (A1 = c.max()+1).
3. **Encoding fix** — one-hot vs log encoding for ORBIT, showing the gap to optimum
   collapse from ~30–50% (one-hot) to near 0% (log).

## Notes
- ORBIT (log encoding) requires A = 4.
- Live solves are capped at small N to stay responsive; results are cached.
