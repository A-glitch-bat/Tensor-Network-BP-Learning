# Tensor network contraction with belief propagation

This repository experiments with belief propagation on small tensor networks, comparing exact partition functions with Bethe approximations and studying convergence on tree, ring, chain, and grid graphs.

## Reproduce the CSV files and plots

Install NumPy, pandas, and Matplotlib, then run the scripts from the repository root:

```bash
python main.py
python complex_dynamics.py
python make_plots_2.py
```

`main.py` creates `BP_simple_graph_results.csv`; `complex_dynamics.py` creates `BP_fixed_points.csv`, `BP_trajectories.csv`, and the four `BP_stage3_*.png` files. `make_plots_2.py` reads `BP_simple_graph_results.csv` and creates `bp_interaction_error.pdf`.

## Console-only results

Some scripts report their results only in the terminal:

- `python test.py` prints, for each small network, exact and Bethe partition functions, relative error, convergence status, and iteration count.
- `python test_belief_propagation.py` prints explicit partition-function checks and example BP messages for a square and a chain.
- `python confirm_oscillation.py` prints BP convergence differences for iterations 991-1000 on a 3x3 grid, including one-step and two-step changes.
- `python make_plots_2.py` additionally prints the total number of trials and the counts of converged and non-converged runs.
- `python main.py` prints each network and seed's final messages, followed by the complete results table.
- `python complex_dynamics.py` prints convergence and fixed-point summaries for the 3x3 and 4x4 grids, plus the distribution of symmetric and asymmetric final states.

## References

- Yedidia, Freeman and Weiss, "Constructing free-energy approximations and generalized belief propagation algorithms," *IEEE Transactions on Information Theory*, 2005.
- Tindall et al., "Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment," *PRX Quantum*, 2024.
- Robeva and Seigal, "Duality of Graphical Models and Tensor Networks," *Information and Inference: A Journal of the IMA*, 2019.

The complete BibTeX entries are available in `article_list.txt`.
