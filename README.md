# Risk-Aware Credit Line Management With Reinforcement Learning

AAI6740: Applied Reinforcement Learning, Northeastern University.
Group project by Om Patel, Shivam Dubey, Yash Jain, and Sudeep Suresh.

Each month, a card issuer decides whether to decrease, hold, or increase each account's credit limit.
We model this as a 108-state Markov decision process over a 60-month account life, train a tabular
Q-learning baseline (Phase 1), and improve on it with Dyna-Q (final capstone).

| File | Contents |
|---|---|
| `AAI6740_Final_Group_Report.docx` | Final capstone report: Dyna-Q, MDP update, results across five seeds, ethical risk assessment, executive summary |
| `AAI6740_Final_Capstone_Notebook.ipynb` | Code behind every number and figure in the final report |
| `AAI6740_Midterm_Group_Report.docx` | Phase 1 report: MDP formulation and Q-learning baseline |
| `AAI6740_Midterm_Baseline_Notebook.ipynb` | Phase 1 code |
| `figures/` | Figures saved by the notebooks (`fig*` = Phase 1, `capstone_fig*` = final) |

## Running the final notebook

[Open in Google Colab](https://colab.research.google.com/github/omunite215/Project_Credit_Line_Management/blob/main/AAI6740_Final_Capstone_Notebook.ipynb),
then choose **Runtime → Run all**. The notebook installs its one missing dependency (`gymnasium`) and fixes
every random seed, so the numbers match the report. A full run takes about two minutes on a laptop.

To run locally: Python 3.12+ with `numpy`, `matplotlib`, and `gymnasium`.

## Headline result

Dyna-Q earns 243.8 ± 3.3 profit per account across five seeds (96% of the exact dynamic-programming optimum),
against 205.5 ± 9.2 for the Phase 1 baseline. All results come from a hand-specified customer simulator,
not real account data.
