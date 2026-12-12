# Risk-Aware Credit Line Management With Reinforcement Learning

AAI6740: Applied Reinforcement Learning (Professor Mitchell Harris), Northeastern University.
Group project by Om Patel, Shivam Dubey, Yash Jain, and Sudeep Suresh.

Each month, a card issuer decides whether to decrease, hold, or increase each account's credit limit.
We model this as a 108-state Markov decision process over a 60-month account life, train a tabular
Q-learning baseline (Phase 1), and improve on it with Dyna-Q (final capstone). The simulator's dynamics
are known to us but not to the agents, so every policy is scored exactly by backward induction and
compared against the true dynamic-programming optimum.

All results come from a hand-specified customer simulator, not real account data.

![Greedy-policy profit during training, mean of five seeds with 95% confidence intervals](figures/capstone_fig4_learning_curves_ci95.png)

## Results

Exact expected lifetime profit per account after 15,000 training episodes, five seeds per learner (mean ± SD).
C1 to C3 are the deployment criteria set in Phase 1: **C1** profit at least the Always-Hold champion's,
**C2** a default rate at least 5 points below the champion's, **C3** a coefficient of variation across seeds of at most 3%.

| Policy | Profit | % of optimum | Default | Attrition | C1 | C2 | C3 |
|---|---|---|---|---|:-:|:-:|:-:|
| Always-Hold champion | 210.6 | 83.1% | 48.8% | 30.8% | | | |
| Phase 1 baseline (Q-learning, α = 0.05) | 205.5 ± 9.2 | 81.1% | 40.0% | 44.2% | ✗ | ✓ | ✗ |
| Q-learning, count-based α (ablation) | 235.4 ± 5.0 | 92.9% | 42.1% | 37.4% | ✓ | ✓ | ✓ |
| **Dyna-Q (advanced method)** | **243.8 ± 3.3** | **96.2%** | 42.1% | 38.0% | ✓ | ✓ | ✓ |
| Guardrailed Dyna-Q (λ = 300) | 218.5 ± 2.7 | 86.2% | 40.3% | 43.4% | ✓ | ✓ | ✓ |
| Month-aware optimum (DP) | 253.4 | 100% | 43.3% | 37.3% | | | |

- **Dyna-Q beats the baseline reliably.** Its 95% CI for final profit, [239.8, 247.9], does not overlap the
  baseline's, [194.0, 217.0] (exact permutation test p = 0.008). Its worst seed (238.4) beats the baseline's best (215.6).
- **It needs far less experience.** Dyna-Q stays above the champion from episode 1,000 and above the baseline's
  final profit from episode 900, about one-seventeenth of the baseline's training.
- **Its policy settles.** Late in training, 3.1% of its visit-weighted decisions change per 500 episodes, against 35.6% for the baseline.
- **The Phase 1 MDP holds up.** Seeing tenure in three buckets instead of the exact month costs 0.11% of achievable profit,
  so the 108-state formulation is unchanged.
- **The ethical risk shows up in the policy.** The unconstrained agents' main lever against default is raising the
  limits of customers who are behind on payments (about 1.2 times per account). A guardrail that forbids those raises,
  plus a default penalty (λ = 300) applied during training only, still meets all three criteria. The cost falls on
  customers as attrition (43.4% vs. 30.8% for the champion).

We recommend the guardrailed agent as the deployment candidate. Before any live use, it should be re-trained on
dynamics estimated from historical accounts and run in shadow mode, where it recommends and a human decides.

## The MDP

| Element | Definition |
|---|---|
| State | utilization (4 levels) × payment behavior (3) × risk bucket (3) × tenure bucket (3) = 108 states |
| Actions | Decrease, Hold, Increase, once per monthly billing cycle |
| Reward | monthly revenue that rises with utilization, minus an action cost and an over-limit penalty; −200 on default, −30 on attrition, +10 for reaching month 60 |
| Discount, episode | γ = 0.995; one account life, ending at default, attrition, or month 60 |

## Methods

| Learner | Update |
|---|---|
| Phase 1 baseline | Q-learning with a constant step size α = 0.05 |
| Count-based α (ablation) | Q-learning with α = 1/N(s,a)^0.6, the improvement planned in Phase 1 |
| Dyna-Q | the baseline's Q-learning update, plus a learned count-based model of the stochastic transitions and one expected-update planning sweep after each episode |

All learners share the same simulator, ε-greedy schedule (0.5 → 0.02), discount, and five seeds.
The guardrailed variant adds an action mask (no increases for poor payers) and a default penalty λ on the training reward.

## Files

| File | Contents |
|---|---|
| [`AAI6740_Final_Group_Report.docx`](AAI6740_Final_Group_Report.docx) | Final capstone report: Dyna-Q, MDP update, results across five seeds, ethical risk assessment, executive summary |
| [`AAI6740_Final_Capstone_Notebook.ipynb`](AAI6740_Final_Capstone_Notebook.ipynb) | Code behind every number and figure in the final report and presentation |
| [`AAI6740_Final_Presentation.pdf`](AAI6740_Final_Presentation.pdf) / [`.pptx`](AAI6740_Final_Presentation.pptx) | Final presentation (19 slides); the speaker script is in the slide notes of the `.pptx` |
| [`AAI6740_Midterm_Group_Report.docx`](AAI6740_Midterm_Group_Report.docx) | Phase 1 report: MDP formulation and Q-learning baseline |
| [`AAI6740_Midterm_Baseline_Notebook.ipynb`](AAI6740_Midterm_Baseline_Notebook.ipynb) | Phase 1 code |
| [`figures/`](figures/) | Figures saved by the notebooks (`fig*` = Phase 1, `capstone_fig*` = final; `capstone_fig4` is the 95% CI version used in the slides) |

## Running the final notebook

[Open in Google Colab](https://colab.research.google.com/github/omunite215/Project_Credit_Line_Management/blob/main/AAI6740_Final_Capstone_Notebook.ipynb),
then choose **Runtime → Run all**. The notebook installs its one missing dependency (`gymnasium`) and fixes
every random seed, so the numbers match the report. A full run takes about 8 minutes on a laptop CPU
(it trains 45 agents for 15,000 episodes each); a free Colab CPU may take somewhat longer.

To run locally: Python 3.10+ with `numpy`, `matplotlib`, and `gymnasium`. The committed outputs were produced
in a clean Python 3.12 environment.

## Limitations

- The customer-response probabilities are hand-specified and stationary. Every number above holds only if real
  customers respond as the simulator assumes.
- Dyna-Q cuts limits 3.7 times per account over its life and the guardrailed agent 4.5 times, against none for the
  champion. Each cut is an adverse action that must be explained to the customer, which the profit numbers do not capture.

## References

- Sutton, R. S. (1991). Dyna, an integrated architecture for learning, planning, and reacting. *ACM SIGART Bulletin, 2*(4), 160–163.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292.

Full APA references are in the final report.
