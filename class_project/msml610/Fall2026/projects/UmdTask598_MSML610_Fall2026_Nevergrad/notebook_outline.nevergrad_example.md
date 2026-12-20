# Notebook Outline: nevergrad.example.ipynb

- Cell-by-cell description of the end-to-end example notebook of the MSML610
  Nevergrad project, as built: each section condenses the markdown of its cell,
  and the notebook stays the source of truth for the numbers
  - Spec and design decisions: `Docs/PROJECT_PLAN.md`, sections 6-8
  - Each `## Cell` unit is six notebook cells:
    - A Goal markdown cell, under the `## Cell` header
    - A Description markdown cell, with the Inputs and the Panels
    - One code cell
    - A Guided usage markdown cell, then an Implementation markdown cell
    - A code cell that calls `hintros.print_obj_info()` on the cell's main
      functions, to show their signatures and link to their source
  - Cell 7.3 is a markdown table, with no code cell
- Conventions of the implementation:
  - The notebook only orchestrates: every computation and plot lives in
    `nevergrad_utils.py`, imported as `utils`, with unit tests in
    `test/test_nevergrad_utils.py`
  - Pipeline functions keep descriptive names, since `nevergrad.API.ipynb`
    shares the module
  - Plot and table functions of this notebook use the `cellN_M_` prefix of
    their cell
  - Inputs are plain variables at the top of a code cell, e.g., `test_year =
    2023`: edit one and rerun the cell
  - The optimizer runs of Parts 4-7 are slow, so `load_or_run_fronts()` and
    `fill_fronts_cache()` cache each run in `data/fronts_optimization_tweaks/`
    (git-ignored), and later runs only load them
  - The notebook runs end-to-end after a kernel restart, and headless through
    the paired `nevergrad.example.py` on a full cache

# Notebook Front Matter

## Title Cell

- Title: `# Nevergrad: Cost-Aware Multi-Objective Portfolio Allocation`
- Scope bullet: use the multi-objective `ask`/`tell` loop of Nevergrad to choose
  weights and a rebalancing frequency for nine ETFs, then test the chosen
  portfolios on years the optimizer never saw
- The pedagogical arc:
  - Data and walk-forward folds
  - Baselines to beat: equal weight and minimum variance
  - Cost-aware objectives and the 40% cap
  - Pareto fronts with `NGOpt` and `RandomSearch`
  - Out-of-sample evaluation against the baselines
  - Robustness across seeds and cost levels
  - Bonus objectives, and the comparison with Optuna and Ax

## Setup Cells

- A pinned `!pip install` cell, as the course dependency policy asks:
  `nevergrad==1.0.12`, `scipy==1.18.1`, and `yfinance==1.7.0`, then their
  versions
- Third-party imports cell:
  - `%load_ext autoreload` and `%autoreload 2`
  - `logging`, `numpy`, and `pandas`
- Last setup cell:
  - Imports `helpers.hintrospection`, `helpers.hio`, `helpers.hnotebook`, and
    `nevergrad_utils as utils`
  - Calls `hnotebook.config_notebook()`, then `utils.init_loggers(_LOG)`
  - Ends with the `display` fallback, so the paired `.py` file runs as a script

# Part 1: Data and Walk-Forward Folds

## Cell 1.1: Load Returns From the Checksummed Cache

**Goal**
- Load the daily simple returns of the nine ETFs, from 2006-02-07 to 2025-12-31
- Show why every result loads from a cache: Yahoo restates adjusted prices, so a
  new download never reproduces the cached file

**Inputs**
- `data_source`: `"etf"` for the nine ETFs, or `"french"` for the Ken French
  fallback if Yahoo blocks requests

**Panels**
- `Returns table`: first rows of the returns, one column per ETF
- `Comments`:
  - Shape, first date, and last date
  - Fetch date and checksum prefix, from `data_provenance.json`
  - Largest absolute daily return, with its ETF and date

**Guided usage**
- Compare the first date with the launch of DBC in February 2006
  - Observe that the data starts on 2006-02-07: the days before the first DBC
    price were dropped, so every ETF has a return on every day
- Read the largest daily move
  - Observe EEM +22.8% on 2008-10-13: a real crisis move, below the 25% limit
    that `check_returns()` enforces

**Implementation** `utils.load_returns(data_source)`
- Reads `data/etf_prices.csv` with `load_data()`, which rejects a file whose
  SHA-256 does not match `data_provenance.json`
- Converts prices to simple returns with `compute_returns()`, then validates
  them with `check_returns()`: no missing values, dates in order, and no daily
  move above 25%

## Cell 1.2: Risk, Return, and Correlation per ETF

**Goal**
- Place each ETF on the risk-return trade-off that the optimizer searches:
  annualized return against annualized volatility
- See that correlations change over time, so diversification is not guaranteed

**Inputs**
- `period`: `"all"` for 2006-2025, or one calendar year, e.g., `2008` or `2022`

**Panels**
- `Risk-return table`: annualized return and volatility of each ETF over
  `period`
- `Correlation matrix`: 9 x 9 correlations of daily returns over `period`
- `Comments`: return and volatility of SPY and IEF, and their correlation

**Guided usage**
- Set `period` to `"all"`
  - Observe SPY at 12.2% return and 19.4% volatility, against IEF at 3.6% and
    6.9%: no ETF wins on both objectives
- Set `period` to `2008`, then `2022`
  - Observe the SPY-IEF correlation move from -0.47 to +0.19: in 2022 stocks
    and bonds fell together, so diversification failed

**Implementation** `utils.annualized_return(returns)`,
`utils.annualized_volatility(returns)`
- Scales the mean daily return by 252 trading days, and the sample standard
  deviation of daily returns by $\sqrt{252}$, which assumes the daily returns
  are uncorrelated
- Leaves the correlations to `pandas.DataFrame.corr()`

## Cell 1.3: Walk-Forward Folds Without Look-Ahead

**Goal**
- Split the data into 15 folds: 5 training years, then the next test year,
  rolled forward one year at a time
- Builds on Cell 1.1: every estimate later in the notebook sees only the
  training slice of its fold

**Inputs**
- `returns`: the daily returns of Cell 1.1

**Panels**
- `Fold table`: start, end, and number of days of each training and test slice,
  one row per test year
- `Comments`: number of folds, and number of days in the first training window

**Guided usage**
- Follow one test year down the table
  - Observe that it becomes the last training year of the next fold, never the
    other way around
- Look at the fold of 2011
  - Observe a training window from 2006-02-07 with 1,235 days: about 4.9 years
    instead of 5

**Implementation** `utils.get_fold_table(returns, num_train_years=5)`
- Finds the test years with `get_test_years()`: every year after the first 5
- Cuts each fold with `split_fold()`, which fails unless the training data ends
  before the test year starts
- Records the first date, last date, and number of days of each slice

# Part 2: Baselines to Beat

## Cell 2.1: Drift, Rebalancing, and Turnover

**Goal**
- Show how a fixed-weight portfolio is held through a year:
  - Weights drift as prices move
  - Rebalancing trades them back to target
  - Each trade pays `cost_bps` per unit of turnover
- Explain why a simulation replaces `returns @ w`, which hides the daily trades
  needed to hold fixed weights

**Inputs**
- `test_year`: the year to simulate, 2011-2025
- `cost_bps`: cost per unit of turnover, 0-50 basis points

**Panels**
- `Turnover table`: one row per rebalancing frequency (monthly, quarterly,
  annual), with the total turnover and the net return of the equal-weight
  portfolio in `test_year`
- `Comments`: `test_year` and `cost_bps`

**Guided usage**
- Set `test_year` to `2023`
  - Observe a turnover of 0.214 when monthly, 0.093 when quarterly, and 0.000
    when annual: a single year starts at its target, so annual never trades
    here; in the chained table of Cell 2.3 it pays the year-start trade
- Raise `cost_bps` from 10 to 50
  - Observe the net return of each row fall by about 0.004 times its turnover,
    and the annual row not move

**Implementation** `utils.simulate_portfolio(returns, target_weights,
rebal_freq, cost_bps, initial_weights)`
- Flags the first trading day of each month, quarter, or year with
  `get_rebalance_days()`
- Between flagged days nothing trades: each ETF's holding grows by the product
  of $(1 + r)$, the day's gross return comes from the change in the portfolio's
  value, and the weights drift as $w \leftarrow w (1 + r) / (1 + w \cdot r)$
- On each flagged day, charges `cost_bps` / 10,000 times the turnover
  $\sum_i |w_i^{target} - w_i|$, measured from the drifted weights of the day
  before
- Computes all the days at once with NumPy, without a loop over the days: it
  agrees with a day-by-day loop to within 1e-14, and runs about 10 times faster

## Cell 2.2: Why Minimum Variance Needs a Solver

**Goal**
- Show that the closed form $w \propto \Sigma^{-1} \mathbf{1}$ goes short in
  every fold, so the long-only portfolio needs a numerical solver
- Show that clipping the shorts to 0 is not the long-only optimum
- Builds on Cell 1.2: the closed form hedges ETFs that move together

**Inputs**
- `test_year`: the fold whose weights are compared, 2011-2025

**Panels**
- `Weights by method`: closed-form, clipped, solver, and equal weights of each
  ETF in the fold of `test_year`; negative weights are shorts
- `Method table`: one row per fold, with the number of closed-form shorts, the
  training volatility of clipping and of the solver, and the largest weight of
  the solver
- `Comments`: the row of `test_year` in the method table

**Guided usage**
- Set `test_year` to `2023`
  - Observe the closed form short 4 ETFs, mostly TLT at -0.44 against IEF at
    +1.41: a hedge between two Treasury funds that move together
  - Observe clipping reach 6.16% training volatility, against 5.76% for the
    solver
- Scan the `solver_vol` and `clip_vol` columns
  - Observe the solver never above clipping: the function asserts it, since
    only a solver that stopped early could lose
- Scan the `top_weight` column
  - Observe IEF at 61-82% in every fold, above the 40% cap of Part 3: the
    baseline is deliberately left uncapped, as the spec defines it

**Implementation** `utils.cell2_2_get_min_variance_table(returns,
num_train_years=5)`
- Solves the closed form with `closed_form_min_variance_weights()`:
  `numpy.linalg.solve` on the annualized training covariance
- Clips and renormalizes it with `clip_and_renormalize()`
- Solves the long-only problem with `min_variance_weights()`: SLSQP on the
  annualized covariance, with analytic gradients and `ftol=1e-12`; with
  `max_weight=0.4` it gives a capped version
- Compares the training volatilities with `annualized_volatility()`

## Cell 2.3: The Walk-Forward Baseline Table

**Goal**
- Score both baselines on every test year:
  - Sharpe ratio with the T-bill rate of the test year
  - Turnover, including the year-start trade from the previous holdings
- Fix the numbers that the Nevergrad portfolio must beat in Part 5

**Inputs**
- `cost_bps`: cost per unit of turnover: 0, 10, or 25 basis points
- `rebal_freq`: rebalancing frequency of both baselines, monthly by default

**Panels**
- `Baseline table`: one row per test year, with the T-bill rate (`rf`) and the
  Sharpe ratio and turnover of equal weight (`ew_`) and min variance (`mv_`)
- `Comments`: mean of each column, and number of years min variance beats equal
  weight

**Guided usage**
- Read the means at 10 basis points
  - Observe a mean Sharpe of 0.77 for min variance against 0.69 for equal
    weight, but min variance wins only 7 of the 15 years
- Look at 2022
  - Observe both Sharpe ratios negative (-1.20 and -1.59): stocks and bonds
    fell together, as the +0.19 correlation of Cell 1.2 showed
- Look at 2023 and 2024
  - Observe min variance near 0, then -0.60, while T-bills paid 4.83% and
    5.13%: a bond-heavy portfolio earned less than a riskless loan, and the
    2023 training window averaged only 1.15%, which is why each test year uses
    its own rate
- Compare the turnover columns
  - Observe equal weight trading more in total (0.28 against 0.22 a year): its
    volatile ETFs drift and need monthly corrections
- Move `cost_bps` from 0 to 25
  - Observe both mean Sharpe ratios fall by about 0.01: at these costs the
    year-to-year swings dominate

**Implementation** `utils.get_baseline_table(returns, rf_monthly, rebal_freq,
cost_bps, num_train_years)`
- Fits equal weights and `min_variance_weights()` on each training slice
- Simulates the test year with `simulate_portfolio()`, starting from the
  holdings that the same baseline ended the previous year with
- Scores it with `sharpe_ratio()`, using `annualized_risk_free_rate()` of the
  T-bills of the test year, and sums the daily turnover

# Part 3: Cost-Aware Objectives and the 40% Cap

## Cell 3.1: Map Any Vector to Long-Only Weights

**Goal**
- Show how the optimizer can search over unconstrained real numbers, while a
  portfolio needs weights that are >= 0 and sum to 1 (long-only, fully
  invested)
- The softmax maps any vector `x` to such weights: $w_i = e^{x_i} / \sum_j
  e^{x_j}$
- Note the caveat: the softmax can bring a weight close to 0, never to 0

**Inputs**
- `raw_vector`: one random real number per ETF, with seed 0
- `scales`: the factors that multiply it, 0 (flat), 1, and 3 (sharp)

**Panels**
- `Raw vector`: bars of the 9 unconstrained values
- `Weights`: the softmax weights at each scale, with the 40% cap as a dashed
  line
- `Weights table`: the numbers behind the bars, and the sum of each column

**Guided usage**
- Read the `scale 0` column
  - Observe 11.11% for every ETF: with all values equal, the softmax gives equal
    weights, whatever the vector
- Read the `scale 3` column
  - Observe GLD, the largest raw value, take 61.9%, above the 40% cap, while
    DBC, the smallest, keeps 0.15%: small, never 0
- Read the sums
  - Observe 1.000000 at every scale: any vector the optimizer proposes is a
    valid long-only portfolio; the cap is the one rule the softmax does not
    enforce, so Cell 3.3 adds it

**Implementation** `utils.to_weights(x)`
- Subtracts the largest value before taking the exponential: the weights do not
  change, and large values do not overflow
- Divides by the sum, so the weights add up to 1
- `cell3_1_plot_softmax()` draws the bars

## Cell 3.2: Two Losses: Volatility and Net Return

**Goal**
- Compute the two losses of a portfolio on a training window, `[volatility,
  -net_return]`, both minimized: low risk and high return after costs pull
  against each other
- Builds on Cell 2.1: the cost comes from the turnover of the same simulator

**Inputs**
- `test_year`: its training window holds the 5 years before it
- Three portfolios, rebalanced monthly: equal weight, min variance of Cell 2.2,
  and 60% SPY / 40% IEF
- Two costs: `cost_bps` of Cell 2.1, and 50 basis points

**Panels**
- `Loss table`: per portfolio and cost, the two losses, the gross return before
  costs, and the turnover a year

**Guided usage**
- Compare equal weight with min variance
  - Observe the volatility loss fall from 0.1106 to 0.0576, and the return loss
    rise from -0.0394 to -0.0134: the trade-off of Cell 1.2 as two numbers
- Compare 60/40 with equal weight
  - Observe more risk (0.1270) and more return (6.44% after costs): no
    portfolio here is best on both losses, so there is no single best
    portfolio, only a front
- Raise the cost from 10 to 50 basis points
  - Observe the volatility loss unchanged, and the return loss rise by 0.004
    times the turnover, e.g., from -0.0394 to -0.0382 for equal weight, which
    trades 0.31 of the portfolio a year

**Implementation** `utils.portfolio_losses(weights, rebal_freq, train_returns,
cost_bps, sigma)`
- Computes the volatility as $\sqrt{w^T \Sigma w} \cdot \sqrt{252}$, from the
  daily covariance $\Sigma$ of the training window
- Takes `sigma`, the covariance already annualized, from `run_optimizer()`,
  which computes it once per run; without it, the function computes its own
- Computes the net return as the yearly mean of the net daily returns of
  `simulate_portfolio()`, at the portfolio's own frequency and cost
- Returns `[volatility, -net_return]`: Nevergrad minimizes every loss, so the
  return enters with its sign flipped
- `cell3_2_get_loss_table()` scores each portfolio at each cost, and adds the
  gross return and turnover of the same path without costs

## Cell 3.3: The 40% Cap as a Cheap Constraint

**Goal**
- Express the cap the way Nevergrad expects: a function of a candidate that
  returns a number `>= 0` when the constraint holds
- See which portfolios the cap rejects

**Inputs**
- The three softmax vectors of Cell 3.1, 60/40 SPY/IEF of Cell 3.2, and the min
  variance portfolio of each fold, from the table of Cell 2.2

**Panels**
- `Cap table`: the room under the cap, `0.40 - max(weights)`, of each
  portfolio: negative means rejected

**Guided usage**
- Read the softmax rows
  - Observe +0.289 at scale 0, where every weight is 1/9, and -0.219 at scale
    3, where GLD holds 61.9%: the cap rejects the sharp vector
- Read the min variance rows
  - Observe a negative room in every fold: IEF takes 61-82% of the lowest-risk
    portfolio, which is why the min variance baseline was left uncapped
  - Observe 60/40 rejected too, by its 60% of SPY
- The cap is checked before a candidate is scored: Cell 4.2 shows that none of
  10,000 evaluated candidates breaks it

**Implementation** `utils.cap_constraint(value)`
- Decodes the weights with `to_weights()` and returns `0.40 - max(weights)`
- Nevergrad's `register_cheap_constraint()` treats a float `>= 0` as satisfied,
  so the room under the cap is the natural value to return
- Is registered on the search space of Cell 4.1; "cheap" means it runs before
  the losses, so a rejected candidate costs no simulation
- `cell3_3_get_cap_table()` measures the room of each portfolio

# Part 4: Pareto Fronts With Nevergrad

## Cell 4.1: Search Space Over Weights and Rebalancing

**Goal**
- Build the search space of the portfolio problem: an `ng.p.Dict` of `weights`
  (an `ng.p.Array` of 9 real numbers, mapped by the softmax of Cell 3.1) and
  `rebal` (an `ng.p.Choice` of three frequencies), with the cap of Cell 3.3
  registered on it
- Seed the space's own random generator before its first use, so the runs
  reproduce
- The same parts as Cells 2.1-2.6 and 4.2 of `nevergrad.API.ipynb`, on the real
  problem

**Inputs**
- A seed of 0, then of 1

**Panels**
- `Candidates`: 5 candidates drawn from the space, decoded to their frequency,
  room under the cap, and weights
- `Comments`: the dimension of the space, and whether the same seed gives the
  same candidates

**Guided usage**
- Read the dimension
  - Observe 12: the 9 raw values of the weights, and 3 scores of the `Choice`,
    whose highest score picks the frequency
- Read the `room_under_cap` column
  - Observe 2 of the 5 candidates over the cap (SPY 40.7%, VNQ 42.4%): sampling
    ignores the constraint; the optimizer's `ask()` enforces it
- Read the comments
  - Observe the same candidates for the same seed, and others for seed 1: the
    seed sits on the space, so no other random draw can change a run

**Implementation** `utils.make_parametrization(num_assets, seed)`
- Composes `ng.p.Dict`, `ng.p.Array`, and `ng.p.Choice`, then registers
  `cap_constraint()` with `register_cheap_constraint()`
- Seeds the space's own generator with `random_state.seed()`, not NumPy's
  global one, which anything else in the process could also draw from
- `cell4_1_get_candidates()` draws with `sample()` and decodes each candidate

## Cell 4.2: One Fold With the ask/tell Loop

**Goal**
- Run `NGOpt` on one training window with the `ask`/`tell` loop, telling it the
  list of two losses, then read its Pareto front: the candidates that no other
  candidate beats on both losses
- Check convergence: the front should stop moving as the budget grows
- The loop of Part 5 of `nevergrad.API.ipynb`, on the real problem

**Inputs**
- `test_year` of Cell 3.2, `cost_bps` of Cell 2.1, seed 0
- Budgets of 1,000, 3,000, and 10,000 evaluations, from the cached runs

**Panels**
- `Evaluated candidates`: every candidate of the 10,000-evaluation run in gray,
  and its front colored by rebalancing frequency
- `Budget table`: per budget, the front size, its hypervolume (the area it
  dominates, Cell 4.3), and its range of volatility and return
- `Comments`: how many candidates broke the cap, and the frequencies tried

**Guided usage**
- Read the plot
  - Observe the front as the upper-left edge of the gray cloud: for each
    volatility, the highest net return any candidate reached
  - Observe 482 of its 484 points quarterly, and 6,659 of the 10,000
    candidates quarterly, twice the 3,301 of `RandomSearch`, which draws them
    at random: the search moved toward the frequency that pays
- Read the budget table
  - Observe the front fill in, 57, 222, then 484 points, while its hypervolume
    grows by +2.7%, then only +0.3%: the front settles by 10,000 evaluations,
    and its last step is far smaller than the 8.6% by which `NGOpt` beats
    `RandomSearch` in this fold (Cell 4.3)
- Read the comments
  - Observe no candidate over the cap: the cheap constraint of Cell 3.3 rejects
    them inside `ask()`, before any simulation

**Implementation** `utils.run_optimizer(name, train_returns, budget, cost_bps,
seed)`
- Tells the reference point `REFERENCE_LOSSES` first, with
  `ng.p.MultiobjectiveReference()`: the worst corner the hypervolume counts
  from
- Computes the annualized training covariance once, then loops `ask()`, decodes
  the candidate with `to_weights()`, computes `portfolio_losses()` with that
  covariance, and calls `tell()` with the list of two losses; with two losses,
  `NGOpt` runs differential evolution (DE)
- Returns every candidate and `pareto_front()`, both as tables
- `load_or_run_fronts()` caches both tables on disk, under a name that holds
  every input; `cell4_2_get_budget_table()` loads one run per budget, and
  `cell4_2_plot_candidates()` draws the plot

## Cell 4.3: NGOpt Versus RandomSearch at Equal Budget

**Goal**
- Compare the training fronts of `NGOpt` and `RandomSearch` at the same budget:
  10,000 evaluations each, seed 0, 10 basis points
- Measure "better front" with the hypervolume: the area a front dominates, up
  to a worst corner of 40% volatility and -10% net return

**Inputs**
- `test_year`: the fold whose two fronts are drawn, 2011-2025
- `cost_bps`: 10 basis points, the cost of the cached runs

**Panels**
- `Training fronts`: both fronts of `test_year`, each with the area it dominates
  shaded
- `Hypervolume gap`: one bar per fold, the hypervolume of `NGOpt` above that of
  `RandomSearch`, in % of the latter, with `test_year` highlighted
- `Comments`: both hypervolumes and front sizes in `test_year`, and the number
  of folds `NGOpt` wins

**Guided usage**
- Set `test_year` to `2023`
  - Observe the 484 `NGOpt` points above the 25 `RandomSearch` points at every
    volatility both reach, by 0.7 to 2.0 points of yearly net return: a
    hypervolume of 0.0639 against 0.0589, 8.6% more
- Read the bars
  - Observe `NGOpt` ahead in all 15 folds, by 0.2% (2011) to 8.6% (2023), 5.2%
    on average: a clear edge, but a modest one
- Set `test_year` to `2011`
  - Observe one `RandomSearch` point above the `NGOpt` front, at 21.8%
    volatility, by 0.80 points: `NGOpt`'s front stops at 19.6% volatility, and
    its lead shrinks to 0.2%, the closest fold
  - Such points also appear in 2014 (two), 2018, and 2019, so every
    `RandomSearch` point is dominated in 11 of 15 folds
- Compare the point counts
  - Observe 484 against 25 here, and a median of 95 against 22 over the folds:
    the count keeps growing with the budget while the area settles, so the area
    decides which front is better
- Keep the scope in mind
  - These runs use one seed, and DE is sensitive to tiny changes: replacing the
    simulator's day-by-day loop (Cell 2.1) changed the losses by less than
    1e-13, yet every `NGOpt` run took another path, while `RandomSearch`, whose
    candidates come from the seed alone, evaluated the same candidates
  - So one run is one draw among many: Part 6 repeats the comparison over 5
    seeds

**Implementation** `utils.hypervolume_2d(front, reference)`
- Sorts the front by volatility, then sums one rectangle per point: from its
  volatility to the next point's, and from the best net return so far down to
  the reference's -10%
- `cell4_3_get_hypervolume_table()` applies it to each fold's front from
  `load_or_run_fronts()`, which runs `run_optimizer()` only when the cached
  file is missing
- `NGOpt` runs DE in every fold: it switches to DE as soon as it sees two losses
- Draws both panels with `cell4_3_plot_fronts()`

## Cell 4.4: How Close to the Best Possible Front

**Goal**
- Measure how far the search stops from the best possible front, not only which
  optimizer wins
- Without trading costs and the rebalancing choice, the problem has a smooth
  solution that `scipy` finds directly: the efficient frontier, the lowest
  volatility for each target return
- Builds on Cell 2.2: the same solver, with a minimum return added

**Inputs**
- `test_year` of Cell 4.3, with the 10,000-evaluation fronts of both optimizers

**Panels**
- `Frontier and fronts`: the analytic frontier as a black line, with the fronts
  of `NGOpt` and `RandomSearch`; every return is before costs
- `Largest gaps`: a vertical line from each optimizer's worst portfolio up to
  the frontier
- `Gap table`: the mean and largest gap of each optimizer, in points of yearly
  return

**Guided usage**
- Read the gap table
  - Observe a mean gap of 0.04 points for `NGOpt` against 1.31 for
    `RandomSearch`, and largest gaps of 0.75 and 1.94
- Look at the low-volatility end of the plot
  - Observe the largest gaps there: the frontier is steep, so a small excess of
    volatility costs a lot of return
  - Observe `NGOpt` on the frontier everywhere else: for the two thirds of its
    points with the highest volatility, the gap stays below 0.1 points
- What it checks: the search over weights, one training window at a time
- What it does not check: trading costs, the rebalancing choice, and the test
  years

**Implementation** `utils.get_efficient_frontier(train_returns, num_points,
max_weight)`
- Solves for the lowest volatility at 101 target returns, under the 40% cap,
  with `scipy.optimize.minimize()`
- `get_frontier_gap()` interpolates the frontier at each portfolio's
  volatility, and returns how far below it the portfolio's return falls
- `cell4_4_plot_frontier_gap()` draws both panels

# Part 5: Out-of-Sample Evaluation

## Cell 5.1: Pick the Highest Training-Sharpe Portfolio

**Goal**
- Apply the fixed selection rule to the `NGOpt` front of every fold: the point
  with the highest training Sharpe, using the T-bill rate of the training
  window
- Hold each pick through its test year, starting from the holdings the
  previous pick ended with
- Fix the rule before looking at any test year, so the choice is not
  cherry-picked

**Inputs**
- `test_year`: the fold whose front and pick are drawn, 2011-2025

**Panels**
- `Training front`: the front of `test_year` (10,000 evaluations, seed 0, 10
  basis points), colored by training Sharpe, with the pick starred and a dashed
  line from the T-bill rate to the pick
- `Weights of the pick`: one bar per ETF, with the 40% cap dashed, and the
  chosen rebalancing frequency in the title
- `Pick table`: one row per test year, with the frequency, the training Sharpe,
  and the weights of the pick
- `Comments`: training Sharpe, T-bill rate, and frequency of the pick of
  `test_year`, and the turnover of its year-start trade

**Guided usage**
- Set `test_year` to `2023`
  - Observe the star at 12.8% volatility and 9.5% net return, a training Sharpe
    of 0.65: 40% GLD, 31% DBC, and 29% SPY, with almost no bonds, since the
    2018-2022 window ends with the 2022 bond fall
  - Observe the colors near the star: 185 of the 484 points are within 0.007
    of the best Sharpe, so the top of the front is flat and a small change in
    the data or the search can move the pick
- Set `test_year` to `2022`
  - Observe a bond-heavy pick (37% IEF, 31% SPY, 19% TLT): switching from it to
    the 2023 pick trades a turnover of 1.15, the largest year-start trade of
    the 15 years
- Scan the `train_sharpe` and `rebal` columns
  - Observe training Sharpes from 0.65 (2023) to 1.94 (2015), 1.22 on average,
    and all three frequencies chosen: annual 8 times, quarterly 5, monthly 2

**Implementation** `utils.select_max_sharpe(front, train_returns, rf_train,
cost_bps)`
- Scores each front point with `get_train_sharpes()`: `sharpe_ratio()` of the
  net returns that `simulate_portfolio()` gives on the training window, at the
  point's own frequency, with the training T-bill rate
- Keeps the highest; a tie goes to the first point
- `make_front_selector()` applies it to the cached front of each fold, and
  `get_walk_forward_returns()` holds each pick through its test year, starting
  from the holdings the previous pick ended with
- Draws the panels with `cell5_1_plot_selection()`

## Cell 5.2: Test-Year Metrics Versus the Baselines

**Goal**
- Score the `NGOpt` picks of Cell 5.1 and both baselines of Cell 2.3 on every
  test year, all chained from their previous holdings:
  - Cumulative net return
  - Sharpe with the T-bill rate of the test year
  - Maximum drawdown: the largest fall below a previous high
  - Turnover
- Compare each pick's test year with its training estimate

**Inputs**
- `cost_bps` and the `NGOpt` selector `select` of Cell 5.1

**Panels**
- `Metrics table`: the four metrics of the three strategies per test year, with
  a `mean` row
- `Sharpe by year`: grouped bars of the three strategies per test year, with
  each mean in the legend
- `Training against test`: mean Sharpe and turnover of each strategy on its
  training windows and on its test years
- `Comments`: the number of years `NGOpt` has the highest Sharpe

**Guided usage**
- Read the `mean` row
  - Observe `NGOpt` at a Sharpe of 0.997, against 0.689 for equal weight and
    0.769 for min variance, and a cumulative return of 7.9% a year against 6.1%
    and 4.1%
  - Observe its maximum drawdown, -7.2%, between min variance (-4.8%) and equal
    weight (-8.4%), and its turnover, 0.53 a year, nearly twice equal weight's
    0.28
- Count the years
  - Observe `NGOpt` with the highest Sharpe in 7 of 15 years and the lowest in
    2: if the three strategies were equally good, 7 or more would still happen
    20% of the time, so the count alone is not evidence
- Read the training-against-test table
  - Observe the `NGOpt` Sharpe fall from 1.22 on its training windows to 0.997
    on its test years, while equal weight, which selects nothing, rises from
    0.51 to 0.69
  - Observe the `NGOpt` turnover rise from 0.11 to 0.53 a year: the year-start
    switch to a new pick, which the training objective never sees
- Look at 2022
  - Observe all three strategies lose: `NGOpt` falls deepest (-20.6%), while
    min variance has the lowest Sharpe (-1.59)
- Keep the scale in mind
  - The test-year Sharpe of `NGOpt` ranges from -1.55 to 3.20: compared year by
    year, its lead over min variance, +0.23, is 1.1 standard errors, and over
    equal weight, +0.31, 1.7; Part 6 repeats the comparison over 5 seeds and 3
    cost levels

**Implementation** `utils.evaluate_out_of_sample(returns, rf_monthly,
selectors, cost_bps, num_train_years)`
- Runs each strategy through `get_walk_forward_returns()`: `NGOpt` from
  `make_front_selector()`, the baselines from `get_baseline_selectors()`
- Scores each test year with `cumulative_return()`, `sharpe_ratio()` at the
  T-bill rate of the test year, `max_drawdown()`, and the summed turnover
- Re-simulates each pick on its training slice, from its target, as the
  optimizer scored it, for `train_sharpe` and `train_turnover` (per year)
- Draws the bars with `cell5_2_plot_sharpe_by_year()`

## Cell 5.3: Cumulative Net Return Over 2011-2025

**Goal**
- Follow one dollar through all 15 test years of each strategy: the chained
  daily net returns of Cell 5.2, compounded into one path
- See the drawdowns behind the yearly averages of Cell 5.2
- Summarize the growth with the compound annual growth rate (CAGR): the one
  steady yearly return that gives the same final wealth,
  $\text{CAGR} = W_{\text{final}}^{1 / \text{years}} - 1$, below the mean of the
  yearly returns by about half their variance

**Inputs**
- `oos_daily` of Cell 5.2: the chained daily net returns of `NGOpt` and both
  baselines

**Panels**
- `Growth of $1`: one line per strategy, with its final wealth and CAGR in the
  legend, on a log scale
- `Drawdown`: the fall of each strategy below its previous peak, with a dot at
  the worst
- `Path table`: per strategy, the total return, CAGR, mean yearly return, and
  the depth and dates of the worst drawdown
- `Comments`: total return, worst drawdown, and its dates for each strategy

**Guided usage**
- Look at 2022
  - Observe all three strategies bottom on the same day, 2022-10-20: `NGOpt` at
    -20.7%, equal weight at -20.6%, and min variance at -17.1%
  - Observe the recoveries: `NGOpt` back at its peak in 17 months, equal weight
    in 21, and min variance in 36: the shallowest fall took the longest
- Look at March 2020
  - Observe equal weight fall 20.2%, against 16.9% for `NGOpt` and 7.5% for min
    variance
- Compare the final values
  - Observe `NGOpt` highest, at 2.86 times its start, with the best mean Sharpe
    (0.997); min variance ends lowest (1.77), below equal weight (2.29), despite
    its higher mean Sharpe: a calm portfolio can score well and still grow
    slowly
- Compare `cagr` with `mean_yearly_return`
  - Observe 7.27% against 7.88% for `NGOpt`, 5.70% against 6.10% for equal
    weight, and 3.89% against 4.09% for min variance: the gaps (0.62, 0.40, and
    0.20 points) are close to half the variances of the yearly returns (0.71,
    0.45, and 0.22)

**Implementation** `utils.compound_annual_growth_rate(net)`
- Compounds the daily net returns with `cumulative_return()`, then takes the
  root for the number of years, `len(net)` / 252
- `cell5_3_plot_cumulative_returns()` compounds each strategy's chained daily
  net returns into wealth, `(1 + net).cumprod()`, and draws `drawdown()` below
- `cell5_3_get_path_table()` finds the worst trough with `drawdown()`, the peak
  before it, and the first day back at that peak

## Cell 5.4: Passive Benchmarks That Never Trade

**Goal**
- Compare `NGOpt` with two portfolios an investor can hold without an optimizer
  or a single trade after the first day: 100% SPY, and 60/40 SPY/IEF
- Both buy their weights on 2011-01-03 and never trade again, so their weights
  drift toward what went up: by 2025 the 60/40 holds 88% SPY
- Answer whether the optimizer beats doing nothing, which equal weight and min
  variance cannot, since they trade every month
- An extra comparison: nothing later in the notebook depends on it

**Inputs**
- `oos_daily`, `metrics`, and `test_metrics` of Cell 5.2, for `NGOpt`
- `cost_bps` of Cell 5.1, charged on trades that never happen here

**Panels**
- `Growth of $1` and `Drawdown`: as in Cell 5.3, for `NGOpt` and both
  benchmarks
- `Path table`: as in Cell 5.3
- `Yearly means`: mean cumulative return, Sharpe, maximum drawdown, and
  turnover of each strategy over the 15 test years
- `Comments`: the number of years `NGOpt` has the highest Sharpe of the three,
  and the scores of the 60/40 mix reset to its weights each January 1

**Guided usage**
- Compare the final values and the Sharpe ratios
  - Observe 100% SPY at 7.09 times its start (14.0% a year) and 60/40 at 4.82
    (11.1%), against 2.86 (7.3%) for `NGOpt`; both mean Sharpe ratios, 1.094
    and 1.188, are above the 0.997 of `NGOpt`
- Compare the drawdowns
  - Observe the worst falls of the benchmarks in March 2020, -33.7% and -24.5%,
    against -20.7% for `NGOpt` in 2022; within single years, `NGOpt` falls less
    than SPY in 14 of 15 years and less than 60/40 in 12
- Count the years
  - Observe `NGOpt` with the highest Sharpe of the three in 7 of 15 years: as in
    Cell 5.2, three equally good strategies would give 7 or more 20% of the time
- State the caveats
  - Hindsight: SPY grew 14.0% a year over 2011-2025, but only 2.0% a year over
    2006-2010, the training window of 2011, 8th of nine
  - The 40% cap of Part 3 rules out both benchmarks
  - Both are conventional defaults, fixed before looking at any result
- Compare with a 60/40 reset to its weights each January 1
  - Observe it end at 3.90 times its start, with a mean Sharpe of 1.18 and a
    worst drawdown of -21.4%: it beats `NGOpt` on wealth and Sharpe, but not on
    its worst drawdown (-20.7% for `NGOpt`)

**Implementation** `utils.get_passive_selectors()`
- Returns a `select` per benchmark that sets its weights by ticker, with the
  `"never"` frequency of `get_rebalance_days()`: no day is a rebalance day, not
  even the first
- Chained by `get_walk_forward_returns()`, the 15 test years form a single
  buy-and-hold, equal to the sum of the separate holdings to within 1e-15
- Reuses `evaluate_out_of_sample()`, `cell5_3_get_path_table()`, and
  `cell5_3_plot_cumulative_returns()`
- `cell5_4_get_annual_reset()` scores the 60/40 selector with `"annual"` in
  place of `"never"`

# Part 6: Robustness Across Seeds and Costs

## Cell 6.1: Seeds Versus Cost Levels

**Goal**
- Repeat Parts 4 and 5 for 5 seeds and for costs of 0, 10, and 25 basis points,
  with the data, folds, budget, and selection rule unchanged
- Separate the two questions the single run of Cell 5.2 cannot answer:
  - Optimizer noise: a seed changes only the random draws of the search, and
    every seed sees the same test years, so the spread across seeds measures
    the optimizer alone
  - Cost sensitivity: the cost enters the search, the selection, and the test
    years
- Average twice: over the 15 test years of each run, then over the 5 seeds

**Inputs**
- `seeds` and `costs` of the sweep, for `NGOpt` and `RandomSearch` at 10,000
  evaluations; the baselines of Cell 2.3 run once per cost, since they have no
  seed
- On a fresh clone, the first run computes the 420 optimizations that Part 4
  did not, in parallel processes, in about 26 minutes; the cache then brings it
  to about 20 seconds

**Panels**
- `Robustness table`: the mean Sharpe over the 15 test years, as mean ±
  standard deviation across seeds, per cost
- `Sharpe versus cost`: each optimizer as mean ± standard deviation error bars
  with a dot per seed, and the baselines as dashed lines
- `Turnover`: the mean turnover a year over the test years, per cost
- `Front comparison`: per cost and seed, the folds where the `NGOpt` front has
  the larger hypervolume, as in Cell 4.3, and the smallest gap
- `Comments`: per cost, the lead of `NGOpt` over the best baseline in seed
  standard deviations, and the same lead year by year, with its standard error
  over the 15 test years

**Guided usage**
- Compare the size of the error bars with the gap to the baselines
  - Observe the lead over min variance, 0.21 to 0.23, at 6 to 17 seed standard
    deviations, with every seed above both baselines: not a lucky seed; the
    count of standard deviations is rough, since a standard deviation from 5
    seeds is itself rough
  - Observe the 0.997 of Cell 5.2 as the highest of the five seeds at 10 basis
    points; with the day-by-day simulator that Cell 2.1 replaced, the same seed
    gave 0.969, the lowest: a last-digit change of the losses acts like a new
    seed
- Compare `RandomSearch`
  - Observe it below `NGOpt` with the same seed for every seed and cost, with
    about three times the spread at 10 and 25 basis points and about the same
    at 0, and its fronts smaller in 223 of 225 comparisons
- Compare the slopes from 0 to 25 basis points
  - Observe the baselines lose about 0.01, `RandomSearch` 0.02, and `NGOpt`
    0.03: against the noise of comparing two 5-seed means (0.018 and 0.025),
    neither drop of the optimizers is clearly measurable, and the turnover of
    `NGOpt` stays between 0.54 and 0.58 a year
- Compare the lead with the noise of the test years
  - Observe a standard error of 0.21 to 0.22 across the 15 test years, with
    `NGOpt` ahead in only 8 to 10: the sweep rules out a lucky seed, not lucky
    years

**Implementation** `utils.run_robustness_sweep(returns, rf_monthly, seeds,
costs)`
- `fill_fronts_cache()` first runs every missing optimization in parallel
  processes; each run is seeded on its own and writes its own files, so the
  cache is the same as from serial runs
- For each cost, runs the baselines once, then `NGOpt` and `RandomSearch` for
  each seed, through `make_front_selector()` and `evaluate_out_of_sample()`:
  the same cost for the search, the selection, and the test years
- `cell6_1_get_robustness_table()` averages each run over its test years, then
  across seeds; `cell6_1_get_paired_lead()` compares two strategies year by
  year after averaging the seeds; `cell6_1_get_hypervolume_wins()` repeats
  Cell 4.3 for each cost and seed; `cell6_1_plot_sharpe_vs_cost()` draws the
  error bars

## Cell 6.2: Weight Sensitivity of One Pick

**Goal**
- Look closely at the 2023 pick of Cell 5.1 (seed 0, 10 basis points) in three
  ways:
  - Nudge one weight at a time by 5 points, rescale the others to sum to 1, and
    record how the two losses move
  - Measure the slope of each loss and of the training Sharpe with finite
    differences
  - Score 500 random variants of all the weights at once, on the training
    window and on the test year
- Explain the spread across seeds of Cell 6.1: portfolios that tie on the
  training window can come apart in the test year
- An extra analysis: nothing later in the notebook depends on it

**Inputs**
- `test_year`: the fold of the pick
- `cost_bps` of Cell 5.1 and `seeds` of Cell 6.1

**Panels**
- `Nudges and slopes`: per ETF, with its weight in the pick, the change in
  volatility and in net return when its weight goes up or down by 5 points, and
  the slope of the training Sharpe
- `Nudge table` and `Slope table`: the numbers behind the panels
- `Random variants`: the training Sharpe against the test Sharpe of 500
  variants and of the picks of all seeds, on equal scales (left) and with the
  training axis zoomed in (right)
- `Comments`: the nudges that improve both losses, and the spreads of the
  variants

**Guided usage**
- Read the nudges
  - Observe SPY and DBC raise both the volatility and the net return, GLD and
    the bonds lower both, and EFA, EEM, and VNQ add risk while losing return
  - Observe no nudge that improves both losses: every 5-point move trades one
    loss against the other, as expected near the true front
- Read the slopes
  - Observe the held SPY (-0.028) and DBC (-0.029) nearly equal: the pick sits
    on a flat top of the training Sharpe; GLD's slope is positive at the cap
- Read the random variants
  - Observe a vertical band: a training Sharpe std of 0.006 against a test
    Sharpe std of 0.143, with the picks of the other seeds inside it
  - Observe, zoomed in, a weak rise to the right (correlation +0.11), and the
    pick in the middle of its near-ties: 52% of the variants within 0.003 of
    its training Sharpe did better in 2023, a coin flip
  - Observe the variants over the cap crowd the right edge, yet test no
    differently from those within it (0.648 against 0.639)
- Keep the scope in mind
  - With the day-by-day simulator, the 2023 pick differed, and these panels
    showed a correlation of +0.66, 74% of the near-ties above the pick, and the
    variants within the cap ahead by 4.7 standard errors: a change as small as
    a new seed erased all three, so one fold supports no general claim

**Implementation** `utils.get_weight_sensitivity(train_returns, weights,
rebal_freq)`
- `perturb_weight()` nudges one weight, floors it at 0, and rescales; each
  nudge is scored with `portfolio_losses()`
- `get_weight_gradients()` takes central differences with a step of 1e-5, or
  forward differences for weights below the step
- `get_weight_monte_carlo()` adds normal noise with a standard deviation of 0.2
  to the softmax scores, `log(weights)`; `score_train_test()` scores each
  variant from its target, on the training window and the test year
- Draws with `cell6_2_plot_weight_sensitivity()` and
  `cell6_2_plot_monte_carlo()`

# Part 7: Bonus Objectives and Comparison

- Parts 4-6 are the required run: volatility as the risk loss, and the picks of
  Part 5
- Each bonus changes only the losses: the data, folds, budget, seed, cost, and
  cap stay as they were, and nothing before this part uses the results

## Cell 7.1: CVaR Instead of Volatility

**Goal**
- Replace the volatility loss with the 95% CVaR: the average loss on the worst
  5% of the days, kept daily, with a reference point of 0.06 a day
  - The volatility counts every day, good or bad; the CVaR counts only the bad
    tail
- Check whether optimizing the tail changes the fronts, the picks, and the test
  years

**Inputs**
- `test_year` of the figure, with `cost_bps` of Cell 5.1, seed 0, and 10,000
  evaluations, for both optimizers

**Picks per fold**
- `volatility front, Sharpe`: the pick of Part 5
- `CVaR front, Sharpe`: the same rule on the CVaR front
- `CVaR front, CVaR ratio`: the yearly return above the T-bill rate per unit of
  CVaR

**Panels**
- `Fronts`: both fronts of `test_year`, each point scored by both risks, by
  volatility (left) and by CVaR (middle)
- `Weights`: the three picks of `test_year`, also as a table
- `Out-of-sample table`: means over the 15 test years, chained as in Part 5,
  with each test year's CVaR, against the baselines
- `Comments`: each front against the other by its own risk; the mean weights of
  the picks; what each ETF does on SPY's worst days; the lead of the CVaR-ratio
  pick; and `RandomSearch`'s picks

**Guided usage**
- Read the fronts
  - Observe them close together by either risk: each front is larger by its own
    risk in only 8 of 15 folds (2016 counts for both), and in the other 14 one
    front wins by both risks, so the fronts differ by how far each search went,
    not by the risk it optimized
- Read the weights and the comments
  - Observe the CVaR picks move from corporate bonds (LQD, 15.3% to 13.4%) and
    commodities (DBC, 5.4% to 3.1%) to government bonds (IEF, 25.9% to 29.2%,
    and TLT, 8.7% to 9.9%), with 2.6 points more in bonds overall
  - Observe why: on SPY's worst 5% of days, TLT gained 0.89% and IEF 0.42%,
    while LQD lost 0.15% and DBC 1.41%
- Read the out-of-sample table
  - Observe the test-year CVaR at 1.1% a day for all three picks, and the
    CVaR-ratio pick's Sharpe lead of +0.053 at 1.5 standard errors, ahead in 12
    of 15 years, over a third of it from 2023
  - A sign test alone would call 12 of 15 unlikely by chance (3.5%), but the
    bonus makes several comparisons with one seed, and the day-by-day simulator
    gave +0.045 and 10 of 15: a hint for a 5-seed check, not a result
  - Observe `RandomSearch` pick the same portfolio from both fronts in 15 of 15
    folds: its candidates ignore the losses

**Implementation** `utils.cvar(returns, alpha=0.95)`
- Averages the returns at or below their 5% quantile, from `numpy.quantile()`,
  with the sign flipped, so a loss is positive
- `portfolio_losses(..., objective="cvar")` takes it from the simulated net
  daily returns; `run_optimizer()`, `load_or_run_fronts()`, and
  `fill_fronts_cache()` pass `objective` on: `OBJECTIVE_COLUMNS` names the
  losses, `OBJECTIVE_REFERENCES` holds the reference point, and the CVaR runs
  are cached under their own names
- `select_max_sharpe(..., ratio=cvar_ratio)` scores each point with
  `cvar_ratio()` in place of `sharpe_ratio()`
- `cell7_1_compare_folds()`, `cell7_1_get_summary()`, and
  `cell7_1_plot_fronts()` build the panels

## Cell 7.2: Maximum Drawdown as a Third Objective

**Goal**
- Add the maximum drawdown as a third loss, so the front becomes a surface in
  three dimensions: the drawdown follows the path, so a long string of losses
  counts more than the same losses scattered
- With three losses, a portfolio is dominated only if another is no worse on
  all three: more portfolios stay on the front
- See how picking one point changes with three objectives

**Inputs**
- `test_year` of the figure, with `cost_bps` of Cell 5.1, seed 0, and 10,000
  evaluations, for both optimizers; the drawdown's reference point is 0.80
- On an empty cache, these 30 runs took 2 h 14 min in 10 processes, a time set
  by the two largest fronts (the folds of 2013 and 2023, with 2,697 and 2,161
  points): Nevergrad recomputes the volume of the front for each candidate

**Picks per fold**
- `2 losses, Sharpe`: the pick of Part 5
- `3 losses, Sharpe`: the same rule on the three-loss front
- `3 losses, Calmar`: the yearly return above the T-bill rate per unit of
  drawdown depth, a rule that uses the third loss

**Panels**
- `Projections`: the three-loss front of `test_year` seen from three sides, each
  colored by the third loss, with the three picks
- `Picks table`: the three picks of `test_year`, with their training drawdown
- `Out-of-sample table`: means over the 15 test years, chained as in Part 5,
  with the worst drawdown of the whole 2011-2025 path
- `Comments`: the two ends of the front; front sizes and volumes; the training
  drawdown of the picks; the lead of the Calmar pick

**Guided usage**
- Read the projections
  - Observe a thick band instead of a line: points below the two-loss edge stay
    on the front because no point beats them on all three losses
  - Observe the drawdown against the volatility as a U: the lowest-volatility
    portfolio (69% bonds) fell 17.0% by 2022-10-20, more than the
    shallowest-drawdown one (14.7%, 2020-03-18)
- Compare the number of front points with two and three losses
  - Observe the median `NGOpt` front grow from 95 to 637 points, and its volume
    beat `RandomSearch`'s in 15 of 15 folds
- Read the out-of-sample table
  - Observe the Calmar pick's shallower training drawdowns (9.5% against
    11.5%), worst path drawdown (-19.3% against -20.7%), and barely different
    yearly drawdowns, with a mean Sharpe of 0.858 against 0.997: 1.2 standard
    errors lower, mostly from 2014 (-1.452)
  - Observe the three-loss front picked by Sharpe (1.008) close to the two-loss
    pick: the third loss mostly matters through the rule that uses it

**Implementation** `utils.calmar_ratio(returns, rf_annual)`
- The yearly return above the T-bill rate per unit of the depth of
  `max_drawdown()`
- `portfolio_losses(..., objective="drawdown")` appends that depth, from the
  simulated net daily returns, as a third loss, with a reference of 0.80
- `hypervolume()` measures a front of any number of losses with Nevergrad's
  `HypervolumeIndicator`; for two losses it equals `hypervolume_2d()`
- `cell7_2_compare_folds()`, `cell7_2_get_summary()`, and
  `cell7_2_plot_projections()` build the panels

## Cell 7.3: Nevergrad, Optuna, and Ax for Hyperparameter Search

**Goal**
- Compare the three tools from a hyperparameter-search point of view: the
  portfolio here plays the role of a model's hyperparameters, and the
  training-window losses play the role of validation scores

**Panels**
- `Comparison table`: a markdown table with one column per tool and rows for:
  - Search space
  - Constraints
  - Several objectives
  - Algorithms
  - The `ask`/`tell` interface
  - The cost per suggestion
- No code cell: the table is the content

**Guided usage**
- Match each row of the table to the cell of this notebook where it appeared
  - E.g., the `ng.p.Dict` of Cell 4.1 against Optuna's `trial.suggest_*()`
    calls and Ax's parameter configs
- Read the constraints row with Cell 4.2 in mind
  - A cap checked before evaluation costs nothing when a candidate breaks it; a
    constraint computed after a trial pays for every rejected candidate
- Read the cost row
  - This problem has cheap evaluations (under half a millisecond each) and needs
    10,000 per fold and 15 folds: Nevergrad and Optuna's TPE fit it; Ax fits
    problems where each evaluation is expensive

**Implementation** References only
- `tutorials/Ax_Multi_Objective_Optimization/README.md`
- The Fall2025 Optuna project in `class_project/msml610/Fall2025/projects/`:
  - `UmdTask60_Fall2025_Optuna_Customer_Segmentation_Using_Clustering/README.md`
- The Optuna rows are checked against Optuna 5.1

# Summary: What the Results Show

- The final markdown cell, with standalone takeaways:
  - `NGOpt` finds better fronts than `RandomSearch` at an equal budget: on
    every fold with seed 0, in 223 of 225 (cost, seed, fold) runs, and with
    three losses; with two or more losses it runs differential evolution
  - Its picks beat both baselines out of sample: a mean Sharpe of 0.997
    against 0.689 and 0.769 with seed 0, and 0.982 ± 0.013 across five seeds
    at 10 basis points
  - The lead survives the seeds and costs, with every seed above both
    baselines, but it is about one standard error of the 15 test years
  - A single `NGOpt` run is one draw: a change in the last digits of the losses
    moves it like a new seed, so only results averaged over folds and seeds
    hold
  - Passive portfolios that the cap rules out ended 2011-2025 with more wealth,
    but picking them took hindsight
  - The bonuses change little: the CVaR-ratio pick's lead needs a 5-seed check,
    and a third loss gives no measurable out-of-sample gain
