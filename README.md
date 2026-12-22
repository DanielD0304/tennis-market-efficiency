# Tennis Market Efficiency

**Question:** Can a model beat the pre-match tennis market (ATP/WTA) after fees, spreads and statistical
corrections, and where do apparent edges come from?

**Short answer:** No. Every model improves on the one before it, but none beats the margin-free sharp market
(Pinnacle / Betfair Exchange), and no Polymarket/Kalshi segment survives the go/no-go rules. The most
instructive result is how one apparent edge (+23.8 % yield, Polymarket ITF, 1 h before the start) turned out to be
an artifact of illiquid markets.

> The repository started as a learning project ("predict matches with a transformer", hence the name) and
> grew into an evaluation framework. The transformer encoder (written from scratch in PyTorch) was removed from
> `main`; its last state lives on the branch [`transformer-legacy`](https://github.com/DanielD0304/tennis_transformer/tree/transformer-legacy).

## Results

Walk-forward backtest 2020–2026, main tour with a sharp price, log loss (lower is better):

| Predictor | ATP (16,494 matches) | WTA (15,295 matches) |
|---|---|---|
| Rank logistic | 0.6376 | 0.6345 |
| Elo | 0.6172 | 0.6101 |
| Elo2 (538-style K, surface mix) | 0.6081 | 0.6063 |
| LightGBM (`gbdt`) | 0.5998 | 0.6017 |
| Stack (market + Elo2 + gbdt) | 0.5891 | 0.5868 |
| **Market (Pinnacle / Betfair Exchange, margin removed)** | **0.5891** | **0.5867** |

gbdt trails the market in every single year on both tours, by 0.0107 on ATP and 0.0150 on WTA. The difference is
significant in every year except WTA 2020; with intervals that account for correlation within a tournament week,
ATP 2021 also just misses. The stack lands on the market: the model adds nothing the closing price does not already
know (go/no-go: NO-GO everywhere). Measured on 21/22 Nov 2026 (ATP) and 9 Dec 2026 (WTA); gap per year with confidence
intervals, all levels and the noise floor in [`docs/BASELINE.md`](docs/BASELINE.md) (German).
These numbers are for `gbdt` before #47. The current model uses tour-specific feature groups and builds
player histories from 2005, with training from 2015. To reproduce the earlier model, use
`--models market,rank,elo,elo2,gbdt.plain:history=2015,stack_elo2+gbdt.plain:history=2015`.

Timing backtest on Polymarket/Kalshi (venue × level × entry time × model, after fees and spread, Holm-corrected,
robustness rule over quarters): of 120 segments, 0 are GO, 91 NO-GO, 6 candidates, 11 with too few bets and
12 not tradable. Details: [`docs/DETAILS.md`](docs/DETAILS.md#ergebnis-des-timing-backtests-stand-30102026) (German).

## What the project covers

- **Data pipeline:** six sources merged into one table (~670k matches, ATP and WTA, main tour, Challenger,
  ITF): Sackmann archive, TennisMyLife (match stats after the archive ends in June 2026, non-commercial use only),
  tennis-data.co.uk, ESPN, Polymarket and Kalshi resolutions. Name matching,
  de-duplication, chronological ordering (`src/sources/`, `src/names.py`).
- **Models:** Elo2, LightGBM and a logistic stack with the market (`src/elo.py`, `src/models/`).
- **Evaluation:** walk-forward with leakage asserts, log loss / Brier / ECE, paired bootstrap and
  Diebold-Mariano against the market, bet simulation per venue with taxes and fees, Kelly staking
  (`src/evaluation/`).
- **Prediction-market history:** settled Polymarket and Kalshi match markets with prices at opening, −24 h, −6 h,
  −1 h and close, matched to the match table; input for the timing backtest (`src/odds/`, `src/evaluation/timing.py`).
- **Odds collector and paper trading** (frozen, removed from `main` in December 2026): timestamped snapshots from
  bookmakers, Polymarket order books and Kalshi, and simulated bets at the price actually available. The code lives on
  the tag [`betting-frozen`](https://github.com/DanielD0304/tennis_transformer/tree/betting-frozen) and comes back
  only after a GO in the backtest.

## Method notes

- The benchmark is the market, not a rank baseline. Accuracy alone says little about betting value.
- Margin removal matters: the proportional method overstates long shots. Fair probabilities (market baseline, blend,
  stack, "sharp vs rest") use the power method; only the price proxy for Kalshi and Polymarket stays proportional,
  because those markets price long shots even higher (see `docs/DETAILS.md`, "Sharp vs. Rest" and "Marge in den Backtests").
- Rules against false positives were tightened after each artifact: profits must hold in at least two
  quarters, and no quarter may carry more than 60 % of the bets.

## Limitations

- No untouched out-of-sample test yet. 2025–2026 was meant as the holdout but has been looked at several times, so
  results there are not independent evidence. All model decisions use 2021–2024. The new holdout starts on
  1 January 2027.
- Closing odds from tennis-data are not obtainable prices; timestamped snapshots exist only since October 2026.
- Polymarket history has no order-book depth, so entry prices are approximated there. Paper trading (tag
  `betting-frozen`) used real asks.
- Polymarket charges a taker fee of rate × p × (1 − p) per share on top of the price, with the rate set per market
  (none until March 2026, 0.03 until 10 July, then 0.05). The timing backtest applies it by match date and paper
  trading by market; the segment counts above come from a run before that. With the fee all four paper segments
  stay candidates (no GO), see `docs/DETAILS.md`, "Ergebnis des Timing-Backtests".
- Bootstrap intervals treat bets as independent; bets from the same day or tournament are correlated.
- Sackmann data is licensed CC BY-NC-SA 4.0 (non-commercial). Whether Polymarket or Kalshi may be used from
  your jurisdiction is up to you to check. This is not financial or legal advice.

## Quick start

```bash
pip install -r requirements.txt
python -m src.update_data                      # build data/matches.csv (not part of the repo)
python -m src.update_data --first-year 2005    # build the separate GBDT history file
python -m src.evaluation.backtest --start 2020 --end 2026 --tour atp --models market,rank,elo,elo2,gbdt
python -m pytest                               # 235 tests
```

Data and model files are created locally under `data/` and `models/` and are not committed.

## Local dashboard

Run `python dashboard/manage.py runserver` and open [CourtIQ](http://127.0.0.1:8000/).
The calendar uses Berlin time. **Upcoming** shows scheduled singles in the next seven days.
**Finished** opens the rolling 365-day archive. Search by player or tournament, or choose
a date. Stars and pre-match forecasts are saved in the current browser.

- Fixtures and recent scores come from Kalshi's public events and live data endpoints.
  The page checks on opening and when you click Refresh. Listings and scores can be incomplete.
- The archive reads the most recently modified of `data/matches.csv` and
  `data/matches_from2005.csv`. Refresh it separately with the project's data pipeline.
  The dashboard never refreshes that file. Some dates are tournament start dates.
- Match probabilities and performance use chronological Elo2 with two years of warm-up.
  Historical performance is a replay. It uses neither the browser's saved predictions
  nor the full training window used by the research benchmark.
- **Predict match** uses the separately trained local model and `data/matches.csv`.
  The first prediction may take a minute to build its in-memory state. The original
  German form remains available at [Predict](http://127.0.0.1:8000/predict/).

The dashboard bundles [Inter](https://fontsource.org/fonts/inter) and
[flag-icons](https://github.com/lipis/flag-icons) with their licenses under
`dashboard/predictor/static/court/`.

## Documentation

- [`docs/ROADMAP.md`](docs/ROADMAP.md): goals, key metrics, milestones and decisions (German). Work is tracked in
  the GitHub issues, one overview issue per milestone
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md): how model changes are measured, and the log of experiments (German)
- [`docs/BASELINE.md`](docs/BASELINE.md): current numbers of all models against the market, the only place for
  log loss and gap figures besides the table above and the experiment log (German)
- [`docs/DETAILS.md`](docs/DETAILS.md): full technical documentation (German): architecture, data sources,
  evaluation, venues, market history, timing backtest and its go/no-go results
