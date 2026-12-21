"""Diagnose #151. python -m src.evaluation.charting [--download] [--coverage]"""
import argparse
import time

import numpy as np
import pandas as pd

from ..feature_groups import STAT_COLUMNS
from . import charting_data as data, metrics
from .experiment import mask_stats
from .memprofile import peak_text
from .predictors import PREPARE_COLUMNS, fit_logistic, logit, prepare_matches, sigmoid

BASE = ["rank", "clay", "grass", "win", "surface_win", "serve", "return", "volume"]
EXTRA = ["fh", "bh", "share", "depth", "line", "wing", "pressure"]
START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2025-01-01")


def matches():
    raw = pd.read_csv("data/matches.csv", low_memory=False, usecols=[*PREPARE_COLUMNS, *STAT_COLUMNS])
    raw = raw.loc[raw.level.eq("main") & raw.tourney_date.between(20150101, 20241231)]
    f = prepare_matches(raw, with_elo=False)
    f = f.loc[f.date.lt(END) & f.status.ne("W/O")].copy()
    f["a"], f["b"] = f.player_a.map(data.name), f.player_b.map(data.name)
    f["pair"] = [data.pair(a, b) for a, b in zip(f.a, f.b)]
    f["new"] = ~f.duplicated(["tour", "pair"])
    return f


def simple(past, target):
    """Einfache Profile mit festen Pseudozählungen. Fehlende Aufschlagzahlen ignorieren."""
    sides = []
    for side, opp in (("w", "l"), ("l", "w")):
        who = np.where(past.label == int(side == "w"), past.a, past.b)
        rows = pd.DataFrame(dict(who=who, surface=past.surface, won=int(side == "w"), n=1))
        for key, prefix in (("s", side), ("r", opp)):
            n = past[prefix + "_svpt"]
            won = past[prefix + "_1stWon"] + past[prefix + "_2ndWon"]
            ok = n.gt(0) & won.between(0, n)
            rows[key + "_n"] = n[ok]
            rows[key] = (won if key == "s" else n - won)[ok]
        sides.append(rows)
    all_rows = pd.concat(sides)
    totals = all_rows.groupby("who").sum(numeric_only=True)
    by_surface = all_rows.groupby(["who", "surface"]).sum(numeric_only=True)
    result = []
    for who in (target.a, target.b):
        p = totals.reindex(who).set_axis(target.index)
        surf = by_surface.reindex(pd.MultiIndex.from_arrays([who, target.surface])).set_axis(target.index).fillna(0)
        result.append(pd.DataFrame({"win": (p.won + 5) / (p.n + 10),
                                    "surface_win": (surf.won + 5) / (surf.n + 10),
                                    "serve": (p.s + 120) / (p.s_n + 200),
                                    "return": (p.r + 80) / (p.r_n + 200)}))
    return result


def features(history, q, snap):
    past = history[history.date.ge(q - pd.DateOffset(years=3)) & history.date.lt(q - data.BUFFER)]
    p = data.profiles(*snap, past, q)
    out = history[history.date.ge(q) & history.date.lt(q + pd.DateOffset(months=3))
                  & history.market_source.isin(metrics.SHARP_SOURCES)].copy()
    out["q"] = q
    out["covered"] = out.a.isin(p.index) & out.b.isin(p.index)
    target = out[out.covered]
    if target.empty:
        return out
    a, b = [p.reindex(who).set_axis(target.index) for who in (target.a, target.b)]
    sa, sb = simple(past, target)
    x = sa - sb
    x["rank"] = np.log(target.rank_b.clip(lower=1) / target.rank_a.clip(lower=1))
    for surface in ("Clay", "Grass"):
        x[surface.lower()] = x["rank"] * target.surface.eq(surface)
    x["volume"] = np.log(a.n / b.n)
    for k in ("fh", "bh", "share", "depth", "line"):
        x[k] = a[k] - b[k]
    x["wing"] = a.share * (b.bh - b.fh) - b.share * (a.bh - a.fh)
    x["pressure"] = a.depth * sb.serve - b.depth * sa.serve
    assert np.isfinite(x[BASE + EXTRA]).all().all()
    return out.join(x)


def build(history):
    tour = history.tour.unique().item()
    history = mask_stats(history, {"main": 0.14 if tour == "atp" else 0.42}, 2021)
    parts = []
    for q in pd.date_range("2019-01-01", "2024-10-01", freq="QS"):
        parts.append(features(history, q, data.snapshot(tour, *data.revision(q))))
    return pd.concat(parts, ignore_index=True)


def predict(train, test, extra, market):
    assert train.date.max() < test.q.min() - data.BUFFER
    cols = BASE + (EXTRA if extra else [])
    x, z = train[cols].to_numpy(float), test[cols].to_numpy(float)
    off_train = off_test = 0.0
    if market:
        off_train, off_test = logit(train.p_market_fair), logit(test.p_market_fair)
        x, z = np.column_stack((x, off_train)), np.column_stack((z, off_test))
    scale = np.sqrt(np.mean(x ** 2, axis=0))
    scale[scale == 0] = 1
    w = fit_logistic(x / scale, train.label, l2=100, offset=off_train)
    return sigmoid(off_test + (z / scale) @ w)


def walk(frame):
    dev = frame[frame.q.ge(START) & frame.date.lt(END)].copy()
    dev["market"] = dev.p_market_fair
    dev["control"] = dev["plus"] = dev.market
    for q, test in dev[dev.covered].groupby("q"):
        train = frame[frame.covered & frame.date.lt(q - data.BUFFER)]
        assert not train.empty and test.date.min() >= q
        for model, extra, market in (("simple", False, False), ("shots", True, False),
                                     ("control", False, True), ("plus", True, True)):
            dev.loc[test.index, model] = predict(train, test, extra, market)
    return dev


def report(dev):
    rows = []
    for scope, f in (("new", dev[dev.covered & dev.new]), ("covered", dev[dev.covered]), ("all", dev)):
        if f.empty:
            continue
        models = [("plus", "control"), ("plus", "market")]
        if scope != "all":
            models = [("shots", "simple"), ("shots", "market")] + models
        for model, ref in models:
            x, y = [metrics.pointwise_log_loss(f.label, f[k]) for k in (model, ref)]
            assert np.isfinite(x + y).all()
            b = metrics.paired_bootstrap(x, y, groups=metrics.cluster_keys(f), n_boot=2000, seed=0)
            quarterly = pd.Series(x - y, index=f.q).groupby(level=0).mean()
            rows.append(dict(tour=f.tour.iloc[0], scope=scope, model=model, ref=ref,
                             loss=x.mean(), baseline=y.mean(), better=(quarterly < 0).sum(),
                             quarters=len(quarterly), **b))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--coverage", action="store_true")
    args = parser.parse_args()
    if args.download:
        data.download()
    start = time.process_time()
    for tour, history in matches().groupby("tour"):
        frame = build(history)
        dev = frame[frame.q.ge(START)]
        print(tour, "Training bis Ende 2020", frame[frame.q.lt(START)].covered.sum())
        print(dev.groupby("q").covered.agg(["size", "sum"]))
        for part in (dev, dev[dev.covered]):
            players = pd.concat([part.a, part.b])
            print(len(part), "Spieler", players.nunique(), "Top 10 Anteile", players.value_counts().head(10).sum(),
                  "Turnierwochen", len(set(metrics.cluster_keys(part))),
                  "Slams", part.tourney_level.eq("G").sum(), flush=True)
        if not args.coverage:
            print(report(walk(frame)).to_csv(index=False, float_format="%.8f"), flush=True)
    print(f"{time.process_time() - start:.1f} CPU-s{peak_text()}")


if __name__ == "__main__":
    main()
