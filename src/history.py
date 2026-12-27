"""
Längere Historie und neu abgestimmtes Elo2 als gbdt-Variante (#53).

Backtest und Experiment-Runner verwenden für gbdt die Vorgeschichte des Live-Modells (#123).
Drei Schlüssel in 'gbdt:<key>=<wert>' ändern den Datenstand der Feature-Tabelle ("Rezept"):

    history=<jahr>   Ratings und Feature-Historien laufen ab diesem Jahr (Standard DEFAULT_HISTORY der Tour).
                     Trainiert und ausgewertet wird weiter nur auf den Matches ab --data-start, die
                     Variante unterscheidet sich von der Basis also nur in der Vorgeschichte jeder Zeile.
    elo2=<satz>      Elo2-Parameter aus ELO2_SETS statt elo.ELO2_PARAMS (je Tour ein Elo2Params).
    gaps=<art>       Was ein Match ohne Spielstand in Form und Müdigkeit einträgt (features.SCORE_GAPS, #42).

    python -m src.evaluation.experiment --variants gbdt:history=2015 --issue 53
    python -m src.evaluation.experiment --variants gbdt:elo2=alle2015,gbdt:history=2005:elo2=h2005 --issue 53

Die Jahre vor 2015 (update_data.FIRST_YEAR) kommen aus einer eigenen Datei (`python -m src.update_data --first-year
2005` schreibt data/matches_from2005.csv), data/matches.csv bleibt unberührt; load_long setzt beides zusammen. Der
Experiment-Runner lädt die Rohdaten einmal ab dem frühesten Jahr, bereitet je Rezept einen eigenen Frame vor
(prepare_recipes) und gibt jeder Variante eine eigene SharedTable mit diesem Frame als Quelle (attach_sources).
Basis und Varianten laufen über denselben Walk-forward (dieselben Matches ab --data-start), der Vergleich bleibt
gepaart. Kein Blick in die Zukunft: Die Tabelle der Variante wird wie jede andere Zeile für Zeile nur aus früheren
Matches gebaut (features.fill_features, elo.elo2_features); tests/test_history.py prüft Abschneiden und Ergebnis.

Elo2 neu abstimmen (nur Daten vor 2020, Ergebnis als Satz in ELO2_SETS eintragen):

    python -m src.history --tour atp --data-start 2005 --name h2005
    python -m src.history --tour atp --data-start 2015 --name alle2015

Das Standardmodell, der Live-Pfad (predict.py, config.data_years_start) und elo.ELO2_PARAMS bleiben unverändert.
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .elo import ELO2_PARAMS, Elo2Params, best_of_5, elo2_features, expected, is_walkover
from .features import SCORE_GAPS

# Schlüssel in 'gbdt:<key>=<wert>', die den Datenstand statt des Modells einstellen
RECIPE_KEYS = ('history', 'elo2', 'gaps')

# Elo2-Parametersätze für 'elo2=<satz>', je Tour. Neue Sätze kommen aus `python -m src.history` (nur Daten vor 2020)
# und werden hier eingetragen, bevor die Variante gemessen wird. Vorregistriert für #53:
#   'alle2015': Daten ab 2015, alle Level, Log Loss 2017-2019 über alle Level (Kommentar in #53 vom 27.11.2026)
#   'h2005':    dasselbe mit Daten ab 2005
# Abgestimmt am 19.12.2026 mit `python -m src.history --tour <tour> --data-start <2005|2015> --name <satz>` auf
# 2017-2019 (Log Loss Elo2 allein, alle Level). Bei 'alle2015' liegt das Optimum auf dem Rand s = 0,7, der Grat
# c/s ist dort aber flach: der letzte Schritt (c 700 -> 1000, s 0,6 -> 0,7) bringt ATP 0,0002, WTA 0,0001.
ELO2_SETS = {
    'standard': ELO2_PARAMS,
    'h2005': {
        'atp': Elo2Params(c=300.0, s=0.4, surface_weight=0.25, bo5=True),     # 0,5763 (heute 0,5861)
        'wta': Elo2Params(c=400.0, s=0.4, surface_weight=0.25, bo5=False),    # 0,5769 (heute 0,5868)
    },
    'alle2015': {
        'atp': Elo2Params(c=1000.0, s=0.7, surface_weight=0.25, bo5=True),    # 0,5815 (heute 0,5985)
        'wta': Elo2Params(c=1000.0, s=0.7, surface_weight=0.25, bo5=True),    # 0,5886 (heute 0,6039)
    },
}

# Grid für die Neuabstimmung: TUNE_GRID aus elo.py, c nach unten erweitert (die heutigen Werte c = 100/125 lagen
# außerhalb des Grids) und nach oben (am 19.12.2026 lag das Optimum zweimal auf dem Rand: erst c = 250, dann
# c = 500, s = 0,5; c und s bilden einen Grat, deshalb wachsen beide), RET-Gewicht und Grand-Slam-Bonus fest auf 1,0 (machten laut elo.py fast nichts aus)
TUNE_GRID = {
    'c': (75.0, 100.0, 125.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0, 700.0, 1000.0, 1400.0),
    's': (0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    'ret_weight': (1.0,),
    'slam_k': (1.0,),
    'surface_weight': (0.0, 0.25, 0.5, 0.75),
    'bo5': (False, True),
}


@dataclass(frozen=True)
class Recipe:
    """Datenstand einer Variante. Recipe() ist die Basis: der geladene Frame ab --data-start, ELO2_PARAMS."""
    history: int = None
    elo2: str = None
    gaps: str = None

    def __bool__(self):
        return self != Recipe()

    @property
    def tag(self):
        parts = ([f"h{self.history}"] if self.history is not None else []) \
            + ([f"elo2-{self.elo2}"] if self.elo2 is not None else []) \
            + ([f"gaps-{self.gaps}"] if self.gaps is not None else [])
        return '_'.join(parts) or 'basis'

    def elo2_params(self):
        if self.elo2 is None:
            return None
        if self.elo2 not in ELO2_SETS:
            raise ValueError(f"elo2={self.elo2}: unbekannter Elo2-Satz (bekannt: {', '.join(ELO2_SETS)}). Neue Sätze "
                             f"mit `python -m src.history` abstimmen und in history.ELO2_SETS eintragen")
        return ELO2_SETS[self.elo2]

    def first_year(self, data_start):
        return data_start if self.history is None else self.history

    def validate(self, data_start):
        if self.history is not None:
            if type(self.history) is not int:
                raise ValueError(f"history={self.history!r}: erwartet ein Jahr")
            if self.history > data_start:
                raise ValueError(f"history={self.history} liegt nach --data-start {data_start}: Die Variante muss "
                                 f"mindestens alle Matches der Basis kennen")
        if self.gaps is not None and self.gaps not in SCORE_GAPS:
            raise ValueError(f"gaps={self.gaps}: bekannt sind {', '.join(SCORE_GAPS)}")
        self.elo2_params()
        return self


def split_recipe(settings):
    """{'history': 2005, 'seed': 1} -> (Recipe(history=2005), {'seed': 1})."""
    settings = dict(settings or {})
    recipe = Recipe(**{k: settings.pop(k) for k in RECIPE_KEYS if k in settings})
    return recipe, settings


def recipe_of(name, overrides=None, *, tour=None, data_start=None):
    """CLI mit Tour übernimmt DEFAULT_HISTORY. Ohne Tour zählt nur die explizite Vorgeschichte (eigener Frame)."""
    from .feature_groups import default_history
    from .models.gbdt import parse_variant
    parsed = parse_variant(name)
    if parsed is None:
        return Recipe()
    settings = {**(overrides or {}), **parsed[1]} if name != 'gbdt' else {}
    if 'history' in settings and settings['history'] is None:
        raise ValueError("history=None: erwartet ein Jahr")
    if tour is not None and 'history' not in settings:
        first = default_history(tour)
        settings['history'] = min(first, data_start) if data_start is not None else first
    return split_recipe(settings)[0]


def model_recipes(names, tour, data_start, overrides=None):
    """Nur GBDT bekommt die lange Historie. Derselbe Plan bestimmt Laden und Zuweisung je Modell."""
    plan = {}
    for name in names:
        name = name.strip()
        recipe = recipe_of(name, overrides, tour=tour, data_start=data_start)
        if recipe:
            plan[name] = recipe.validate(data_start)
    return plan


def tourney_year(df):
    """Jahr des Turnierstarts, dieselbe Grenze wie data_loader.load_matches(first_year=...)."""
    return pd.to_numeric(df['tourney_date'].astype(str).str[:4], errors='coerce')


def prepare_recipes(df, recipes, data_start, columns=None):
    """
    Rohdaten ab dem frühesten Jahr aller Rezepte -> {Rezept: prepare_matches(...)}. Die Basis Recipe() steht immer
    drin und ist genau der Frame, den load_prepared(first_year=data_start) liefern würde.
    """
    from .evaluation.predictors import MODEL_COLUMNS, prepare_matches
    columns = MODEL_COLUMNS if columns is None else columns
    year = tourney_year(df)
    out = {}
    for r in dict.fromkeys([Recipe(), *[r for r in recipes if r]]):
        r.validate(data_start)
        # gaps ändert nur die Feature-Tabelle: Varianten mit denselben Matches teilen sich einen Frame
        same = next((o for o in out if o.first_year(data_start) == r.first_year(data_start) and o.elo2 == r.elo2), None)
        if same is not None:
            out[r] = out[same]
            continue
        params = r.elo2_params()
        if isinstance(params, dict):
            tours = set(df['tour'].fillna('atp')) if 'tour' in df else {'atp'}  # wie prepare_matches
            missing = sorted(tours - set(params))
            if missing:
                raise ValueError(f"elo2={r.elo2}: kein Satz für {', '.join(missing)} in ELO2_SETS")
        part = df[(year >= r.first_year(data_start)).to_numpy()].reset_index(drop=True)
        out[r] = prepare_matches(part, columns=columns, elo2_params=params)
        del part
    return out


# Schlüssel, über den load_long dasselbe Match in beiden Dateien findet (ohne Namen: die können sich ja unterscheiden)
OVERLAP_KEY = ('tour', 'tourney_id', 'tourney_date', 'round', 'match_num')
# Anteil der Stimmen, ab dem ein Name der langen Historie auf den Namen in data/matches.csv umgestellt wird
# (dieselbe Schwelle wie für Kurzformen in sources/build.py)
NAME_SHARE = 0.8


def name_map(long_rows, base_rows, min_share=NAME_SHARE):
    """
    Namen der langen Historie -> Namen in data/matches.csv, aus den Matches, die in beiden Dateien stehen.

    Die lange Historie ist ein eigener build-Lauf (update_data.history_paths) und kann einen Spieler anders schreiben
    als die gemeinsame Datei (Alias-Gruppen und Kurzformen hängen von allen geladenen Jahren ab). Über die gemeinsamen
    Matches (OVERLAP_KEY eindeutig auf beiden Seiten) stimmt jeder Name für den Namen, der dort in data/matches.csv
    steht; umgestellt wird nur bei eindeutiger Mehrheit (min_share), Namen ohne gemeinsames Match bleiben.
    """
    from collections import Counter, defaultdict
    key = [c for c in OVERLAP_KEY if c in long_rows.columns and c in base_rows.columns]
    if not key:
        return {}

    def unique(df):
        df = df[list(key) + ['winner_name', 'loser_name']].astype({c: str for c in key})
        df = df[df['tourney_id'].str.strip().ne('') & df['tourney_id'].ne('nan')] if 'tourney_id' in key else df
        return df.drop_duplicates(key, keep=False)

    both = unique(long_rows).merge(unique(base_rows), on=key, suffixes=('_long', '_base'))
    votes = defaultdict(Counter)
    for side in ('winner', 'loser'):
        for a, b in zip(both[f'{side}_name_long'], both[f'{side}_name_base']):
            votes[a][b] += 1
    out = {}
    for a, c in votes.items():
        b, n = c.most_common(1)[0]
        if b != a and n >= min_share * sum(c.values()):
            out[a] = b
    return out


def load_long(first_year, last_year, tour, refresh=False, log=print):
    """
    Rohdaten ab first_year. Ab update_data.FIRST_YEAR genau die Zeilen aus data/matches.csv (wie
    load_matches(first_year=FIRST_YEAR)), davor die Zeilen der langen Historie (update_data.history_paths(first_year),
    eigener build-Lauf, #53) mit Namen in der Schreibweise von data/matches.csv (name_map). Die gemeinsame Datei bleibt
    so unberührt, und alle Zeilen ab FIRST_YEAR sind bitgleich zu denen der Basis.
    """
    from .data_loader import load_matches
    from .update_data import FIRST_YEAR, history_paths
    split = FIRST_YEAR
    if first_year >= split:
        df = load_matches(first_year=first_year, last_year=last_year, refresh=refresh, tour=tour)
        have = int(tourney_year(df).min()) if len(df) else None
        if have is None or have > first_year:
            raise ValueError(f"data/matches.csv beginnt für {tour} erst {have}, gebraucht ab {first_year}: vorher "
                             f"`python -m src.update_data --first-year {first_year}` laden")
        return df
    path = history_paths(first_year)[0]
    hint = f"vorher `python -m src.update_data --first-year {first_year}` laden (#53, schreibt {path})"
    if not os.path.exists(path):
        raise ValueError(f"Keine lange Historie ab {first_year} für {tour}: {hint}")
    base = load_matches(first_year=split, last_year=last_year, refresh=refresh, tour=tour)
    long = load_matches(first_year=first_year, last_year=last_year, refresh=False, tour=tour, path=path)
    stamp = ' | '.join(frame.attrs['daten'] for frame in (base, long) if 'daten' in frame.attrs)
    year = tourney_year(long)
    early = long[(year < split).to_numpy()].reset_index(drop=True)
    have = int(tourney_year(early).min()) if len(early) else None
    if have is None or have > first_year:
        raise ValueError(f"{path} beginnt für {tour} erst {have}, gebraucht ab {first_year}: {hint}")
    # name_map liest nur diese Spalten; ein Ausschnitt mit allen kostete über 300 MB (#113)
    named = [c for c in (*OVERLAP_KEY, 'winner_name', 'loser_name') if c in long.columns]
    rename = name_map(long.loc[(year >= split).to_numpy(), named], base)
    del long
    for col in ('winner_name', 'loser_name'):
        early[col] = early[col].map(lambda n: rename.get(n, n))
    names = set(early['winner_name']) | set(early['loser_name'])
    known = set(base['winner_name']) | set(base['loser_name'])
    log(f"  lange Historie {path}: {len(early)} Matches {first_year}–{split - 1}, {len(rename)} Namen auf die "
        f"Schreibweise von data/matches.csv umgestellt, {len(names & known)} von {len(names)} Spielern auch ab {split}")
    joined = pd.concat([early, base], ignore_index=True)
    joined.attrs['daten'] = stamp
    return joined


def load_recipes(tour, recipes, data_start, last_year, refresh=False, transform=None, log=print):
    """
    Wie backtest.load_prepared, aber für mehrere Rezepte: Rohdaten einmal ab dem frühesten Jahr laden (load_long:
    ab update_data.FIRST_YEAR data/matches.csv, davor die lange Historie aus eigener Datei), je Rezept vorbereiten. Der Rohframe
    ist beim Rücksprung frei (#80). Fehlen die frühen Jahre, bricht der Lauf ab, statt still die Basis zu messen.
    """
    recipes = list(dict.fromkeys(r.validate(data_start) for r in recipes))
    first = min([data_start] + [r.first_year(data_start) for r in recipes])
    df = load_long(first, last_year, tour, refresh=refresh, log=log)
    stamp = df.attrs.get('daten', '')
    log(f"  Datenstand: {stamp}")
    if transform is not None:
        df = transform(df)
    log(f"  Rohdaten ab {first}: {len(df)} Matches, Rezepte: {', '.join(r.tag for r in recipes) or '-'}")
    sources = prepare_recipes(df, recipes, data_start)
    for matches in sources.values():
        matches.attrs['daten'] = stamp
    return sources


def _long_stamp(recipe):
    """Stand der Datei mit der langen Historie (Teil des Cache-Schlüssels der Rezepttabelle), None ohne sie."""
    from . import cache
    from .update_data import FIRST_YEAR, history_paths
    if recipe.history is None or recipe.history >= FIRST_YEAR:
        return None
    path = history_paths(recipe.history)[0]
    return cache.file_stamp(path) if os.path.exists(path) else None


def attach_sources(predictors, sources, cache_key=None, log=print, recipes=None):
    """
    Jede gbdt-Variante mit Rezept bekommt eine eigene SharedTable mit dem Frame ihres Rezepts als Quelle (eine je
    Rezept, Varianten mit demselben Rezept teilen sie). Die Basis und Varianten ohne Rezept bleiben bei der gemeinsamen
    Tabelle. cache_key: Schlüssel der Basistabelle; die Rezepttabellen liegen unter eigenem Namen.
    """
    from . import cache
    from .models.gbdt import SharedTable
    from .feature_groups import normalize_groups
    tables, base = {}, []
    for p in predictors:
        if recipes and p.name in recipes:
            p.recipe = recipes[p.name]
        recipe = getattr(p, 'recipe', None)
        if not recipe:
            if hasattr(p, 'shared'):
                base.append(p)
            continue
        if sources is None or recipe not in sources:
            raise ValueError(f"{p.name}: kein vorbereiteter Frame für {recipe.tag} (load_recipes/prepare_recipes)")
        if recipe not in tables:
            key = None if cache_key is None else {**cache_key, 'recipe': recipe.tag,
                                                  'recipe_code': cache.code_hash(['history.py']),
                                                  'long': _long_stamp(recipe)}
            tables[recipe] = SharedTable(cache_key=key, cache_name=f"gbdt_table_{recipe.tag}", log=log,
                                         source=sources[recipe], gaps=recipe.gaps)
        p.shared = tables[recipe]
        p.shared.add(p.groups)
    # Die gemeinsame Tabelle trägt nur noch die Gruppen der Modelle, die bei ihr geblieben sind (gleicher Cache-Schlüssel
    # wie ohne Rezept-Varianten)
    for shared in {id(p.shared): p.shared for p in base}.values():
        shared.groups = normalize_groups(tuple(g for p in base if p.shared is shared for g in p.groups))
    return tables


# ------------------------------------------------------------------ Elo2 neu abstimmen (nur Daten vor 2020)

def tune(df, eval_from, eval_to, grid=TUNE_GRID, log=print):
    """
    Wie elo.tune, aber mit Log Loss je Level: Spalten log_loss (alle Level), log_loss_main, log_loss_challenger,
    log_loss_itf auf den gespielten Matches eval_from..eval_to (Turnierjahr). df darf nur Matches bis eval_to enthalten.
    """
    from itertools import product

    from .chronology import match_dates
    years = match_dates(df).dt.year
    assert years.max() <= eval_to, "Tuning darf keine Daten nach eval_to sehen"
    played = ~df.apply(is_walkover, axis=1)
    mask = ((years >= eval_from) & (years <= eval_to) & played).to_numpy()
    level = (df['level'].fillna('main').replace('', 'main') if 'level' in df else pd.Series('main', index=df.index))
    level = level.to_numpy()
    bo5 = (pd.to_numeric(df['best_of'], errors='coerce') == 5).to_numpy() if 'best_of' in df \
        else np.zeros(len(df), bool)
    rows = []
    for c, s, ret, slam in product(grid['c'], grid['s'], grid['ret_weight'], grid['slam_k']):
        f = elo2_features(df, Elo2Params(c=c, s=s, ret_weight=ret, slam_k=slam, surface_weight=0.0))
        for w in grid['surface_weight']:
            mix_w = (1 - w) * f['winner_elo2'] + w * f['winner_elo2_surf']
            mix_l = (1 - w) * f['loser_elo2'] + w * f['loser_elo2_surf']
            p3 = expected(mix_w.to_numpy(), mix_l.to_numpy())
            for use_bo5 in grid['bo5']:
                p = np.where(bo5, best_of_5(p3), p3) if use_bo5 else p3
                loss = -np.log(np.clip(p, 1e-15, 1))
                row = {'c': c, 's': s, 'ret_weight': ret, 'slam_k': slam, 'surface_weight': w, 'bo5': use_bo5,
                       'log_loss': float(loss[mask].mean()), 'n': int(mask.sum())}
                for lv in ('main', 'challenger', 'itf'):
                    m = mask & (level == lv)
                    row[f'log_loss_{lv}'] = float(loss[m].mean()) if m.any() else np.nan
                rows.append(row)
        log(f"  c={c:g} s={s:g}: bester Log Loss {min(r['log_loss'] for r in rows):.4f}")
    return pd.DataFrame(rows).sort_values('log_loss').reset_index(drop=True)


def best_params(result):
    """Beste Zeile von tune als Elo2Params."""
    b = result.iloc[0]
    return Elo2Params(c=float(b['c']), s=float(b['s']), surface_weight=float(b['surface_weight']),
                      ret_weight=float(b['ret_weight']), slam_k=float(b['slam_k']), bo5=bool(b['bo5']))


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Elo2 für #53 neu abstimmen (nur Daten vor 2020, alle Level)")
    ap.add_argument('--tour', default='atp')
    ap.add_argument('--data-start', type=int, default=2005)
    ap.add_argument('--eval-from', type=int, default=2017)
    ap.add_argument('--eval-to', type=int, default=2019)
    ap.add_argument('--name', default='neu', help="Name des Satzes für ELO2_SETS")
    ap.add_argument('--refresh', action='store_true')
    args = ap.parse_args(argv)
    if args.eval_to >= 2020:
        raise SystemExit("Hyperparameter nur auf Daten vor 2020 wählen (--eval-to <= 2019)")
    try:
        df = load_long(args.data_start, args.eval_to, args.tour, refresh=args.refresh)
    except ValueError as e:
        raise SystemExit(str(e))
    have = int(tourney_year(df).min())
    print(f"{len(df)} Matches {have}–{args.eval_to}, Auswertung {args.eval_from}–{args.eval_to}")
    result = tune(df, args.eval_from, args.eval_to)
    print(result.head(15).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cur = ELO2_PARAMS.get(args.tour)
    if cur is not None:
        same = result[(result['c'] == cur.c) & (result['s'] == cur.s) & (result['surface_weight'] == cur.surface_weight)
                      & (result['bo5'] == cur.bo5)]
        print(f"Heutige ELO2_PARAMS ({cur}):")
        print(same.to_string(index=False, float_format=lambda v: f"{v:.4f}") if len(same) else "  nicht im Grid")
    print(f"\nFür history.ELO2_SETS['{args.name}']['{args.tour}']:\n    {best_params(result)!r}")


if __name__ == "__main__":
    main()
