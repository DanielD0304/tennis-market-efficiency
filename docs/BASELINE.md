# Baseline

Stand der Modelle gegen den Markt, gemessen mit der aktuellen Pipeline. Zahlen in README und Doku kommen von hier.
Wie gemessen wird, steht in [`EXPERIMENTS.md`](EXPERIMENTS.md), Ziele in [`ROADMAP.md`](ROADMAP.md).

**`gbdt` in der historischen Baseline ab „Stand“ ist das Modell vor #47** (ohne Feature-Gruppen). Seit dem 18.12.2026 nutzt `gbdt` je Tour
Feature-Gruppen (`feature_groups.DEFAULT_GROUPS`, seit der Kombination M2 vom 19.12.2026: ATP `activity` + `context` +
`speed`, WTA `serve` + `elox` + `activity`, Punkt 5 geprüft, siehe `ROADMAP.md`); das alte Modell heißt jetzt
`gbdt.plain:history=2015`. Wer die Zahlen unten nachrechnet, verwendet dieses Modell und den Stack
`stack_elo2+gbdt.plain:history=2015`. Eine neue Baseline mit dem Standardmodell steht aus. Sie kommt nach den übrigen
Datenkorrekturen aus M1. Die Zahlen unten stammen auch von vor der Korrektur der Quoten
([#83](#wirkung-von-83)).

Seit #123 verwenden Backtest und Experiment-Runner für `gbdt` dieselbe Vorgeschichte wie das Live-Training
(`feature_groups.DEFAULT_HISTORY`, ab 2005). Das Kürzel `plain` entfernt nur die Zusatzgruppen.
Für die alte Basis gehört daher `:history=2015` zum Modellnamen. Die Messwerte unten bleiben unverändert.

## Spielerprofile und Belastung (#127)

Am 20.12.2026 verglich der Runner vier Varianten mit dem Standard aus #68 auf dem Dev-Fenster
2021–2024. Die historische Baseline weiter unten bleibt unverändert. Messcommit `e9b85b4`,
Datenstand und acht Entscheidungen im [Log](experiments/log.csv), Hypothesen in
[#127](https://github.com/DanielD0304/tennis-market-efficiency/issues/127).

```bash
python -m src.evaluation.experiment --tour atp --base gbdt:history=2005 --variants gbdt.style:history=2005,gbdt.style.response:history=2005,gbdt.recovery:history=2005,gbdt.condition:history=2005 --issue 127 --window dev --gbdt-refit quarter --mask-scores itf,challenger=0.37 --mask-stats itf,challenger=0.37,main=0.14 --no-log
python -m src.evaluation.experiment --tour wta --base gbdt:history=2005 --variants gbdt.style:history=2005,gbdt.style.response:history=2005,gbdt.recovery:history=2005,gbdt.condition:history=2005 --issue 127 --window dev --gbdt-refit quarter --mask-scores itf,main=0.42 --mask-stats itf,main=0.42 --no-log
```

Zur Wiederholung mit `OMP_NUM_THREADS=6` verhindert `--no-log` doppelte Einträge. Der ursprüngliche
Lauf schrieb beide Touren ins Log. Alle 95-%-Intervalle auf der Haupttour schließen die Null ein
(Block-Bootstrap über Turnier und Woche). Auf ATP gewann `style.response` in 12 von 16 Quartalen.
Das Intervall für die Log-Loss-Differenz zur Basis reicht von −0,001025 bis +0,000047 bei 16.977 Matches.
Die Differenz von −0,000499 verfehlt auch die Rauschgrenze. ITF wurde signifikant schlechter.
Auf WTA stieg der Log Loss bei allen vier Varianten auf der Haupttour (16.123 Matches).

**Haupttour mit scharfem Preis.** Log Loss auf derselben Teilstichprobe je Tour, aus der
Runner-Ausgabe auf vier Stellen gerundet. Kleinere Werte sind besser.

| Tour | Matches | Markt | Basis | style | style.response | recovery | condition |
|---|---:|---:|---:|---:|---:|---:|---:|
| ATP | 10.295 | 0,5846 | 0,5939 | 0,5939 | 0,5933 | 0,5938 | 0,5935 |
| WTA | 9.527 | 0,5861 | 0,5948 | 0,5949 | 0,5951 | 0,5953 | 0,5951 |

Aus den gerundeten Werten ergibt sich für `style.response` ein Abstand zum Markt von rund +0,0087
auf ATP und +0,0090 auf WTA. Keine Variante wird übernommen. Der Lauf prüfte ausschließlich die
vorab festgelegten statistischen Merkmale. Verletzungen und Video wurden nicht erfasst.

ATP benötigte 997,8 CPU-Minuten und 5,7 GB Spitzenspeicher, WTA 1.344,0 CPU-Minuten und 5,6 GB.

## Stand

| | |
|---|---|
| Gemessen | ATP: 21./22.11.2026, WTA: 09.12.2026 |
| Code | `main` nach PR #72 (Namensabgleich, #40) und PR #77 (Reihenfolge der Runden, #76) |
| Daten | Rohdaten vom 15.11.2026 (`data/raw`, Markt-Historie `data/odds/history`), mit diesem Code gebaut: 674.099 Matches, letztes Match 15.11.2026 |
| Befehl | `python -m src.evaluation.backtest --start 2020 --end 2026 --tour atp --models market,rank,elo,elo2,gbdt,stack --level all --no-refresh` (am 21./22.11.2026, heute nachzurechnen mit `--models market,rank,elo,elo2,gbdt.plain:history=2015,stack_elo2+gbdt.plain:history=2015`, siehe oben). WTA mit denselben Einstellungen und `--tour wta`, gestartet über das lokale Skript `data/bench/scripts/run_wf.py`, das dieselben Funktionen aufruft |
| Verfahren | Walk-forward, Fenster je Monat, gbdt neu gefittet je Quartal, Warm-up ein Jahr. Elo, Features und Fits über alle Level der Tour |

## ATP: Haupttour mit scharfem Preis

Gleiche Stichprobe für alle Modelle: Haupttour, Pinnacle oder Betfair Exchange vorhanden, ohne W/O, 16.494 Matches.
Log Loss, kleiner ist besser.

| Jahr | n | Markt | rank | elo | elo2 | gbdt | stack | Gap gbdt − Markt | 95-%-KI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2020 | 1.229 | 0,5776 | 0,6426 | 0,6230 | 0,6050 | 0,5926 | 0,5786 | +0,0150 | [+0,0041, +0,0255] |
| 2021 | 2.450 | 0,5906 | 0,6345 | 0,6105 | 0,6075 | 0,5981 | 0,5903 | +0,0075 | [+0,0006, +0,0147] |
| 2022 | 2.552 | 0,5800 | 0,6332 | 0,6090 | 0,6016 | 0,5930 | 0,5802 | +0,0130 | [+0,0066, +0,0196] |
| 2023 | 2.624 | 0,5853 | 0,6373 | 0,6145 | 0,6054 | 0,6022 | 0,5856 | +0,0170 | [+0,0113, +0,0230] |
| 2024 | 2.669 | 0,5829 | 0,6380 | 0,6104 | 0,6017 | 0,5911 | 0,5830 | +0,0082 | [+0,0027, +0,0137] |
| 2025 | 2.531 | 0,6036 | 0,6453 | 0,6309 | 0,6203 | 0,6127 | 0,6030 | +0,0091 | [+0,0034, +0,0153] |
| 2026 | 2.439 | 0,5990 | 0,6349 | 0,6253 | 0,6143 | 0,6061 | 0,5987 | +0,0071 | [+0,0007, +0,0133] |
| **gesamt** | **16.494** | **0,5891** | 0,6376 | 0,6172 | 0,6081 | **0,5998** | 0,5891 | **+0,0107** | [+0,0084, +0,0133] |

Differenz zum Markt über alle Jahre (gepaarter Bootstrap, Go/No-Go nach `metrics.go_no_go`):

| Modell | Differenz | 95-%-KI | Go/No-Go |
|---|---:|---|---|
| rank | +0,0485 | [+0,0440, +0,0533] | NO-GO |
| elo | +0,0280 | [+0,0245, +0,0316] | NO-GO |
| elo2 | +0,0189 | [+0,0160, +0,0220] | NO-GO |
| gbdt | +0,0107 | [+0,0084, +0,0133] | NO-GO |
| stack (Markt + elo2 + gbdt) | −0,0000 | [−0,0003, +0,0002] | NO-GO |

Was das heißt:
- gbdt liegt rund 0,011 hinter dem Markt, in jedem Jahr signifikant.
- Der Stack landet genau auf dem Markt. Das Modell enthält keine Information, die der Schlusskurs nicht schon hat.
- Gegenüber der alten README-Zahl (PR #10: gbdt 0,6089, Gap 0,020) hat sich gbdt deutlich verbessert, vor allem durch
  Challenger und ITF im Training (PR #11) und `refit_all` (PR #33).

## ATP: alle Level

Ohne Markt (Quoten gibt es nur auf der Haupttour). Alle gespielten Matches mit Vorhersage aller Modelle.

| Level | Zeitraum | n | rank | elo | elo2 | gbdt |
|---|---|---:|---:|---:|---:|---:|
| Haupttour | 2020–2026 | 27.354 | 0,6361 | 0,6169 | 0,6080 | 0,5965 |
| Haupttour | 2024–2026 | 12.762 | 0,6374 | 0,6212 | 0,6100 | 0,5984 |
| Challenger | 2020–2026 | 57.905 | 0,6424 | 0,6187 | 0,6157 | 0,6050 |
| Challenger | 2024–2026 | 31.121 | 0,6409 | 0,6153 | 0,6127 | 0,6016 |
| ITF | 2020–2026 | 111.770 | 0,6154 | **0,5989** | **0,6038** | 0,5558 |
| ITF | 2024–2026 | 61.600 | 0,6106 | 0,6000 | 0,6068 | 0,5513 |
| alle | 2020–2026 | 197.029 | 0,6262 | 0,6072 | 0,6079 | 0,5759 |
| alle | 2024–2026 | 105.483 | 0,6228 | 0,6071 | 0,6089 | 0,5718 |

Bei ITF ist elo2 schlechter als das einfache Elo. Die Elo2-Parameter stammen aus der Zeit, als die Daten nur die
Haupttour enthielten (Issue #53).

## WTA: Haupttour mit scharfem Preis

Gleiches Verfahren und gleiche Auswahl wie bei ATP, 15.295 Matches (#88). Log Loss, kleiner ist besser.

| Jahr | n | Markt | rank | elo | elo2 | gbdt | stack | Gap gbdt − Markt | 95-%-KI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2020 | 1.025 | 0,5990 | 0,6414 | 0,6218 | 0,6169 | 0,6102 | 0,5984 | +0,0112 | [−0,0016, +0,0243] |
| 2021 | 2.346 | 0,5742 | 0,6286 | 0,5975 | 0,5965 | 0,5910 | 0,5743 | +0,0168 | [+0,0101, +0,0238] |
| 2022 | 2.290 | 0,5905 | 0,6426 | 0,6148 | 0,6121 | 0,6139 | 0,5916 | +0,0234 | [+0,0162, +0,0310] |
| 2023 | 2.421 | 0,5897 | 0,6364 | 0,6115 | 0,6087 | 0,6033 | 0,5898 | +0,0136 | [+0,0071, +0,0200] |
| 2024 | 2.470 | 0,5898 | 0,6365 | 0,6104 | 0,6080 | 0,5986 | 0,5897 | +0,0089 | [+0,0025, +0,0151] |
| 2025 | 2.397 | 0,5962 | 0,6412 | 0,6189 | 0,6136 | 0,6084 | 0,5959 | +0,0122 | [+0,0059, +0,0188] |
| 2026 | 2.346 | 0,5742 | 0,6183 | 0,6025 | 0,5943 | 0,5914 | 0,5744 | +0,0171 | [+0,0114, +0,0228] |
| **gesamt** | **15.295** | **0,5867** | 0,6345 | 0,6101 | 0,6063 | **0,6017** | 0,5868 | **+0,0150** | [+0,0122, +0,0175] |

Differenz zum Markt über alle Jahre (gepaarter Bootstrap, Go/No-Go nach `metrics.go_no_go`):

| Modell | Differenz | 95-%-KI | Go/No-Go |
|---|---:|---|---|
| rank | +0,0477 | [+0,0433, +0,0521] | NO-GO |
| elo | +0,0234 | [+0,0204, +0,0263] | NO-GO |
| elo2 | +0,0196 | [+0,0167, +0,0222] | NO-GO |
| gbdt | +0,0150 | [+0,0122, +0,0175] | NO-GO |
| stack (Markt + elo2 + gbdt) | +0,0001 | [−0,0002, +0,0004] | NO-GO |

Die Intervalle sind wie in den ATP-Tabellen naiv gerechnet (jedes Match einzeln). Die Block-KI steht unten bei #85 und
ändert an keiner WTA-Aussage etwas.

Was das heißt:
- gbdt liegt rund 0,015 hinter dem Markt, in jedem Jahr. Signifikant ist das in jedem Jahr außer 2020 (nur 1.025
  Matches). Der Abstand ist größer als auf ATP (+0,0107).
- Der Stack landet wie auf ATP auf dem Markt. Das Modell enthält keine Information, die der Schlusskurs nicht schon hat.
- 2022 ist das schwächste Jahr: gbdt liegt dort auch hinter elo2.
- Kennzahl der Roadmap, 2024–2026 (7.213 Matches): Gap +0,0127, Block-KI [+0,0091, +0,0162]. ATP im selben Zeitraum
  (7.639 Matches): +0,0081 [+0,0045, +0,0119]. Beides gilt für das Modell vor #47.

## WTA: alle Level

Ohne Markt (Quoten gibt es nur auf der Haupttour). Alle gespielten Matches mit Vorhersage aller Modelle.

| Level | Zeitraum | n | rank | elo | elo2 | gbdt |
|---|---|---:|---:|---:|---:|---:|
| Haupttour | 2020–2026 | 25.957 | 0,6310 | 0,6032 | 0,5985 | 0,5893 |
| Haupttour | 2024–2026 | 12.089 | 0,6293 | 0,6039 | 0,5977 | 0,5891 |
| Challenger | 2020–2026 | 8.173 | 0,6389 | 0,6038 | 0,5992 | 0,5895 |
| Challenger | 2024–2026 | 5.597 | 0,6402 | 0,6070 | 0,6008 | 0,5932 |
| ITF | 2020–2026 | 168.851 | 0,6307 | 0,5840 | 0,5747 | 0,5278 |
| ITF | 2024–2026 | 75.916 | 0,6298 | 0,5776 | 0,5690 | 0,5299 |
| alle | 2020–2026 | 202.981 | 0,6311 | 0,5872 | 0,5787 | 0,5381 |
| alle | 2024–2026 | 93.602 | 0,6304 | 0,5828 | 0,5746 | 0,5413 |

Anders als bei ATP ist elo2 auch bei ITF besser als das einfache Elo.

Gerechnet am 22.12.2026 aus dem gespeicherten Lauf, ohne neuen Backtest. Dieselbe Rechnung auf `baseline_atp.parquet`
ergibt die ATP-Tabellen oben Zeile für Zeile. Gap, Intervalle und Go/No-Go liefert der Befehl unter „Block-KI (#85)“,
die übrigen Spalten:

```python
import pandas as pd
from src.evaluation import metrics
d = pd.read_parquet('data/bench/out/baseline_wta.parquet')
main, models = d[d['level'] == 'main'], ['market', 'rank', 'elo', 'elo2', 'gbdt', 'stack']
print(metrics.metric_table(main, models))
print(metrics.significance_vs_market(main[main['year'] >= 2024], models))   # Kennzahl 2024–2026 mit Block-KI
print(metrics.metric_table(d, ['rank', 'elo', 'elo2', 'gbdt'], by='level', sources=None))  # ab 2024: d[d['year'] >= 2024]
```

## Wirkung von #40 und #76

Walk-forward 2025–2026, jährlicher Refit, `market,elo2,gbdt`. Rohdaten vom 27.11.2026 (letzter Nightly), je Stand mit dem Code dieses
Stands gebaut. „alt" ist `main` vor beiden PRs (912c878), „nur PR 72" der Stand nach #40 (93deb08), „beide" `main` nach
#72 und #77.

| Tour | Stand | Haupttour-Matches | Markt | gbdt | Gap gbdt − Markt | 95-%-KI |
|---|---|---:|---:|---:|---:|---|
| ATP | alt | 4.978 | 0,6005 | 0,6083 | +0,0078 | [+0,0036, +0,0124] |
| ATP | nur PR 72 | 4.985 | 0,6006 | 0,6091 | +0,0085 | [+0,0044, +0,0126] |
| ATP | beide | 4.985 | 0,6006 | 0,6098 | +0,0092 | [+0,0049, +0,0135] |
| WTA | alt | 4.616 | 0,5850 | 0,5977 | +0,0126 | [+0,0080, +0,0173] |
| WTA | nur PR 72 | 4.757 | 0,5854 | 0,5997 | +0,0143 | [+0,0099, +0,0188] |
| WTA | beide | 4.757 | 0,5854 | 0,6003 | +0,0148 | [+0,0105, +0,0191] |

- **#76 (Leck)** vergrößert den Gap auf denselben Daten um 0,0007 (ATP) bzw. 0,0005 (WTA). Das ist die erwartete
  Richtung: Das Leck hatte dem Modell geholfen. Bei ATP liegt das knapp über der Spannweite der drei Seeds aus #36 (0,00054), bei
  WTA genau darauf (0,00051), dort also nicht vom Zufall zu unterscheiden. Über alle Level ändert sich gbdt kaum (ATP 0,5765 → 0,5767).
- **#40 (Namen)** bringt 2.164 Matches mehr mit Quote (55.311 → 57.475) und WTA 141 Haupttour-Matches mehr in der
  Stichprobe gegen den Markt. Der Gap steigt um 0,0007 (ATP) bzw. 0,0017 (WTA), weil sich die Stichprobe ändert, nicht
  weil das Modell schlechter wird: Über alle Level bleibt gbdt gleich (WTA 0,5571 → 0,5566).
- Für 2026 allein, am 24.12.2026 aus denselben Vorhersagen gerechnet („alt“ → „nur PR 72“, gbdt − Markt): WTA +0,0142
  [+0,0075, +0,0206] → +0,0146 [+0,0087, +0,0199] bei 2.312 → 2.360 Matches, ATP +0,0053 [−0,0013, +0,0119] → +0,0061
  [−0,0002, +0,0126] bei 2.452 → 2.454. Befehl, mit den lokalen Dateien `cmp_alt_<tour>.parquet` und
  `cmp_pr72_<tour>.parquet` aus `data/bench/out/`:
  `d = pd.read_parquet(datei); metrics.significance_vs_market(d[(d['level'] == 'main') & (d['year'] == 2026)], ['market', 'elo2', 'gbdt'])`
- Die in #40 erwartete Verbesserung des WTA-Gaps (0,018 → 0,012) tritt nicht ein. Die 0,018 stammten aus Vorhersagen
  eines älteren Modells. Das heutige gbdt nutzt den Rang aus der tennis-data-Zeile und kam mit den Phantom-Spielern
  schon zurecht.

Ergebnis: Beide Fixes machen die Zahlen ehrlicher, nicht besser. Das Modell war vorher leicht zu gut dargestellt.

## Wirkung von #83

Dieselbe Paarung zweimal binnen 16 Tagen: Bisher fehlte dem zweiten Match die Quote oder sie hing am falschen. Gemessen am
25.12.2026 auf dem Dev-Fenster 2021–2024, Standardmodell `gbdt`, jährlicher Refit, beide Stände mit demselben Code
(`f2d0a37`). SHA-256 der `matches.csv` vorher `fd62b621a974`, nachher `7c10abd8e2f2`. Rohdaten und
`matches_from2005.csv` sind gleich.

```bash
python -m src.evaluation.backtest --start 2021 --end 2024 --tour atp --models market,elo2,gbdt --level all --gbdt-refit year --no-refresh --out data/wf_atp.parquet
```

| Tour | Stand | Haupttour-Matches | Markt | gbdt | Gap gbdt − Markt | 95-%-KI |
|---|---|---:|---:|---:|---:|---|
| ATP | vorher | 10.295 | 0,5846 | 0,5943 | +0,0097 | [+0,0070, +0,0125] |
| ATP | nachher | 10.437 | 0,5854 | 0,5948 | +0,0094 | [+0,0066, +0,0123] |
| WTA | vorher | 9.527 | 0,5861 | 0,5915 | +0,0054 | [+0,0027, +0,0082] |
| WTA | nachher | 9.637 | 0,5866 | 0,5923 | +0,0056 | [+0,0029, +0,0086] |

- Der Gap ändert sich um −0,0002 (ATP) und +0,0002 (WTA). Beides liegt unter der Rauschgrenze von 0,0007 (Abschnitt
  „Rauschgrenze“). Die Korrektur macht die Stichprobe vollständiger, der Befund bleibt gleich.
- Auf den Matches, die beide Stände enthalten, bleibt der Gap fast stehen: ATP 0,0095 → 0,0095 (10.281), WTA
  0,0054 → 0,0055 (9.521).
- Falsch zugeordnete Quoten sind selten, aber teuer: Die 14 ATP-Matches, die ihre Quote verlieren, hatten im Mittel
  einen Gap von +0,13, die 6 der WTA +0,05. Neu dabei sind 156 (Gap +0,007) und 116 Matches (+0,019).
- Kein Quartals-Refit und damit keine neue Baseline. Die Trainingszeilen vor 2015 (`matches_from2005.csv`) stammen in
  beiden Ständen noch aus dem alten Abgleich. Je Lauf 109 bis 118 CPU-Minuten, Spitze 3,9 GB.

## Rauschgrenze

Gemessen am 22. und 24.12.2026 (#84): Standardmodell `gbdt` je Tour (Stand M2, Vorgeschichte ab 2005) mit den Seeds
0 bis 9, sonst alles gleich. 2025–2026, jährlicher Refit, Code `2d33a44`, `matches.csv` SHA-256 `ec05a37a3d94`,
`matches_from2005.csv` `9d56ec5e4829`.

```bash
python -m src.evaluation.noise --tour atp --seeds 10
python -m src.evaluation.noise --tour wta --seeds 10
python -m src.evaluation.noise --tour all --report     # nur die Tabelle
```

| Tour | Auswahl | n | Seeds | σ | 95-%-KI für σ | Spannweite | 95 % der Seed-Paare höchstens |
|---|---|---:|---:|---:|---|---:|---:|
| ATP | Haupttour | 8.310 | 10 | 0,00027 | [0,00019, 0,00049] | 0,00067 | **0,00065** |
| ATP | Haupttour scharf | 4.985 | 10 | 0,00035 | [0,00024, 0,00064] | 0,00105 | 0,00089 |
| ATP | alle Level | 74.885 | 10 | 0,00012 | [0,00008, 0,00021] | 0,00034 | 0,00032 |
| WTA | Haupttour | 7.961 | 10 | 0,00018 | [0,00013, 0,00033] | 0,00058 | **0,00050** |
| WTA | Haupttour scharf | 4.757 | 10 | 0,00026 | [0,00018, 0,00048] | 0,00084 | 0,00069 |
| WTA | alle Level | 54.378 | 10 | 0,00017 | [0,00012, 0,00031] | 0,00052 | 0,00043 |

σ ist die Standardabweichung des Log Loss über die Seeds, das KI rechnet mit Chi-Quadrat (9 Freiheitsgrade). Die letzte
Spalte ist das 95-%-Quantil der Beträge aller 45 paarweisen Differenzen: So weit liegen zwei Läufe desselben Modells
auseinander, wenn nur der Seed anders ist.

- **Maßgeblich für Punkt 4 der Annahmeregel** ist die Haupttour mit allen Matches, und zwar die Tour mit dem größeren
  Wert ([vor der Messung festgelegt](https://github.com/DanielD0304/tennis-market-efficiency/issues/84#issuecomment-7957178699)).
  Das ist ATP mit 0,00065, also mehr als die Grenze von 0,0005. Auf ATP liegen 22 % der Seed-Paare weiter als 0,0005
  auseinander, auf WTA 7 %. Aufgerundet auf 0,0001 ergibt das **0,0007**,
  die Grenze seit dem 24.12.2026 ([`ROADMAP.md`](ROADMAP.md#entscheidungen)).
- Die Messung ist vermutlich eine vorsichtige Obergrenze. Entschieden wird auf 2021–2024 mit Refit je Quartal, also mit 16 Fits
  statt 2 und rund doppelt so vielen Matches. Das einzige Seed-Paar dort (#37, ATP, Modell ohne Gruppen) lag 0,0001
  auseinander. Ein Paar reicht nicht, um die Grenze danach zu setzen.
- Vorher (#36) standen hier drei Seeds des Modells ohne Gruppen: Haupttour mit scharfem Preis σ 0,00027 (ATP) und
  0,00026 (WTA), alle Level 0,00008 und 0,00015. Auf ATP ist σ jetzt höher, die Intervalle überlappen aber deutlich.

Laufzeit: ATP 685 CPU-Minuten, WTA 877 (nach einem Neustart des Rechners fortgesetzt, die Feature-Tabelle wurde zweimal
gebaut), Spitzenspeicher 4,4 GB. Auf WTA 2016 stimmen Seed 0 und 1 bitgleich mit dem normalen Backtest überein.

## Block-KI (#85)

Gerechnet am 11.12.2026 auf gespeicherten Walk-forward-Vorhersagen, ohne neuen Backtest: `metrics.significance_vs_market`
mit `cluster=None` (naiv, jedes Match einzeln), `'tourney_week'` (Standard seit #85) und `'player_week'`, je 2.000
Ziehungen, Seed 0, Haupttour mit scharfem Preis.

Befehl: `python -m src.evaluation.block_ci data/bench/out/baseline_atp.parquet data/bench/out/baseline_wta.parquet --by-year`

- ATP: `data/bench/out/baseline_atp.parquet` = Lauf der Baseline oben (2020–2026, Refit je Quartal), 16.494 Matches.
- WTA: `data/bench/out/baseline_wta.parquet`, Lauf vom 09.12.2026 mit demselben Verfahren (2020–2026, Refit je Quartal,
  Rohdaten vom 15.11.2026, `main` nach #72 und #77), 15.295 Matches.

Faktor = Breite Block-KI / Breite naives KI. Cluster: Turnier × Woche = Tour, Turniername und Kalenderwoche des
Matchdatums; Spieler-Woche = Matches, die in derselben Woche einen Spieler teilen.

| Tour | Modell | Differenz zum Markt | KI naiv | KI Turnier × Woche | Faktor | KI Spieler-Woche | Faktor |
|---|---|---:|---|---|---:|---|---:|
| ATP | rank | +0,0485 | [+0,0440, +0,0533] | [+0,0436, +0,0534] | 1,05 | [+0,0437, +0,0535] | 1,05 |
| ATP | elo | +0,0280 | [+0,0245, +0,0316] | [+0,0245, +0,0317] | 1,03 | [+0,0244, +0,0316] | 1,02 |
| ATP | elo2 | +0,0189 | [+0,0160, +0,0220] | [+0,0157, +0,0220] | 1,06 | [+0,0160, +0,0219] | 0,99 |
| ATP | **gbdt** | **+0,0107** | [+0,0084, +0,0133] | **[+0,0082, +0,0133]** | 1,05 | [+0,0083, +0,0132] | 1,00 |
| ATP | stack | −0,0000 | [−0,0003, +0,0002] | [−0,0003, +0,0002] | 1,02 | [−0,0003, +0,0002] | 0,98 |
| WTA | rank | +0,0477 | [+0,0433, +0,0521] | [+0,0434, +0,0523] | 1,00 | [+0,0433, +0,0523] | 1,01 |
| WTA | elo | +0,0234 | [+0,0204, +0,0263] | [+0,0201, +0,0266] | 1,09 | [+0,0205, +0,0264] | 0,99 |
| WTA | elo2 | +0,0196 | [+0,0167, +0,0222] | [+0,0166, +0,0225] | 1,06 | [+0,0169, +0,0224] | 1,00 |
| WTA | **gbdt** | **+0,0150** | [+0,0122, +0,0175] | **[+0,0122, +0,0176]** | 1,02 | [+0,0123, +0,0177] | 1,02 |
| WTA | stack | +0,0001 | [−0,0002, +0,0004] | [−0,0002, +0,0004] | 0,98 | [−0,0002, +0,0004] | 0,99 |

Cluster: ATP 516 Turnierwochen bzw. 1.726 Spieler-Wochen-Komponenten, WTA 454 bzw. 1.589. Go/No-Go bleibt überall
NO-GO, die DM-p-Werte ändern sich nicht nennenswert (stack ATP 0,85 naiv, 0,85 Block).

gbdt − Markt je Jahr, naiv gegen Turnier × Woche (67 bis 88 Cluster je Jahr, 2020 nur 36 bei ATP und 26 bei WTA):

| Jahr | ATP naiv | ATP Block | Faktor | WTA naiv | WTA Block | Faktor |
|---|---|---|---:|---|---|---:|
| 2020 | [+0,0041, +0,0255] | [+0,0035, +0,0244] | 0,98 | [−0,0016, +0,0243] | [−0,0033, +0,0258] | 1,12 |
| 2021 | [+0,0006, +0,0147] | [−0,0003, +0,0156] | 1,13 | [+0,0101, +0,0238] | [+0,0097, +0,0238] | 1,04 |
| 2022 | [+0,0066, +0,0196] | [+0,0060, +0,0199] | 1,07 | [+0,0162, +0,0310] | [+0,0164, +0,0324] | 1,08 |
| 2023 | [+0,0113, +0,0230] | [+0,0117, +0,0221] | 0,89 | [+0,0071, +0,0200] | [+0,0069, +0,0200] | 1,02 |
| 2024 | [+0,0027, +0,0137] | [+0,0019, +0,0140] | 1,10 | [+0,0025, +0,0151] | [+0,0022, +0,0151] | 1,03 |
| 2025 | [+0,0034, +0,0153] | [+0,0032, +0,0150] | 0,99 | [+0,0059, +0,0188] | [+0,0056, +0,0189] | 1,04 |
| 2026 | [+0,0007, +0,0133] | [+0,0001, +0,0138] | 1,08 | [+0,0114, +0,0228] | [+0,0114, +0,0226] | 0,99 |

Varianten gegen gbdt (`metrics.compare_to_base`, Grundlage der Annahmeregel): gbdt mit Seed 1 und 2 gegen Seed 0 aus der
Rauschgrenze aus #36 (`data/bench/out/cmp_neu_*.parquet`, `seed1_*`, `seed2_*`, 2025–2026, jährlicher Refit). Faktor
Turnier × Woche über alle Scopes (alle, main, challenger, itf, main scharf) und beide Seeds: ATP 0,97 bis 1,07, WTA
0,92 bis 1,03; Spieler-Woche ATP 0,93 bis 1,09, WTA 0,91 bis 1,06. Dieses Fenster war damals der Holdout (bis #86), gemessen wurde
nur die Breite des Intervalls, nichts am Modell oder an der Regel danach gewählt.

Was das heißt:
- Die Abhängigkeit innerhalb einer Turnierwoche ist für Log-Loss-Differenzen klein. Die Block-KI ist im Mittel nur
  rund 0 bis 5 % breiter, einzelne Jahre bis 13 %. Ein Faktor unter 1 ist Streuung des Bootstraps (bei 67 bis 88
  Clustern je Jahr schwankt die Breite selbst um einige Prozent).
- Am Haupt-Ergebnis ändert sich nichts: gbdt liegt auf beiden Touren signifikant hinter dem Markt.
- Knapp an der Grenze kann es kippen: ATP 2021 schließt die 0 naiv aus ([+0,0006, +0,0147]), mit Block nicht mehr.

Die Tabellen je Modell und je Jahr rechnet `python -m src.evaluation.block_ci` (Befehl oben). Die Faktoren der
Varianten kommen aus `metrics.compare_to_base(pred, models, cluster=c)` auf den Dateien `cmp_neu_*`, `seed1_*` und
`seed2_*` für `c` in `None`, `'tourney_week'` und `'player_week'`. Mit einem neuen Backtest erscheint die Block-KI
direkt: `python -m src.evaluation.backtest ... --cluster tourney_week` (Standard), `--cluster none` für die alte.

## Laufzeit und Speicher

Gemessen am 8.12.2026 (letzte Zeile am 9.12.) auf dem Entwicklungsrechner (16 Kerne, 14,8 GB RAM):

| Lauf | Uhrzeit | CPU | Spitzenspeicher (privat) |
|---|---:|---:|---:|
| Datensatz bauen (`build`) | 4 bis 7 min | | |
| ATP 2025–2026, jährlicher Refit | 6,5 bis 9 min | 2.000 bis 2.600 s | 6,6 bis 6,7 GB |
| WTA 2025–2026, jährlicher Refit | 7 bis 17 min | 2.900 bis 4.400 s | 6,2 bis 6,3 GB |
| ATP 2020–2026, Refit je Quartal | nicht verlässlich gemessen | | |
| WTA 2020–2026, Refit je Quartal (09.12.2026) | 62 min | 35.329 s | 6,5 GB |

Die Uhrzeit ist nur aussagekräftig, wenn der Rechner wach bleibt und genug Speicher frei ist. Mit Browser und
Claude-App lagert ein Lauf aus und braucht dann ein Vielfaches (Issue #80). Die ATP-Baseline lief 12,5 Stunden, mit
Ruhezustand und Auslagern dazwischen.

## Ältere Messungen (übernommen, nicht neu gemessen)

Zahlen, die bis #95 in `ROADMAP.md`, `DETAILS.md` und `ERGEBNISSE_PHASE45.md` standen. Sie stammen aus älteren
Ständen von Code und Daten, sind mit den Tabellen oben nicht direkt vergleichbar und werden hier nur gesammelt, damit
jede Zahl an einer Stelle steht.

### Diagnose vom 15.11.2026

Gerechnet auf `data/eval/timing_predictions.parquet` (Walk-forward 2024–2026, Vorhersagen vom 27.10.2026, vor #40 und
#76) und `data/matches.csv`. Gap = Log Loss gbdt minus Markt, Haupttour mit scharfem Preis.

| Messung | Wert | Issue |
|---|---|---|
| Gap ATP-Haupttour 2024–2026 | 0,0079 | #36 |
| Gap WTA-Haupttour 2024–2026 | 0,0122 (2026 allein 0,0184) | #36 |
| Log Loss gbdt, ATP alle Level 2024–2026 | 0,5723 | #36 |
| Alte README-Tabelle (PR #10) gegen damaligen Stand | gbdt 0,6089 gegen Markt 0,5891; damals aktuell ATP 0,6027 gegen 0,5948 | #36 |
| Phantom-Spieler (`Wang Xin.`, `Osorio M.`) | fünf Namen tragen 16 % des WTA-Gaps 2024–2026 und ein Drittel des Gaps 2026 | #40 |
| Modell und Markt weit auseinander (über 15 Punkte) | 3 bis 5 % der Matches tragen 34 bis 39 % des Gaps | #39, #49 |
| Nach 14 bis 30 Tagen Pause | Gap ATP 0,0127 gegen 0,0069, WTA 0,0246 gegen 0,0093 | #48 |
| Erste Runde R128 | Gap ATP 0,0105, WTA 0,0157 | #51 |

### Timing-Backtest: Log Loss der Marktpreise

Lauf vom 30.10.2026 (Daten bis 29.10., `python -m src.evaluation.timing --models elo2,gbdt`), Ergebnis und Regeln in
[`DETAILS.md`](DETAILS.md#ergebnis-des-timing-backtests-stand-30102026).

| Venue | −24 h | −1 h | Closing |
|---|---:|---:|---:|
| Polymarket | 0,602 | 0,571 | 0,563 |
| Kalshi | 0,585 | 0,561 | 0,560 |

- Ein älterer Stand (bis #95 in `DETAILS.md`, Stichprobe dort nicht angegeben) nannte für Polymarket 0,658 zur Eröffnung
  gegen 0,569 im Closing.
- Modell gegen Preis (`ll_diff` = Log Loss Modell − Log Loss Preis zum Zeitpunkt t): Ab −24 h ist der Preis auf jedem
  Level mindestens so gut wie jedes Modell allein, ab −1 h überall klar besser. Nur zur Eröffnung ist das Modell besser,
  dort ist der Preis aber kein Kurs. Der Blend gewinnt meist nur wenige Tausendstel, bei ITF etwas mehr (Kalshi −6 h
  −0,016, Polymarket −6 h −0,006).
- Polymarket ITF, Preis −1 h, je Monat: 05/2026 0,551, 06 0,533, 07 0,535, 08 0,560, 09 0,575, 10 0,566.
- Polymarket ITF −1 h ab August 2026 ohne Kalshi-Gegenstück (1.312 Märkte): Preis 0,684 (ln 2 = 0,693), gbdt 0,600.
  Mit Kalshi-Gegenstück: Preis 0,516 bis 0,541, gbdt 0,560 bis 0,580. In liquiden Märkten mit Preisen um 0,5
  (Kalshi-Gegenstück mit ≥ 100 Kontrakten, PM-Volumen über 2.000 $, 298 Märkte): Preis 0,693, gbdt 0,731.

### Marge-Methoden im Vergleich

Gemessen auf Kopien der Daten vom 31.10.2026, Begründung der Wahl in [`DETAILS.md`](DETAILS.md#sharp-vs-rest-srcevaluationsharppy).

- Power minus Shin, Log Loss auf 49.703 Pinnacle-Matches (2015 bis Januar 2026, ohne W/O), in 10⁻⁴: alle Matches −0,04
  [−0,82, +0,90]; ab Quote 4,25 auf beendeten Matches −4,9 [−8,5, −1,3], mit Aufgaben −2,0 [−5,3, +1,4].
- `odds/report.vs_pinnacle`, Polymarket gegen Pinnacle-Closing (808 Matches), Log-Loss-Differenz proportional
  −0,0070 [−0,0142, −0,0002], mit Power −0,0059 [−0,0132, +0,0010].
