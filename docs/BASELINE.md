# Baseline

Stand der Modelle gegen den Markt, gemessen mit der aktuellen Pipeline. Zahlen in README und Doku kommen von hier.
Wie gemessen wird, steht in [`EXPERIMENTS.md`](EXPERIMENTS.md), Ziele in [`ROADMAP.md`](ROADMAP.md).

## Stand

| | |
|---|---|
| Gemessen | ATP: 21./22.11.2026, WTA: offen (siehe unten) |
| Code | `main` nach PR #72 (Namensabgleich, #40) und PR #77 (Reihenfolge der Runden, #76) |
| Daten | Rohdaten vom 15.11.2026 (`data/raw`, Markt-Historie `data/odds/history`), mit diesem Code gebaut: 674.099 Matches, letztes Match 15.11.2026 |
| Befehl | `python -m src.evaluation.backtest --start 2020 --end 2026 --tour atp --models market,rank,elo,elo2,gbdt,stack --level all --no-refresh` |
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

## WTA

Offen. Der Lauf brach zweimal ab, zuerst durch das Ende der Session, dann durch Ruhezustand und Auslagern (#80). Er ist für
die nächste Nacht vorgesehen und wird hier nachgetragen. Bis dahin gelten die WTA-Zahlen aus dem Vergleich unten
(2025–2026, jährlicher Refit): Gap +0,0148 [+0,0105, +0,0191] auf 4.757 Haupttour-Matches.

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
  Richtung: Das Leck hatte dem Modell geholfen. Bei ATP liegt das knapp über der Spannweite der Seeds (0,00054), bei
  WTA genau darauf (0,00051), dort also nicht vom Zufall zu unterscheiden. Über alle Level ändert sich gbdt kaum (ATP 0,5765 → 0,5767).
- **#40 (Namen)** bringt 2.164 Matches mehr mit Quote (55.311 → 57.475) und WTA 141 Haupttour-Matches mehr in der
  Stichprobe gegen den Markt. Der Gap steigt um 0,0007 (ATP) bzw. 0,0017 (WTA), weil sich die Stichprobe ändert, nicht
  weil das Modell schlechter wird: Über alle Level bleibt gbdt gleich (WTA 0,5571 → 0,5566).
- Die in #40 erwartete Verbesserung des WTA-Gaps (0,018 → 0,012) tritt nicht ein. Die 0,018 stammten aus Vorhersagen
  eines älteren Modells. Das heutige gbdt nutzt den Rang aus der tennis-data-Zeile und kam mit den Phantom-Spielern
  schon zurecht.

Ergebnis: Beide Fixes machen die Zahlen ehrlicher, nicht besser. Das Modell war vorher leicht zu gut dargestellt.

## Rauschgrenze

gbdt mit Seed 0, 1, 2 auf denselben Fenstern (2025–2026, jährlicher Refit, Stand „beide"):

| Tour | Haupttour mit scharfem Preis | alle Level |
|---|---|---|
| ATP (4.985 / 74.931 Matches) | Standardabweichung 0,00027, Spannweite 0,00054 | Standardabweichung 0,00008, Spannweite 0,00014 |
| WTA (4.757 / 54.425 Matches) | Standardabweichung 0,00026, Spannweite 0,00051 | Standardabweichung 0,00015, Spannweite 0,00027 |

Eine Variante, die auf der Haupttour weniger als etwa 0,0005 bis 0,0008 gewinnt, ist vom Zufall des Seeds nicht zu
unterscheiden. Über alle Level ist die Grenze rund fünfmal kleiner.

## Laufzeit und Speicher

Gemessen am 8.12.2026 auf dem Entwicklungsrechner (16 Kerne, 14,8 GB RAM):

| Lauf | Uhrzeit | CPU | Spitzenspeicher (privat) |
|---|---:|---:|---:|
| Datensatz bauen (`build`) | 4 bis 7 min | | |
| ATP 2025–2026, jährlicher Refit | 6,5 bis 9 min | 2.000 bis 2.600 s | 6,6 bis 6,7 GB |
| WTA 2025–2026, jährlicher Refit | 7 bis 17 min | 2.900 bis 4.400 s | 6,2 bis 6,3 GB |
| ATP 2020–2026, Refit je Quartal | nicht verlässlich gemessen | | |

Die Uhrzeit ist nur aussagekräftig, wenn der Rechner wach bleibt und genug Speicher frei ist. Mit Browser und
Claude-App lagert ein Lauf aus und braucht dann ein Vielfaches (Issue #80). Die ATP-Baseline lief 12,5 Stunden, mit
Ruhezustand und Auslagern dazwischen.
