# Technische Details (Langfassung)

Diese Datei ist die ausführliche Dokumentation. Die Kurzfassung steht in der [README](../README.md), Ziele und
Entscheidungen in [`ROADMAP.md`](ROADMAP.md). Zahlen zu Log Loss und Gap stehen nur in [`BASELINE.md`](BASELINE.md)
und im Log von [`EXPERIMENTS.md`](EXPERIMENTS.md), hier wird darauf verwiesen.

Ursprünglich ein Lernprojekt, um Tennis-Ergebnisse mit einem Transformer-Modell vorherzusagen. Der Transformer
(Encoder from scratch, PyTorch) ist seit #91 aus `main` entfernt. Sein letzter Stand mit Architektur, Training,
Lernkurve und den alten Ergebnissen liegt auf dem Branch [`transformer-legacy`](https://github.com/DanielD0304/tennis_transformer/tree/transformer-legacy).
Live-Modell ist `gbdt` (LightGBM), Messlatte ist der Markt (siehe „Evaluation“).

## Projektstruktur

```
tennis_transformer/
├── data/                    # Gespeicherte Daten
├── src/
│   ├── config.py            # Gemeinsame Einstellungen (Datenbeginn, Live-Modell)
│   ├── data_loader.py       # data/matches.csv lesen, Schema für die Features
│   ├── features.py          # Feature-Tabelle für gbdt (nur Matches vor dem Match)
│   ├── elo.py               # ELO-Rating (alt) und Elo2 (538-K, Untergrund-Mix, Tuning)
│   ├── models/              # LightGBM (gbdt.py), Stacking (stack.py), Kalibrierung (calibration.py)
│   ├── predict.py           # Live-Vorhersagen für anstehende Matches
│   ├── names.py             # Spielernamen aus verschiedenen Quellen abgleichen
│   ├── update_data.py       # Daten laden & data/matches.csv bauen (täglicher Refresh)
│   ├── evaluation/          # Walk-forward-Backtest, Metriken gegen den Markt, Venues, Wett-Simulation, Timing
│   ├── odds/                # Polymarket-/Kalshi-Historie laden und lesen, Matching, Report
│   └── sources/             # Sackmann-Archiv, tennis-data.co.uk, ESPN + Zusammenführung
├── dashboard/               # Django-App CourtIQ: Spielplan, Ergebnisse, Vorhersage
│   ├── data_processing/     # Predictor-Cache
│   └── manage.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/DanielD0304/tennis_transformer.git
cd tennis_transformer
pip install -r requirements.txt
```

Prüfungen wie in der CI (`.github/workflows/ci.yml`):

```bash
python -m pytest
vulture src vulture_whitelist.py --min-confidence 80   # toter Code; bewusst behaltene Namen mit Begründung in vulture_whitelist.py (#93)
```

## Verwendung

### 1. Web-Interface
```bash
cd dashboard
python manage.py runserver
```
Unter http://127.0.0.1:8000/ zeigt **CourtIQ** Einzel mit Startzeiten in Berliner Zeit.
**Upcoming** zeigt anstehende Matches, **Finished** die letzten 365 Tage. Spielplan und aktuelle
Ergebnisse kommen von Kalshi, soweit dort erfasst. Die Seite fragt sie beim Öffnen und bei
manueller Aktualisierung ab. Favoriten und vor Spielbeginn angezeigte Prognosen bleiben im Browser.

Für **Performance** spielt CourtIQ die Matches chronologisch mit Elo2 nach, mit bis zu zwei
Jahren Vorlauf. Das ist eine Rückrechnung, keine Messung gespeicherter Live-Prognosen. Das
Archiv liest die zuletzt geänderte Datei aus `data/matches.csv` und `data/matches_from2005.csv`.
Der Aufruf ändert diese Dateien nicht. Fehlende Satzstände lassen sich mit **With set scores** ausblenden.

**Predict match** nutzt das lokale Live-Modell. Im [ausführlichen Formular](http://127.0.0.1:8000/predict/)
zwei Spieler wählen (Autovervollständigung,
Namen in jedem Format wie „Medvedev D.“ oder „D. Medvedev“), dazu optional das Turnier, Untergrund und
Datum. Mit Untergrund „Auto“ (Standard) wird er aus dem Turniernamen bestimmt, ohne Turnier aus dem
laufenden Turnier der Spieler; eine manuelle Auswahl hat Vorrang. Die Seite zeigt
die Siegwahrscheinlichkeit des Live-Modells (`config.live_model`, Standard `gbdt`), faire Quoten, Head-to-Head sowie Ranking, ELO, Form und
die letzten Matches beider Spieler. Bei Tippfehlern gibt es Namensvorschläge. Voraussetzung ist ein
trainiertes Modell unter `models/gbdt_<tour>.pkl` (`python -m src.models.gbdt --tour atp`, ebenso `--tour wta`).

**Gleiche Namen auf ATP und WTA (#124).** Im Live-Stand erhält die WTA-Spielerin bei einer
Namenskollision den Zusatz ` (WTA)`. Bei `resolve`, `resolve_pair` und `predict` kann die
Tour mit `tour='atp'` oder `tour='wta'` angegeben werden, bei `predict_proba` über das Feld
`tour`. Auch Kurzformen berücksichtigen die Tour. Ein expliziter WTA-Zusatz bleibt bindend.
Ohne Tour prüft die Paarung zuerst, auf welcher Tour beide spielen. Gibt es zwei Möglichkeiten,
zählt für jede Tour der ältere der beiden letzten Einsätze. Die Tour mit dem späteren dieser
beiden Daten hat Vorrang. Bei einem einzelnen Namen zählt der jüngste Einsatz. Ein Gleichstand
bleibt ungeklärt. Das Dashboard verwendet dieselbe Zuordnung für Prognose, Form und direkte
Duelle. [Umfang der Kollisionen](EXPERIMENTS.md#gleichnamige-spieler-im-live-pfad-124).

### 2. Entfernte Seiten
Die Seite mit den Live-Quoten von Tipico und bwin (`/scraper/tennis/`, „Value Bets“) ist seit #102 samt Scraper aus
`main` gelöscht. Ein früherer Stand liegt auf dem Tag [`betting-frozen`](https://github.com/DanielD0304/tennis_transformer/tree/betting-frozen)
unter `betscraper/`. So hieß `dashboard/` bis #92 (Unterordner `dataProcessing/`, `dataDisplay/`). Die Fußball-Ansicht
(`/scraper/scrape-odds/`) ist seit #92 entfernt.

## Features

Die Features für `gbdt` baut `src/features.py` (`feature_table`, Gruppen und Spalten dort). Jedes Feature sieht
nur Matches vor dem vorhergesagten Match, `tests/test_features.py` prüft das.

**Feature-Gruppen** (`src/feature_groups.py`, #47) kommen zu diesen Features hinzu:

| Gruppe | Inhalt |
|---|---|
| `serve` | Aufschlag- und Returnpunkte, Asse, Doppelfehler, 1. und 2. Aufschlag, Breakbälle, gegnerbereinigt, je Untergrund, exponentiell gewichtet, Anzahl Stat-Matches |
| `form` | Ergebnis und Game-Anteil gegen die Elo2-Erwartung über 5/10/20 Matches und mit 60 Tagen Halbwertszeit, Elo2 der letzten Gegner |
| `elox` | Elo auf Satzebene (mit Match-Wahrscheinlichkeit `elo_set_prob_a`), Elo auf den Game-Anteil, schnelles minus langsames Elo |
| `market` | Rating aus früheren Marktpreisen (#49, live noch nicht angeschlossen) |

**Standardmodell je Tour** (`feature_groups.DEFAULT_GROUPS` und `DEFAULT_HISTORY`, die eine Stelle dafür):

| Tour | Gruppen | Grund (Experiment-Log, 18.12.2026, Dev 2021–2024, Quartals-Refit, Block-Bootstrap) |
|---|---|---|
| ATP | `activity`, `context`, `speed`, Vorgeschichte ab 2005 (seit 19.12.2026, Kombination M2) | Gegen das Modell ohne Gruppen, mit Live-Masken (Kaggle, #68): `gbdt.activity.context.speed:history=2005` Haupttour −0,0032, KI [−0,0051, −0,0014], 13/16, Challenger −0,0041, ITF −0,0037 (beide signifikant besser). Ohne Historie (−0,0006) und jede Gruppe einzeln (activity −0,0004, context +0,0005, speed −0,0004, history=2005 −0,0010) verworfen; `matchup` statt `speed` und `lefty`/`venue` obendrauf verworfen. Davor (19.12.2026): Rückfall auf das Modell ohne Gruppen, weil `serve` + `elox` maskiert nicht besteht (ROADMAP 18.12.2026 (c)) |
| WTA | `serve`, `elox`, `activity`, Vorgeschichte ab 2005 (seit 19.12.2026, Kombination M2) | `serve` + `elox` erfüllt Punkt 1 bis 5 (Maskenlauf 19.12.2026: Haupttour −0,0025, KI [−0,0046, −0,0006]). Darauf `gbdt.activity:history=2005` (#68, Kaggle, ohne Masken): Haupttour −0,0047, KI [−0,0066, −0,0028], 15/16, ITF −0,0034; maskiert wie live (Kaggle, 19.12.2026, Punkt 5): Haupttour −0,0043, KI [−0,0059, −0,0026], 15/16, scharfer Preis −0,0047 (0,5948 gegen Markt 0,5861). `lefty`/`venue` obendrauf verworfen |

Im Log steht bei allen drei „angenommen, wenn live verfügbar (Punkt 5)“: Punkt 5 war beim Eintrag nicht
geprüft (siehe „Bekannte Lücken“ unten); der Maskenlauf vom 19.12.2026 hat ATP auf das Modell ohne Gruppen
zurückgesetzt, die heutigen Standardmodelle bestehen ihn (Tabelle oben). Für ATP gilt die geschriebene Annahmeregel: `serve.elox` erfüllt Punkt 1 bis 4 und wird übernommen. Eine nach der
Messung vorgeschlagene Zusatzregel („Kombinationen nur aus Gruppen, die einzeln bestehen“) hat Daniel abgelehnt
(`ROADMAP.md`, Entscheidungen, 18.12.2026). Die Zahlen stehen im
Experiment-Log (`docs/experiments/log.csv`,
`python -m src.evaluation.experiment --variants gbdt.serve,gbdt.form,gbdt.elox,gbdt.serve.elox --issue 47`, gemessen
gegen das Modell ohne Gruppen, Spalte `basis` = „gbdt ohne Gruppen“; heute heißt dieser Lauf
`--base gbdt.plain:history=2015 --variants gbdt.plain.serve:history=2015,gbdt.plain.form:history=2015,gbdt.plain.elox:history=2015,gbdt.plain.serve.elox:history=2015`).

**Live-Pfad der Kombination M2 (#68).** Training (`python -m src.models.gbdt --tour <tour>`) lädt die Daten ab
`DEFAULT_HISTORY` (vor 2015 aus `data/matches_from2005.csv`, `history.load_long`) und trainiert auf den Matches ab
`config.data_years_start`, wie die Variante `gbdt:history=2005` im Runner. `MatchPredictor` baut seinen Stand ab
demselben Jahr und lehnt ein Modell mit anderer Vorgeschichte ab (`GBDTModel.history`). Für `context` und `speed`
bestimmt `predict()` die Austragung (`tourney_for`): Läuft eine mit diesem Namen für beide Spieler noch (kein Finale,
höchstens 10 Tage alt, keiner hat dort verloren), zählt ihr Turnierverlauf; sonst die laufende Austragung der Spieler,
auch bei abweichendem Namen (Sponsornamen); sonst eine neue Austragung mit Kategorie und Land der letzten mit diesem
Namen (ein angegebenes `level` gilt immer, bei gleichnamigen Turnieren verschiedener Level wählt es die Austragung).
Die Runde kommt vom Aufrufer (`rnd`, z.B. aus dem Spielplan) oder aus dem letzten Sieg der Spieler in der Austragung;
in der ersten Runde, nach Q2 und nach RR ohne Angabe bleibt sie leer (in den Daten fehlt sie bei 31 % der Matches ab
2025 ebenfalls). Der elo2-Live-Stand bleibt beim gemessenen Stand ab `config.data_years_start`.
W/O-Zeilen gehen live wie im Training nur in `activity` ein. Paritätstests: `test_live_row_like_gbdt_table` und
`test_live_row_like_gbdt_table_same_edition` und `test_cli_gbdt_matches_live_training` (#123).

**Bekannte Lücken, Punkt 5 der Annahmeregel (live verfügbar).** Gemessen wurde auf 2021–2024 mit fast vollständigen
Sackmann-Scores und -Stats. Live fehlen seit dem Sackmann-Ende (01.06.2026) beide Eingänge zum Teil:

| Eingang | liest | ATP-Haupttour | ATP-Challenger | WTA-Haupttour | ITF | Quelle |
|---|---|---|---|---|---|---|
| Aufschlag-Stats (`w_`/`l_`) | `serve` | 86 % | 63 % | 58 % | 0 % | „Datenquellen“ unten, Probelauf 15.11.2026 |
| Score | `elox` (Satz- und Game-Elo), `features.py` | | 60 bis 65 % | 55 bis 70 % | 0 % | `ROADMAP.md`, Befund #42 |

Ohne Stats bleiben `stat_matches`, `spw_ewm` und die übrigen `serve`-Werte eines Spielers stehen, ohne Score bleiben
`elo_set` und `elo_game` stehen (Game-Elo zählt nur Matches mit mindestens 6 Games). Die Verteilung live weicht also
von der im Training ab, und der Paritätstest (`tests/test_predict.py`) sieht das nicht, weil seine erfundenen Matches
alle Stats und Scores haben. Prüfen lässt sich das ohne Live-Daten mit den Masken des Runners: `--mask-scores` (#42)
und `--mask-stats` (#47) entfernen ab Fensterbeginn Scores bzw. Stats je Level mit dem fehlenden Anteil, etwa
`python -m src.evaluation.experiment --tour wta --variants gbdt.plain,gbdt.plain.elox --mask-scores itf,main=0.42 --mask-stats itf,main=0.42 --issue 47`
(Anteile aus der Tabelle, `gbdt` ist dann das Standardmodell mit den maskierten Gruppen). Bis diese Messung im Log
steht und Daniel über Punkt 5 entschieden hat, gilt die Übernahme als vorläufig (`ROADMAP.md`, 18.12.2026). Die
Maskenläufe stehen seit 19.12.2026 im Log, für die Standardmodelle aus der Tabelle oben jeweils bestanden.

Wer liest `DEFAULT_GROUPS`:

- Backtest und Experiment-Runner: `gbdt` ist das Standardmodell der Tour, die Tour kommt aus den Matches
  (`predictors.tour_of`, ein Lauf je Tour). Gruppen im Variantennamen kommen dazu (`gbdt.form` = Standard + `form`,
  auf WTA ist `gbdt.serve.elox` dasselbe wie `gbdt`). `gbdt.plain` rechnet ohne die Standardgruppen.
  `gbdt.plain.serve:history=2015` entspricht dem früheren `gbdt.serve`. `compare_to_base` misst Basis gegen Variante auf
  derselben Stichprobe; der Cache-Schlüssel der Feature-Tabelle enthält alle Gruppen des Laufs.
- Live-Training: `python -m src.models.gbdt --tour atp|wta` trainiert mit den Gruppen der Tour, das Modell speichert
  sie (`GBDTModel.groups`).
- Live-Vorhersage: `MatchPredictor` führt den Stand aller Gruppen aus `live_groups()` (Vereinigung über die Touren)
  in einem `FeatureBuilder` mit; die Historie bekommt dafür die Aufschlag-Stats, `best_of` und Elo2 vor dem Match aus
  Sicht des Siegers. Ein Modell, dessen Spalten nicht `FEATURES` + Standardgruppen seiner Tour sind (etwa eine Datei
  von vor #47 ohne `groups`), lehnt `_init_gbdt` mit `ValueError` und dem Trainingsbefehl ab. `feature_groups.py`
  steht in `predict.STATE_SOURCES`, der Zustands-Cache wird also bei jeder Änderung neu gebaut.
- Train/Serve-Parität: `tests/test_predict.py::test_live_row_like_gbdt_table` prüft für ATP und WTA auf erfundenen
  Matches, dass die Live-Zeile für das nächste Match der Zeile aus `gbdt_table` gleicht, über alle Spalten des
  Modells. Bekannte Lücken, die der Test nicht abdeckt: `indoor` ist live immer 0 (#74, die Abfrage kennt keinen Court),
  Rang und Spieler-Metadaten nimmt live der letzte bekannte Stand. Bei der WTA ist das seit #179 auch während eines
  Turniers der Rang vom vorigen, bis tennis-data das Turnier veröffentlicht. W/O-Zeilen fehlen live wie im Training.

### Optionale Spielerprofile und Belastung (#127)

Alle vier Gruppen lesen nur den Spielerstand vor dem Match, getrennt nach Tour. Sie sind nicht im
Standardmodell. Basis und Varianten bekommen für #127 dieselbe Vorgeschichte ab 2005, dieselben
Trainingsjahre ab 2015 und je Tour die Masken aus #68. Die Vorabfestlegung und die Befehle stehen in
[#127](https://github.com/DanielD0304/tennis-market-efficiency/issues/127).

Am 20.12.2026 scheiterten alle vier Varianten auf beiden Touren an der Annahmeregel.
Die Gruppen bleiben für die Reproduktion optional. Messwerte und Marktvergleich stehen in
[BASELINE.md](BASELINE.md#spielerprofile-und-belastung-127) und im [Experiment-Log](experiments/log.csv).

| Gruppe | Eingänge und Bedeutung |
|---|---|
| `style` | `player_style.py` bündelt je Spieler die letzten 30 vollständigen Statistikpaare. Ab fünf Beobachtungen mit beiden Aufschlagarten entstehen sechs Achsen – Assanteil, Doppelfehler je zweitem Aufschlag, Quote erster Aufschläge, Unterschied erster und zweiter Aufschlag beim Aufschlagen und Retournieren sowie Aufschlag- minus Returnstärke. Dazu Streuung des Punktvorteils, Anzahl und Alter der Statistiken. |
| `response` | Für bis zu 60 frühere Begegnungen zählt das damalige Gegnerprofil. Direkte Duelle entfallen. Ergebnis minus vorherige Elo2-Erwartung wird nach Profilähnlichkeit (Gauß-Kern mit festen Skalen) und Alter (Halbwertszeit ein Jahr) gewichtet. Acht neutrale Beobachtungen dämpfen kleine Stichproben. Neben Gewicht und Rest steht der Unterschied zur eigenen üblichen Abweichung gegen dieselben Gegner ohne Ähnlichkeitsgewicht. |
| `recovery` | `recovery.py` zählt Punkte in den letzten sieben Tagen und gewichtet Punkte ohne Asse und Doppelfehler mit drei Tagen Halbwertszeit. Bei unvollständiger Erfassung bleiben beide Summen unbekannt und die Abdeckung sichtbar. Dazu Einsätze heute und am Vortag, Finalteilnahme und Titel. Die persönliche Reaktion auf mindestens 160 gewichtete Punkte vor dem jeweiligen Spiel wird als regularisierte Differenz der Elo2-Reste aus bis zu 80 auswertbaren Matches geschätzt. |
| `condition` | Aufschlag- und Returnleistung des letzten Matches im Vergleich zu den vorherigen Quoten beider Spieler, dazu die Veränderung der eigenen Doppelfehlerquote. Bei Aufgabe oder fehlender Statistik bleibt die letzte Leistung unbekannt. Die Zahlen beschreiben ein ganzes Match und erlauben keine medizinische Diagnose. |

W/O zählt in keiner dieser Gruppen. Bei Aufgabe zählen gespielte Punkte für die Belastung, das Match
ändert weder Stilprofil noch Gegnerbilanz. Ohne Statistikpaar kann ein reguläres Ergebnis bei bekanntem
Gegnerprofil weiterhin in `response` eingehen. Einzelne fehlende Felder können durch die bisherige
Nullauffüllung im Lader wie echte Nullen aussehen. Punktzahlen messen keine Laufwege. Die Tagesauflösung
aus #73 erlaubt noch keine verlässlichen Ruhezeiten in Stunden. Ergebnisse müssen mit diesen
Einschränkungen und dem Datenstand des jeweiligen Laufs bewertet werden.

### Individuelle Reaktion auf Gegnerstile (#144)

Der Prototyp in `src/models/style_response.py` setzt auf einem vorgegebenen Stärke-Logit auf. Als
Korrektur kommen die Differenz der Reststärken und die Reaktion von A auf B abzüglich der Reaktion
von B auf A hinzu. Die Reaktion ist das Skalarprodukt aus Gegnerprofil und der Summe gemeinsamer und
persönlicher Koeffizienten. Nur Zeilen vor dem Stichtag bestimmen die Zentrierung und den Fit.
Die Achsenskalierung stammt aus `player_style.SCALES`. Feste Normalprioren mit Standardabweichung
0,35 für Reststärken und gemeinsame Koeffizienten sowie 0,08 für persönliche Koeffizienten ziehen
selten beobachtete individuelle Effekte gegen null. Die Unsicherheit aus der Krümmung pro Spieler
ignoriert Korrelationen zwischen Spielern und mit anderen Parametern. Sie kann zu niedrig ausfallen.
Bei konstantem Profil pro Spieler lässt sich die gemeinsame Reaktion nicht von Reststärke trennen.

`src/evaluation/simulate_response.py` simuliert 80 Personen mit unabhängigen normalverteilten
Logit-Stärken (SD 0,8), Reststärken (0,35) und sechs unabhängigen Stilachsen mit Varianz 0,9 je
Person plus 0,1 je Auftritt. Nur in der ersten Kontrolle entfällt die gemeinsame Reaktion (sonst
SD 0,08). Von 79 zufällig sortierten Runden bleiben 20 mit 800 neuen Paarungen für die Prüfung
reserviert. Im Training wiederholen sich nach 59 Runden die Gegner, die Profile variieren weiter.
Identische Prüfpartien je Dichte, jeder Fit beginnt neu. Stationäre Reaktionen und fehlerfrei
gemessene Profile begünstigen den Ansatz. Keine Schätzung der Effektgröße aus realen Matches.

### Gelernte Aufschlag- und Returnvektoren (#143)

Der eigenständige Prototyp in `src/models/serve_interaction.py` schätzt, wie oft ein Spieler
einen eigenen Aufschlagpunkt gegen einen bestimmten Gegner gewinnt. Er liefert zwei
Wahrscheinlichkeiten pro Begegnung, je eine für den eigenen Aufschlag. Sie müssen sich nicht zu
eins addieren. Der Logit für Aufschläger i, Returnspieler j und Belag k ist

```text
c[k] + s[i] - r[j] + U[i] · V[j]
```

Der erste Teil beschreibt den Belag und die allgemeinen Aufschlag- und Returnstärken. Jeder
Spieler hat zwei Vektoren mit je vier Einträgen. Ihr Skalarprodukt soll eine Besonderheit
der Paarung erklären. Die einzelnen Koordinaten haben keine feste taktische Bedeutung.
Die Kontrolle mit `dim=0` schätzt Belag und Stärken auf denselben Zeilen neu.

- Eine Instanz pro Tour, vollständiger neuer Fit mit `Match.day < cutoff`. Ab dem Stichtag
  bleiben die Parameter bis zum nächsten Fit unverändert. Unbekannte Tage, W/O und ungültige
  Namen entfallen. Unbrauchbare Punktzahlen entfallen je Aufschlagrichtung. Ganzzahlige
  Siege am eigenen Aufschlag müssen zwischen null und der positiven Gesamtzahl liegen.
- Optimiert wird der summierte binomiale Log Loss mit quadratischer Strafe (halbe Quadratsumme
  mal 1 für den Belag, 25 für Stärken und 55 für Faktoren). L-BFGS-B mit analytischem
  Gradienten. Kleine unabhängige Startwerte für beide Vektoren verhindern Stillstand bei null.
  Unbekannte Spieler tragen null bei, bei unbekanntem Belag gilt das Mittel der Belag-Logits.
- `python -m src.evaluation.simulate_serve` erzeugt rein synthetische Welten. Jede umfasst
  64 Spieler mit unabhängigen normalverteilten Stärken (Standardabweichung 0,25), drei
  Belag-Logits (0,45, 0,30, 0,60) und normalverteilte Vierervektoren je Rolle. Der wahre
  Zusatz ist das Skalarprodukt mal der eingestellten Effektgröße geteilt durch zwei.
  Beide Richtungen enthalten je 70 simulierte Aufschlagpunkte.
- Von 63 zufällig angeordneten Runden dienen 48 als Lernplan und die übrigen 15 als
  Prüfplan. Ein oder vier Durchgänge ergeben 48 oder 192 Trainingsmatches je Spieler.
  Wiederholungen haben neue Punktergebnisse. Die Prüfung umfasst dieselben 480 unbekannten
  Paarungen je Welt und Effektgröße. Keine Prüfpartie fließt in einen Fit ein.
- Die [Tabelle](experiments/serve-143.csv) vergleicht das vollständige Modell mit der
  Stärkekontrolle (`strength`), demselben Fit ohne Skalarprodukt (`without`) und einem
  festen Tausch aller Spieleridentitäten nur im Skalarprodukt (`shuffled`). Die Korrelation
  bezieht sich auf den geschätzten und wahren Zusatz in den Prüfpaarungen. Bei Effekt null
  ist sie undefiniert. Die Simulation sagt nichts über reale Matchsiege oder Marktpreise aus.

### Marktfehler direkt lernen (#162)

`src/evaluation/market_error.py` lernt nicht den Matchausgang, sondern was am fairen Pinnacle-Schlusskurs falsch ist:
`p = sigmoid(logit(p_Markt) + Z·w)`. Der Marktlogit steht mit festem Gewicht 1 im Modell, die Merkmale können ihn nur
korrigieren. Ohne ein nützliches Merkmal bleibt bis auf Schätzrauschen der Marktpreis übrig. Das ist eine Diagnose und
gehört nicht zum Standardmodell oder zum Live-Pfad.

Z sind alle 96 `_diff`-Spalten aus `FEATURES` und zehn Gruppen (`GROUPS` im Modul, ohne `market`), geteilt durch die
Standardabweichung im Training, fehlende Werte 0, begrenzt auf ±5. Weil es nur Differenzen und keine Konstante gibt,
kehrt sich beim Tausch von A und B genau das Vorzeichen der Korrektur um. Logistische Regression mit L2 = 3000, Fit je
Quartal auf allen früheren Haupttourmatches mit Pinnacle-Preis ab 2013, Spielerstand über alle Level ab 2005.

Live-Lücken ab 2021 wie bei #68 und #127 (`MASKS`). Zusätzlich fehlt `cond_res_diff`, das einzige der 96 Merkmale, das
Halle oder Freiluft des Matches selbst liest (#74). Nicht nachgebildet sind veraltete Ränge und ein Heimvorteil, der
live nur aus dem Turniernamen kommt.

`suspicious` nimmt Matches heraus, vor denen in der Reihenfolge für einen der Spieler schon dieselbe Begegnung, eine
spätere Runde desselben Turniers oder ein später gestartetes Turnier steht (höchstens 21 Tage). Solche Zeilen könnten
ihr eigenes Ergebnis schon kennen.

```bash
python -m src.evaluation.market_error --build live --tour atp    # ebenso voll und wta
python -m src.evaluation.market_error --issue 162                # wertet alle vier Tabellen aus und schreibt das Log
```

Die Auswertung bricht ab, wenn eine Tabelle aus einem anderen Commit stammt oder `src/` ungesicherte Änderungen hat.

#### Challenger und ITF (#195)

Preisquelle, Level und Zeitraum stehen in einem `Setup`. `HAUPTTOUR` ist der Lauf aus #162, `UNTERBAU` der aus #195. Dort
kommt der Preis von Valuebetennis (`vbt_prices.py`, verknüpft vor den Live-Lücken über die Suche aus `sources/build.py`),
Training ab 03/2022, ein Modell je Level über beide Touren: `p = sigmoid(logit(p_Preis) + b·z·|z| + Z·w)` mit z = Logit des
Preises. b läuft ohne L2-Strafe. Der zweite Vergleich fittet nur b, also die Schieflage ohne Spielerwissen.

Bis Ende 2022 fallen Trainingszeilen weg, deren Preis sich um mehr als 10 Punkte bewegt hat (einzelne Preise aus laufenden
Matches, #188). Das Training endet 14 Tage vor dem Quartal, weil meist nur der Turnierstart bekannt ist. Urteil, Holm-Korrektur
und Pflichtprüfungen stehen in `market_error_lower.py`.

```bash
python -m src.evaluation.vbt_audit --download                                     # einmal, rund 80 MB
python -m src.evaluation.market_error --setup unterbau --build live --tour atp    # ebenso wta, je bis 3,5 GB RAM
python -m src.evaluation.market_error --setup unterbau --issue 195
```

### Historische Schlagprofile (#149, #151)

Nur nichtkommerzielle Vorstudie mit dem [Tennis Abstract Match Charting Project von Jeff Sackmann und den Chartisten](https://github.com/JeffSackmann/tennis_MatchChartingProject)
unter [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Einmalig mit
`python -m src.evaluation.charting --download --coverage` die in `charting_data.REVISIONS` genannten Stände
unter `data/mcp149/` ablegen und die Zuordnung prüfen. Ohne Optionen läuft der Vergleich offline.
Der letzte Git-Stand mit einem vollen Tag Abstand vor Quartalsbeginn ist ein Näherungswert für die
Verfügbarkeit. Der genaue Freischaltzeitpunkt und ein handelbarer Preis sind nicht belegt.

Die drei Tabellen ShotTypes, ShotDirection und ReturnDepth und die lokalen Haupttourmatches müssen über
beide normalisierten Vollnamen, Tour, Runde und Datum (±14 Tage) eindeutig zusammenpassen. Das Fenster beginnt
drei Jahre vor dem Quartal und endet 21 Tage davor (exklusiv). Pro Seite mindestens fünf auswertbare
Partien. Die zu prognostizierende Partie braucht keine Annotation. Je Spieler aggregieren wir die Zähler vor der
Division. Für Vorhand und Rückhand getrennt zählen Winner plus erzwungene Fehler abzüglich eigener vermeidbarer
Fehler je Grundschlag. Dazu kommen Vorhandanteil, Anteil langer Returns (deep geteilt durch deep + shallow),
Longline-Anteil sowie Wechselwirkungen der Vorhandhäufigkeit mit der relativen Rückhandbilanz des Gegners und
der Returntiefe mit dessen Aufschlagquote. Diese Maße hängen auch von Gegnern und Spielsituationen ab.

Kontrolle aus Log-Rangverhältnis und dessen Interaktionen mit Sand und Gras, Siegquote insgesamt und auf dem
Belag, Aufschlag- und Returnpunktquote sowie Log-Verhältnis der Annotationszahlen. Glättung mit zehn Matches
bei 50 % und je 200 Punkten bei 60 bzw. 40 %. Stat-Maske ab 2021 auf der Haupttour ATP 14 %, WTA 42 %.
Je Tour ab 2019 quartalsweise eingefrorene Zeilen, Fit nur auf abgedeckten scharfen Preisen vor dem Puffer.
Alle Differenzen sind antisymmetrisch. Logistische Regression ohne Konstante, RMS-Skalierung im Fit, L2 = 100.
Im Marktvergleich kommt das Logit des fairen scharfen Preises als Offset und Regressor hinzu.

Stichprobe vom 21.12.2026 gegen die Tabellen „Shot Types“ in den Berichten zu
[Hurkacz–Draper](https://www.tennisabstract.com/charting/20230831-M-US_Open-R64-Hubert_Hurkacz-Jack_Draper.html)
und [Ostapenko–Gauff](https://www.tennisabstract.com/charting/20230905-W-US_Open-QF-Jelena_Ostapenko-Coco_Gauff.html).
Die Fgs/Bgs-Schlagzahlen beider Seiten stimmen überein. Im ersten Punkt bei Hurkacz passt die codierte
Rückhand als sehr tiefer Return durch die Mitte zum Punktbericht. Beides stammt aus derselben Quelle.
Die Notation in 1st/2nd, Aufschläger und Spielstand vor dem Punkt sind in der
[Feldbeschreibung](https://github.com/JeffSackmann/tennis_MatchChartingProject/blob/e5bf7a2bde0446798374584442ceeeae1e49a725/data_dictionary.txt)
erklärt. Einzelne Schlagfolgen, Druck und Bewegungsdaten wurden hier nicht modelliert.

### Punktprognosen auf der Haupttour (#147)

`src/evaluation/serve_points.py` prüft das Modell aus #143 auf echten Aufschlagpunkten.
Die Daten kommen lokal aus `matches.csv` und dem tennis-data-Archiv beider Touren ab 2015.
Für die Tageszuordnung gelten die Regeln aus #135 mit Archivnachweis für den Turnierstart.
Namen werden innerhalb der jeweiligen Tour aus dem Datenbestand übernommen. Namenswechsel
können Historien teilen. Der in #41 beschriebene Wechsel der Datenquellen ab 2026 liegt
außerhalb der Prüfung.

- Nur abgeschlossene Einzel mit bekanntem Belag und gültigen Statistiken nach
  `player_style.service` auf beiden Seiten. Gewonnene Aufschlagpunkte sind die Summe der
  gewonnenen ersten und zweiten Aufschläge. Die Siegerreihenfolge wird vor der Auswertung
  in die A/B-Sicht von `prepare_matches` umgerechnet.
- Quartalsweise komplett neue Fits je Tour auf Daten ab 2015 bis ausschließlich 21 Tage vor
  Quartalsbeginn. Der Puffer begrenzt das Datumsrisiko aus #73. Auf der Haupttour werden ab
  2021 wie in #127 für die Trainingshistorie 14 % der ATP- und 42 % der WTA-Statistiken
  maskiert. Alle Modelle sehen identische Eingaben. Teststatistiken dienen nur zur Auswertung
  und werden erst in späteren Fits unter denselben Zeit- und Maskenregeln zugänglich.
- `strength` schätzt Belag und Stärke ohne Interaktion. `full` ergänzt je vier gelernte
  Dimensionen für Aufschlag und Return. Die numerische Skalierung der Optimierungsvariablen
  berücksichtigt die Zahl der Aufschlagpunkte. Die Verlustfunktion, Strafen und Startwerte
  bleiben wie in #143. `without` entfernt das Skalarprodukt aus dem vollständigen Fit.
  `profile` kombiniert die Logits der selbst gewonnenen und vom Gegner zugelassenen
  Aufschlagpunkte der jeweils letzten 30 Spiele abzüglich des Logits der Tourquote.
  Bei weniger als fünf Spielen gilt für die betreffende Seite die Tourquote. Diese Kontrolle
  nutzt die Fenster aus #127 und ist keine Wiederholung der GBDT-Variante.
- `new` verlangt zwei aus den Trainingsdaten bekannte Spieler ohne gemeinsame Trainingspartie.
  Frühere Begegnungen außerhalb der verfügbaren Historie sind möglich. Die Intervalle ziehen
  ganze Turnierwochen oder Spielerwochen gemeinsam für Variante und Referenz. In jeder Ziehung
  wird die Differenz der Verlustsummen durch die Zahl der gezogenen Punkte geteilt.
  `completed` zählt abgeschlossene Spiele vor Datum- und Statistikprüfung im Dev-Fenster.
  `better` zählt Quartale mit geringerem Log Loss als die jeweilige Referenz.

## Datenquellen

Die [Quellenprüfung vom 21.12.2026](DATENQUELLEN.md) dokumentiert die gemessene Abdeckung
ungenutzter Rohspalten, historischer Ranglisten und Grand-Slam-Punkte sowie mögliche Ergänzungen (#154).

Alle Matchdaten landen in `data/matches.csv` (Sackmann-Schema plus `match_date`, `status`, `source`).
Die Rohdaten liegen unter `data/raw/`, nichts davon ist im Repo.

Für den Backtest und das Experiment-Log hält `load_matches` nach einer eventuellen Aktualisierung den
Dateistand vor dem Filtern nach Jahr und Tour fest (#115). Die Zeilenzahl stammt aus dem eingelesenen
DataFrame, der Hash aus der vollständigen CSV. Bei langer Vorgeschichte übergibt `history.load_long`
die Angaben beider Dateien gemeinsam. Das Format der Spalte `daten` steht in [EXPERIMENTS.md](EXPERIMENTS.md).

| Quelle | Inhalt | Aktualität |
|---|---|---|
| [Sackmann-Archiv](https://github.com/Aneeshers/tennis-sackmann-archive) (fester Commit) | ATP und WTA: Ergebnisse **mit Aufschlag-Stats**, Spieler-Metadaten (Nation, Hand, Geburtsdatum); auch Challenger, Qualifikation und ITF (siehe unten) | bis Turnierstart 01.06.2026 (Original-Repo ist offline) |
| [TennisMyLife](https://stats.tennismylife.org/tennis-match-database) (`src/sources/tml.py`) | Ergebnisse **mit Aufschlag-Stats** im Sackmann-Format für ATP-Haupttour, deren Qualifikation, Challenger und WTA-Haupttour; kein ITF, kein WTA 125, keine Challenger- und WTA-Qualifikation; in `data/raw/tml/`. **Nur nicht-kommerzielle Nutzung**, Rohdateien nicht weitergeben (siehe unten) | täglich, geladen ab dem Jahr des Sackmann-Endes |
| [tennis-data.co.uk](https://www.tennis-data.co.uk/alldata.php) | Ergebnisse, Rankings, Untergrund, Indoor/Outdoor, Quoten (Bet365, Pinnacle, Ø); ATP in `data/raw/tuk/`, WTA in `data/raw/tuk_wta/` | wöchentlich nach Turnierende |
| ESPN-Scoreboard | jedes beendete Match (ATP und WTA), auch im laufenden Turnier; nur vereinzelt Challenger/WTA 125, kein ITF, keine Qualifikation | täglich |
| Polymarket/Kalshi-Auflösungen (`data/odds/history`, `src/sources/markets.py`) | Sieger abgerechneter Match-Märkte (ohne Score), vor allem Challenger und ITF nach dem Sackmann-Ende | mit `python -m src.odds.history` |

```bash
python -m src.update_data          # täglicher Refresh, lädt nur Neues (~1 Minute)
python -m src.update_data --full   # alles neu laden (~4 Minuten)
python -m src.update_data --tours atp   # nur eine Tour
python -m src.update_data --levels main # nur Haupttour (Standard: main,challenger,itf)
python -m src.update_data --first-year 2005   # längere Historie (#53) in data/matches_from2005.csv, matches.csv bleibt
```

**Historie vor 2015 (#53).** Geladen wird standardmäßig ab 2015 (`update_data.FIRST_YEAR`), Training und Live-Pfad
lesen ab `config.data_years_start = 2015`; Elo, Elo2 und die Spielerhistorien starten dort kalt. Der Sackmann-Mirror
(fester Commit, Dateiliste per GitHub-API am 18.12.2026 geprüft) hat für alle Datei-Arten lückenlos Jahre vor 2015:
`atp_matches` ab 1968, `atp_matches_qual_chall` ab 1978, `atp_matches_futures` ab 1991, `wta_matches` und
`wta_matches_qual_itf` ab 1968; ab 2005 also Haupttour, Challenger/Qualifikation und ITF beider Touren. Größe der
Rohdateien 2005–2014: 84 MB (ab 2015: 122 MB), die eigene Datei ab 2005 hat damit grob 250 MB (`data/matches.csv`: 150 MB).
tennis-data.co.uk (Quoten) reicht bis 2001 zurück, TennisMyLife und ESPN betreffen nur die Zeit nach dem Sackmann-Ende.
Ein Lauf mit `--first-year` vor 2015 schreibt in eigene Dateien (`data/matches_from2005.csv`,
`data/update_state_from2005.json`, `update_data.history_paths`), `data/matches.csv` und `data/update_state.json` bleiben
unberührt. Grund (Review zu #53): `sources/build.py` kanonisiert Namen über alle geladenen Zeilen (Sackmann-Namen als
Referenz, Alias-Gruppen nach Anzahl Matches, Kurzformen wie „Martin A.“ nur bei mindestens 80 % der Stimmen). Mit mehr
Jahren ändern sich deshalb auch Zeilen ab 2015, vor allem tennis-data/ESPN nach dem Sackmann-Ende; Training, Live-Pfad
und `BASELINE.md` lesen aber genau diese Zeilen. `history.load_long` setzt die Rohdaten einer Variante zusammen: ab 2015
unverändert aus `data/matches.csv`, davor aus der eigenen Datei, deren Namen über die Matches, die in beiden Dateien
stehen (Turnier-ID, Datum, Runde, Matchnummer), auf die Schreibweise von `data/matches.csv` umgestellt werden (nur bei
mindestens 80 % der Stimmen, `history.name_map`). Der Lauf meldet, wie viele Namen umgestellt wurden und wie viele
Spieler der frühen Jahre ab 2015 wieder auftauchen.

Gemessen wird die längere Historie als Variante (`src/history.py`): `gbdt:history=2005` baut die Feature-Tabelle der
Variante aus allen Matches ab 2005 (Elo, Elo2, Formen, H2H, Spielerzählungen), trainiert und ausgewertet wird aber
nur auf den Matches ab `--data-start` wie die Basis. `gbdt:elo2=<satz>` nimmt Elo2-Parameter aus
`history.ELO2_SETS` statt `elo.ELO2_PARAMS`; neue Sätze kommen aus `python -m src.history --tour atp --data-start 2005
--name h2005` (Grid wie `elo.TUNE_GRID`, `c` bis 75 erweitert, nur Daten vor 2020, Log Loss 2017–2019 über alle Level
und je Level). Der Experiment-Runner lädt die Rohdaten einmal ab dem frühesten Jahr und bereitet je Datenstand einen
eigenen Frame vor; die Basis ist bitgleich zum Lauf ohne solche Varianten, und auch die Zeilen der Variante ab 2015
sind dieselben wie die der Basis. Fehlt die Datei mit der langen Historie, bricht er mit dem passenden
`update_data`-Befehl ab. Speicher: je Datenstand ein vorbereiteter
Frame und eine Feature-Tabelle zusätzlich, mit Daten ab 2005 grob das 1,7-Fache der Basistabelle.
Seit #123 bestimmt `history.model_recipes` vor dem Laden in beiden CLIs die Historie je GBDT-Modell. Ohne
explizites `history=` beginnt sie im früheren der beiden Jahre `DEFAULT_HISTORY[tour]` und `--data-start`.
Das gilt auch für `plain`. Gleiche Rezepte teilen sich eine Tabelle. Eigenständiges Elo, Elo2 und die
Trainingsmenge bleiben beim bisherigen Startjahr. Die Masken gelten für alle Datenstände.
Direkte Aufrufe mit eigenen DataFrames laden keine Dateien nach und verwenden die mitgelieferte Historie.

**Level (Spalte `level`: `main`, `challenger`, `itf`).** Aus dem Sackmann-Mirror kommen zusätzlich
`atp_matches_qual_chall_*` (Challenger + Qualifikation der Haupttour), `atp_matches_futures_*` (ITF M15/M25)
und `wta_matches_qual_itf_*` (WTA 125, ITF W15–W100, Qualifikation). Qualifikationen der Haupttour zählen als
`main`, `tourney_level` behält den Sackmann-Code (`C`, `15`, `25`, …). Elo, Historien und Features laufen
über alle Level einer Tour gemeinsam, weil Spieler zwischen den Leveln wechseln. Ausgewertet wird mit
`--level` (`python -m src.evaluation.backtest --level challenger`), Standard bleibt die Haupttour.
Nach dem Sackmann-Ende (01.06.2026) kommen ATP-Haupttour, Challenger und WTA-Haupttour mit Stats von
TennisMyLife (`source='tml'`). ITF, WTA 125 und Qualifikationen, die TennisMyLife nicht führt, kommen aus den
abgerechneten Polymarket- und Kalshi-Märkten (`source='kalshi'`/`'polymarket'`, Sieger aus der Auflösung, kein
Score, RET nicht erkennbar, 50-50-Auflösungen fehlen). Duplikate (dasselbe Match aus mehreren Quellen) erkennt
`build.MatchIndex`, Priorität Sackmann > TennisMyLife > tennis-data > ESPN > Kalshi > Polymarket. Hat eine
Sackmann-Zeile keine Stats, übernimmt sie die von TennisMyLife. ESPN und Polymarket kennzeichnen Challenger nicht,
das Level kommt dort über Turniername und Termin aus Sackmann, TennisMyLife und Kalshi. Den Rang nennen ESPN und die
Märkte nicht. `build._rank_lookup` nimmt den letzten aus einem früheren Match des Spielers, egal wie alt er ist (#45).
Gibt es keinen, bleibt der Rang leer (seit dem 26.12.2026, vorher galt dann der erste spätere, #170).

**WTA-Rang nach dem Sackmann-Ende** (seit dem 27.12.2026, #179): TennisMyLife führt bei einigen WTA-Turnieren die
Rangliste von nach dem Turnier. `tml.load` lässt Rang und Punkte dort leer (`LATE_RANKS`), `build._copy_ranks` nimmt sie
aus der tennis-data-Zeile desselben Matches. Ohne Gegenstück (bisher nur Billie Jean King Cup) gilt wie bei ESPN der
letzte Rang aus einem früheren Match, er kann Monate alt sein. Nennt tennis-data keinen Rang, bleibt er leer. Bei der ATP
bleibt TennisMyLife die Quelle. `build._late_ranks` vergleicht je Turnier die Ränge beider Quellen, `update_data` meldet
Turniere mit unter 80 % gleichen Werten: bei der ATP als Warnung, bei der WTA als Hinweis. Eine Abweichung heißt nur, dass
eine der Quellen eine andere Liste führt, nicht welche. Grenzen: tennis-data nennt bei Cincinnati 2026 (Start am
Donnerstag) die Liste vom Montag danach, ohne Ergebnisse des Turniers, und bei Toronto 2026 die der Vorwoche.

Gemessen im Probelauf vom 15.11.2026 (Datensatz für 2026, Matches von Juni bis November mit Aufschlag-Stats):
ATP-Haupttour 0 % → 86 %, ATP-Challenger 5 % → 63 %, WTA-Haupttour 0 % → 58 %. Der Rest sind vor allem
Challenger- und WTA-Qualifikationen, einzelne Challenger, die TennisMyLife nicht führt, und Junioren-Märkte.

TennisMyLife-Besonderheiten (`tml.load` gleicht sie aus): In der ATP-Haupttour-Datei ist `tourney_date` der Tag
des Matches, in den Challenger-, WTA- und Qualifikationsdateien der Start des Hauptfelds; Turnierstufen als Zahl
(`250`, `500`, `1000`); statt Geburtsdatum das Alter (daraus ein genähertes Geburtsdatum); laufende Turniere in
eigenen Dateien. Für Zeilen, die nur den Turnierstart kennen, sucht `build._window` Duplikate im ganzen Turnier,
bei Qualifikationsrunden zusätzlich 10 Tage davor.

Nutzungsbedingungen TennisMyLife (Stand 11/2026): nur private, schulische und nicht-kommerzielle Forschung.
Kommerzielle Nutzung, ausdrücklich auch Vorhersagemodelle für kommerzielle Dienste und monetarisierte
Wahrscheinlichkeiten, braucht eine schriftliche Erlaubnis. Die Rohdateien dürfen nicht weitergegeben werden,
`data/` ist deshalb nicht im Repo, und die Tests nutzen erfundene Zeilen.

ATP und WTA werden getrennt zusammengeführt (Spalte `tour`), Namen und Matches nie über Touren hinweg
verknüpft; Elo, Historien und H2H laufen pro Tour. Sackmann kennt nur den Turnierstart: Wo dasselbe
Match bei tennis-data oder ESPN vorkommt, wird dessen echtes Datum übernommen, sortiert wird überall
danach (sonst Turnierstart + Runde, `src/chronology.py`).

Der `MatchPredictor` lädt die Daten automatisch neu, wenn der
letzte Refresh älter als 24 Stunden ist. Das Dashboard nicht: Es liest nur (`read_only=True`), schreibt nichts nach
`data/` und zeigt das Alter der Daten an (#102). Beim Zusammenführen werden Spielernamen vereinheitlicht
(„Medvedev D.“, „Wu Yibing“, „Aleksandr Shevchenko“ → ein Name pro Spieler), Duplikate über
Zeitfenster + Spielerpaar erkannt und die Quoten von tennis-data an alle Matches gehängt.

**Namensabgleich** (`src/names.py`, `sources/build.py`). Jede Quelle schreibt Spieler anders, und nach dem
Sackmann-Ende gibt es für ein Match oft keine zweite Quelle, an der sich eine Schreibweise prüfen ließe. Die Regeln:
- Kurzformen von tennis-data gehen über Nachname und Initial. Bei gleichem Nachnamen und Initial kürzt tennis-data
  weiter aus (`Wang Xin.`, `Wang Xiy.`, `Blanch Dar.`): Das Kürzel muss dann zum Vornamen passen (`Wang Xin.` ist
  `Xin Yu Wang`, nicht `Xiyu Wang`).
- Volle Namen mit denselben Namensteilen in anderer Reihenfolge oder Trennung gelten als derselbe Spieler
  (`Wang Xinyu` bei ESPN, `Xin Yu Wang` bei Sackmann). Die Sackmann-Schreibweise ist die Referenz.
- Führt eine Quelle einen Spieler unter anderem Vornamen (`Osorio M.` für Camila Osorio, `Catherine McNally` für
  `Caty Mcnally`), belegt dasselbe Match den Zusammenhang: gleiches Zeitfenster, gleiches Ergebnis über mindestens
  zwei Sätze, der Gegner stimmt, der Nachname auch (`MatchIndex.find_by_score`, Zähler `score_matches`).
- Für belegte Sonderfälle wie Namenswechsel gibt es `src/sources/aliases.csv`. Jede Zeile enthält
  Schreibweise, Zielname, Tour, erstes Jahr (`since`) und Begründung.
- Kurzformen ohne Zuordnung werden nicht still zu Spielern: `update_data` gibt eine Warnung aus und schreibt sie als
  `unresolved_names` nach `data/update_state.json`. `tuk_unmatched` zählt die tennis-data-Zeilen vor dem Sackmann-Ende
  ohne Gegenstück (ihre Quoten fehlen im Datensatz), `tuk_unmatched_names` nennt die häufigsten Namen.

Bis November 2026 (Issue #40) galten Kürzel mit mehr als zwei Buchstaben als volle Namen. `Wang Xin.` fand deshalb nie
zu ihrem Match: Vor dem Sackmann-Ende fehlten die Quoten, danach stand jedes Match doppelt im Datensatz, einmal mit
einer Spielerin ohne Historie, und genau diese Zeile trug die Quote.

Markt-Zeilen (Kalshi, Polymarket) laufen seit dem 24.12.2026 ein zweites Mal durch den Abgleich, wenn die Namen
vereinheitlicht sind (`build._drop_market_duplicates`, Zähler `renamed_duplicates`). Vorher standen Matches doppelt im
Datensatz, wenn zwei Quellen denselben Spieler anders schrieben (`Mimi Xu` und `Mingge Xu`) oder die Schreibweisen
des Siegers keinen gemeinsamen Nachnamen hatten (`Juan Martin` und `Juan Cruz Martin Manzano`). Damit eine
Neuauflage derselben Paarung in der Woche danach erhalten bleibt, muss der Spieltag passen oder, wo nur der
Turnierstart bekannt ist, der Turniername.

**Neuauflagen (#83).** Sackmann kennt nur den Turnierstart, das Zeitfenster reicht deshalb 16 Tage weit. Spielt dieselbe
Paarung darin noch einmal, nahm der Abgleich bis zum 24.12.2026 das erste Match im Fenster. `build._match_rank`
vergleicht jetzt alle Kandidaten:
- Drei Belege zählen: Ergebnis (Games je Satz), Runde und Turnier (Start höchstens 4 Tage auseinander, mit gemeinsamem
  Namenswort 7). Widersprechen zwei davon, ist es ein anderes Match, auch wenn es der einzige Kandidat ist. Einer darf
  abweichen, etwa durch einen Tippfehler im Spielstand oder eine andere Zählung der Runden.
- Innerhalb einer Quelle sind andere Runde oder anderes Turnier immer ein anderes Match.
- Kalshi und Polymarket kennen weder Spielstand noch Runde. Für sie zählen Sieger, Turniername und Spieltag: Ein
  bekannter Tag darf höchstens 2 Tage abweichen. Ist nur der Turnierstart bekannt, gilt der übliche Tag der Runde
  (`ROUND_DAY`), damit das Finale am Sonntag nicht beim Turnier landet, das am Montag am selben Ort beginnt.
- Zeilen ohne Spielstand-Feld (Vorhersagen, Quoten-Snapshots) kennen keinen Sieger. Für sie zählt nur der Spieltag.
- Gleich gute Kandidaten entscheidet die Reihenfolge der Aufnahme. Der Neubau ist damit exakt wiederholbar.

**Falsche Quoten in der Quelle (#83).** tennis-data trägt vereinzelt vertauschte oder fremde Quoten ein (Shanghai 2026:
Bergs mit 1,06 Favorit gegen Alcaraz). `build._drop_contradicted_odds` leert die Quoten eines Matches, wenn Kalshi und
Polymarket eine Stunde vor Beginn höchstens 5 Punkte auseinanderliegen, beide Preise stabil sind (sechs Stunden vorher
höchstens 5 Punkte anders, mindestens 50.000 Umsatz) und die Quote mehr als 15 Punkte daneben liegt. Ergebnis und Modell
spielen dabei keine Rolle. Zähler `odds_contradicted`, die Matches stehen als `contradicted_odds` in
`data/update_state.json`. Das geht erst ab Herbst 2025, ältere Quoten bleiben ungeprüft.

**ITF-Runden (#160).** Markt-Zeilen haben keine Runde (`round` leer). `python -m src.odds.rounds` lädt einmalig die
Regeltexte der ITF-Märkte von Kalshi nach `data/odds/history/kalshi_rounds.parquet`. `python -m src.sources.round_audit` teilt
damit die ITF-Matches ab Juni 2026 in Hauptfeld, Qualifikation, unklar und „doppelt?“ und schreibt `data/round_audit.csv`
(Spalten `klasse`, `runde`, `beleg`, `label`). Die Klasse folgt aus dem weiteren Turnierverlauf und ist deshalb nur für die
Rückschau gedacht. Weder der Build noch das Modell liest eine der beiden Dateien.

**Markt-Namen (#41).** `python -m src.sources.identity_audit` legt `data/identity_audit.csv` an.
Für weitere Läufe einen freien Pfad mit `--output` wählen. `--matches` und `--cutoff YYYYMMDD`
ändern Eingabedatei und Stichtag (Standard 01.06.2026). Eine Zeile je neuem Namen und möglichem
älteren Spieler derselben Tour, auch eine Zeile ohne Treffer. Kleine Schreibunterschiede,
`_same_player` und umgestellte Namensteile dienen der Suche. Überlappungen, Geburtsdaten und
spätere Einsätze sind Prüfhilfen. Das Modell liest diese Datei nie.

Beim Import verwirft `markets.pro_singles` erkennbare Doppel-, Junioren- und Show-Partien.
`market_names.resolve_markets` verarbeitet den übrigen Spielplan tageweise. Ein unbekannter Name wird einem bekannten
Spieler zugeordnet, wenn es genau einen Kandidaten gibt:
- **Gleiche Namensteile** in anderer Reihenfolge oder Trennung oder ein ausgelassener Zweitname: Der Kandidat muss in den
  zwölf Monaten davor aktiv gewesen sein. Unterscheiden sich nur Groß-/Kleinschreibung, Akzente, Bindestriche oder
  Leerzeichen, gilt keine Zeitgrenze.
- **Dasselbe Match bei zwei Quellen:** gleicher Tag und gleicher Gegner, und jede Quelle führt nur einen Spieler gegen ihn.
  Fehlt ein Namensteil oder sind der Nachname und die ersten beiden Buchstaben des Vornamens gleich, genügt ein Match.
  Ist nur irgendein Namensteil gleich („Petr“ und „Pyotr Nesterov“), muss es an zwei Tagen so sein. Der Gegner gilt auch
  dann als gleich, wenn seine beiden Schreibweisen schon verknüpft sind.
- Wie die Quellen das Turnier nennen, spielt bei demselben Match keine Rolle („M15 Getxo“ und „ITF Getxo“, „ATP Umag“ und
  „Croatia Open“). Nur zwei ITF-Turniere mit verschiedenen Orten bleiben ein Widerspruch.
- Kennt das Archiv keine der beiden Schreibweisen, bleibt die zuerst gesehene.

Steht der Kandidat am selben Tag in einem anderen Match, wird an diesem Tag nicht zugeordnet, außer die Namen unterscheiden
sich nur in der Schreibung. Führt **eine** Quelle beide am selben Tag an verschiedenen Turnieren gegen verschiedene Gegner
oder spielen sie gegeneinander, gilt das auch für spätere Termine. Stehen beide mit verschiedenem Geburtsdatum in der
Spielerliste, sind es zwei Personen. Führt das Archiv einen Spieler in zwei Schreibungen („Hee Rae Im“, „Heerae Im“),
bekommen auch die Markt-Zeilen die eine, die der Datensatz verwendet.

Die Regel ändert nur Markt-Zeilen und wirkt nur nach vorn. Schreibweisen aus TML und ESPN, Namen mit Initialen
(„J.J. Wolf“), Namenswechsel und Zuordnungen, die sich erst spät bestätigen, stehen deshalb in `src/sources/aliases.csv`.
Die Tabelle gilt für alle Quellen und wird zuerst angewendet. Ein Alias mit `since` wirkt erst auf Turniere ab diesem Jahr,
neue Einträge stehen auf 2025. So können sie das Dev-Fenster 2021–2024 nicht ändern, ein Test lehnt weitere Einträge ohne
diese Grenze ab. Wer sie weglassen will, misst vorher nach `EXPERIMENTS.md`.

Aufgenommen wurde eine Schreibweise, wenn an mindestens drei Tagen dasselbe Match unter beiden Namen vorkommt oder das
Geburtsdatum passt, und wenn höchstens ein Zehntel dieser Matches verschiedene Sieger nennt. Solche Aliase aus dem
Rückblick sind erlaubt (Entscheidung vom 25.12.2026, `ROADMAP.md`). Die Spalte `note` nennt den Beleg.

Kein späterer Konflikt ändert die Vergangenheit. Zwei bereits bekannte Archivnamen
bleiben getrennt. Marktduplikate dürfen keine rückwirkenden Alias-Gruppen mehr bilden.
`market_names` in `update_state.json` protokolliert je Abweichung Tour, Eingabe, bisherige
Registry-Zuordnung, Ziel vor dem Duplikatabgleich und Zahl der Namensvorkommen.

Bei Polymarket-ITF ohne Tour (#28) müssen beide vollen Namen anhand früherer Einsätze
eindeutig zur selben Tour gehören. Beide Touren müssen geladen sein. Der Build nutzt dafür
Sackmann, TML und ESPN, bei bloßem Turnierstart erst nach dem 16-Tage-Fenster.
Der historische Prognoseabgleich in `timing.eligible_history` nutzt die vorliegenden früheren
Prognosezeilen. Die Abdeckung beider Verfahren kann daher abweichen. Weder ein registrierter
Name noch eine verknüpfte Prognose garantiert eine richtige Identität.

Matches aus tennis-data und ESPN haben keine Aufschlag-Stats. Die ATP-Seite selbst blockt automatisierte Abrufe (Cloudflare) und
wird deshalb nicht genutzt.

Lizenz der Sackmann-Daten: CC BY-NC-SA 4.0 (nur nicht-kommerziell), Daten von Jeff Sackmann.

## Konfiguration

`src/config.py` enthält nur noch, was Backtest und Live-Vorhersage teilen: `data_years_start` (ab hier werden
Matches geladen), `test_year` (Standard-Ende des Backtests) und `live_model` (`gbdt` oder `elo2`).

## Evaluation

Alle Auswertungen laufen über `src/evaluation/`. Messlatte ist der **Markt**: die Pinnacle-Quote ohne
Marge, seit Februar 2026 (tennis-data hat dort keine Pinnacle-Quoten mehr) die Betfair-Exchange-Quote.
Ein Modell, das den Markt nicht verbessert, liefert keinen Wett-Edge, egal wie hoch seine Accuracy ist.

```bash
python -m src.evaluation.backtest --start 2020 --end 2026 --tour atp --models market,rank,elo,elo2,gbdt,stack
python -m src.evaluation.backtest --start 2020 --end 2026 --tour wta --models rank,elo,elo2,gbdt
python -m src.evaluation.backtest --start 2023 --end 2025 --kelly 0.25 --kelly-cap 0.02 --venues pinnacle,bet365_de
```

**Modell-Leiter** (Phase 3, jede Stufe muss die vorige im Walk-forward schlagen):

| Predictor | Datei | Modell |
|---|---|---|
| `elo2` | `src/elo.py` | K im 538-Stil `c/(n+o)^s`, Mix aus Gesamt- und Untergrund-Elo, optional Best-of-5 über die Satz-Wahrscheinlichkeit, pro Tour. Parameter (`ELO2_PARAMS`) nur auf Daten vor 2020 gewählt: `python -m src.elo --tour atp` |
| `gbdt` | `src/models/gbdt.py` | LightGBM auf `features.feature_table` + Elo2 + Feature-Gruppen der Tour (`DEFAULT_GROUPS`, seit der Kombination M2 ATP `activity` + `context` + `speed`, WTA `serve` + `elox` + `activity`, Vorgeschichte ab 2005 wie live, #123). Walk-forward neu gefittet (`--gbdt-refit quarter`/`year`), Early Stopping und Platt-Kalibrierung auf den letzten 12 Monaten vor dem Fenster, danach Refit der Bäume auf allen Daten inklusive dieser 12 Monate (`refit_all`, seit November 2026, Messung im Experiment-Log), Training mit gespiegelten Zeilen, Vorhersage symmetrisiert. Live-Modell: `python -m src.models.gbdt --tour atp` |
| `stack`, `stack_bands` | `src/models/stack.py` | Logistische Regression ohne Intercept auf `logit(p_market)` und die Logits von `elo2` + `gbdt` (`_bands`: Interaktion mit dem Quotenbereich), walk-forward auf out-of-sample-Vorhersagen |

`--warmup 1` (Standard) lässt den Walk-forward ein Jahr vor `--start` beginnen, damit Stack und Blend
von Anfang an Trainingsdaten haben. Live nutzt `predict.MatchPredictor` das Modell aus
`config.live_model` (`gbdt` oder `elo2`) über `predict_proba(match) -> p`. Standard ist
`gbdt`, das beste Einzelmodell im Backtest 2020–2026. Vorher einmal `python -m src.models.gbdt --tour atp`
und `--tour wta` ausführen (schreibt `models/gbdt_<tour>.pkl`).

**Experimente** (`src/evaluation/experiment.py`, #37): Änderungen am Modell werden als gbdt-Variante gegen das
Standardmodell gemessen, nach dem Protokoll in `docs/EXPERIMENTS.md`. Ein Variantenname ist
`gbdt.<gruppe>.<gruppe>:<key>=<wert>` (Zusatz-Features aus `src/feature_groups.py`, die zu den Standardgruppen der
Tour hinzukommen, `plain` ohne sie, siehe „Feature-Gruppen“ unter Features; Einstellungen von `GBDTParams`
oder dem Predictor). Alle gbdt-Modelle eines Laufs teilen sich eine Feature-Tabelle (`SharedTable`), die der Runner
in `data/cache/` ablegt. Auch der Backtest kennt die Varianten und druckt dann `metrics.compare_to_base`.

Gruppen für Pausen und Comeback (#48, `src/activity.py`): `activity` (gespielte Matches in 30/90/365 Tagen, längste
Lücke im letzten Jahr, Tage, Matches und Ergebnis minus Elo2-Erwartung seit der Rückkehr aus einer Pause von mindestens
60 Tagen, letztes angesetztes Match per W/O abgegeben und Tage seitdem, Aufgaben im letzten Jahr, Rating-Unsicherheit
im Glicko-Stil) und `elop` (Elo2 mit Abschlag und K-Bonus nach einer Pause, `elop_prob_a`). W/O zählt nirgends als
Match; `FeatureBuilder.update` meldet es nur an die Gruppen weiter (`GroupState.walkover`). Die Pausen-Parameter von
`elop` (`activity.PAUSE_PARAMS`) sind Startwerte; gewählt wird nur auf Daten vor 2020 mit `python -m src.activity`.

```bash
python -m src.evaluation.experiment --variants gbdt:seed=1 --issue 37 --tour atp
python -m src.evaluation.backtest --start 2021 --end 2024 --tour atp --level all --models market,gbdt,gbdt:num_leaves=31
```

**Kontext-Gruppen** (`src/context.py`, #51, noch nicht gemessen): `gbdt.context` ergänzt Runde (`ROUND_ORDER`, fehlt
bei Kalshi/Polymarket und live ohne Runde: NaN), Turnierkategorie als Ordnungszahl (ITF 1, Challenger 2, Davis Cup 3,
WTA 250/125 4, ATP 250/500 4,5, WTA 500 5, 1000er und Olympia 6, Finals 7, Grand Slam 8; Sackmann trennt ATP 250 und
500 nicht), Preisgeld-Stufe bei ITF (aus `tourney_level` oder `M15 …`) und WTA 125 (ATP-Challenger-Namen tragen keine
Stufe), Feldgröße aus der frühesten Hauptfeld-Runde des Turniers bis zum Match, Matches des Spielers im laufenden
Turnier (davon Qualifikation, beides ohne W/O) und Ergebnis minus Elo2-Erwartung je Kategorie-Topf (Slam, 1000er/Finals,
übrige Haupttour, Challenger, ITF) und im Best-of-5, geteilt durch n + 5. `gbdt.entry` liest Setzung, Entry (Q, LL,
WC, PR/SR), Rang-Punkte und `draw_size` aus den Sackmann-Spalten `winner_seed`, `winner_entry`,
`winner_rank_points`, ihren Gegenstücken für den Verlierer und `draw_size`. Seit #46 hängt
`common.ENTRY_SOURCE_COLUMNS` diese Angaben und die Körpergrößen `winner_ht` und `loser_ht` an das
CSV-Schema an. Die beiden Leser für Sackmann und TennisMyLife (TML) reichen die Rohspalten bereits durch. Ausnahme sind
die Rang-Punkte der WTA bei TML, sie kommen aus tennis-data (#179). Bei der ATP sind die TML-Punkte nicht überall von vor
dem Match (Tour Finals 2026, #183), vor einer Messung von `gbdt.entry` ist das zu klären.
Beim Neuaufbau mit `python -m src.update_data` werden sie mitgeschrieben. Bestehende Dateien ohne
diese Spalten bleiben lesbar. Für die Vorgeschichte ab 2005 gilt das getrennt für
`python -m src.update_data --first-year 2005`. Ein neuer Download aller Dateien ist dafür unnötig.

Nur bei einem bereits zugeordneten TML-Duplikat mit gleichen kanonischen Spielernamen, gleicher
Runde und Ebene ergänzt `build._copy_entry` leere Sackmann-Felder. Bei umgekehrter Reihenfolge werden
die Spielerseiten getauscht. Ein Treffer über den Spielstand reicht dafür nicht. Andere Quellen bleiben
in diesen Spalten leer, bis auf die Rang-Punkte aus tennis-data. Ein leeres Setzungs- oder Entry-Feld kann auch reguläre Teilnahme bedeuten.
`enforce_schema` liest Entry als Text und numerische Felder ohne Ersatzwert (fehlend als NaN).
`MODEL_COLUMNS` behält die Spalten in Sieger-/Verlierer-Sicht. Erst `ContextState.entry_values`
ordnet die Werte anhand des Labels A und B zu. Die Körpergröße bleibt eine Rohspalte.
`entry` ist weiterhin eine optionale Gruppe außerhalb beider Standardmodelle.
Turnier-Zuordnung über `tourney_id`: Live-Zeilen müssen dieselbe Kennung tragen wie die Matchdaten, sonst zählen die
Matches im laufenden Turnier nicht. Live sucht `MatchPredictor.tourney_for` die Austragung samt `tourney_id` (siehe
„Live-Pfad der Kombination M2“).

**Matchup-Gruppen** (`src/matchup.py`, #54, noch nicht gemessen): drei Teilgruppen, einzeln wählbar, `matchup` steht
für alle drei (`gbdt.matchup`).

- `speed`: Court-Speed je Turnier und Untergrund aus den letzten 300 Aufschlag-Beobachtungen dort vor dem Matchtag
  (andere Matches desselben Tages zählen nicht, auch nicht für den Tour-Schnitt: ihre Reihenfolge innerhalb des Tages
  ist unbekannt), als Rest gegen
  Aufschläger, Rückschläger und gleitenden Tour-Schnitt (`court_ace`, `court_spw`, `court_n`, für A und B gleich),
  dazu die Aufschlagabhängigkeit des Spielers (`ace_dep`, `serve_dep`) und das Produkt (`court_ace_x`, `court_spw_x`).
  Aufschlagpunkte statt gehaltener Aufschlagspiele, weil `w_SvGms` nicht in `MODEL_COLUMNS` steht. Auf ATP-Haupttour
  2015–2024 liegen Monte Carlo, Barcelona und Rom am langsamsten, Stuttgart, Halle und Antalya (Rasen) am schnellsten.
- `lefty`: Ergebnis minus Elo2-Erwartung gegen Linkshänder (`lefty_res`, geschrumpft mit n + 10, `lefty_n`) und gegen
  die Hand des heutigen Gegners (`hand_res`, NaN bei unbekannter Hand).
- `venue`: Ergebnis minus Elo2-Erwartung bei diesem Turnier in früheren Austragungen (`tourney_res`, `tourney_n`;
  Matches derselben Austragung, also weniger als 20 Tage zurück, zählen nicht), Indoor-Bilanz (`indoor_res`) und die
  Bilanz unter der heutigen Bedingung (`cond_res`).

Turniere ordnet `matchup.tourney_key` über den Namen zu, nicht über die `tourney_id`: 'Cincinnati Masters' und
'ATP Cincinnati' werden zu `cincinnati`. Der Schlüssel entsteht allein aus der Zeile; `build._tourney_lookup` braucht
alle Zeilen vorab und wäre ein Blick nach vorn. Grenze: 'Canada Masters' (Sackmann) und 'ATP Montreal' (Kalshi)
bekommen verschiedene Schlüssel. Leakage-Tests in `tests/test_matchup.py`.

Live (`src/predict.py`) sind die Matchup-Gruppen seit der Kombination M2 (#68) verfügbar: `_build_history` gibt an
`features.update` Hände, Turnier, `tourney_ioc`, `court`, die Stat-Spalten und `elo2_prob_a` vor dem Match weiter, und
`_gbdt_proba` setzt die Austragung aus `tourney_for` (siehe „Live-Pfad der Kombination M2“). Live-Wert und
Tabellenwert vergleicht `test_live_row_like_gbdt_table_same_edition` über `MatchPredictor`.

**Speicher des Walk-forward** (#80): Ein ATP-Walk-forward 2025–2026 mit jährlichem Refit brauchte bis zu 6,5 GB
privaten Speicher und lagerte neben Browser und Claude-App aus. Seit #80 sind es 2,5 GB (gemessen mit `memprofile`, siehe
unten), die Vorhersagen sind bitgleich.
Was sich geändert hat:

- `prepare_matches`, `feature_table`/`gbdt_table` und `elo2_features` lesen die Matches als Spalten-Arrays
  (`data_loader.records`, nur die gebrauchten Spalten) statt mit `to_dict('records')` über alle Spalten. Die Listen
  aus Dicts kosteten allein beim Bau der Feature-Tabelle rund 4,8 GB.
- `gbdt_table` schreibt alle Features in ein vorab angelegtes Array (`gbdt.DTYPE`, ein Block), `GBDTPredictor` nimmt es
  als Sicht und wählt Trainings- und Vorhersagezeilen über Positionen statt über `.loc`-Kopien. `GBDTModel` baut die
  gespiegelte Trainingsmenge direkt in ein Array (`swap_plan`/`swap_into`) statt `concat(X, swap(X))` und gibt das
  erste Modell samt gebinnter Daten vor dem Refit frei.
- `prepare_matches(df, columns=MODEL_COLUMNS)` (Backtest, Runner, Live-Training) kopiert nur die Rohspalten, die
  Features und Backtest-Ausgabe lesen, und lässt Rohquoten und Elo-Zwischenspalten am Ende fallen (101 → 57 Spalten).
  Wer weitere Rohspalten braucht, ergänzt `predictors.MODEL_COLUMNS` (die Aufschlag-Statistiken für #47 stehen dort).
- `walk_forward` kopiert `matches` nicht mehr (flache Kopie).
- Backtest-CLI und Runner laden je Tour über `backtest.load_prepared` (laden, beim Runner maskieren, `prepare_matches`)
  und rechnen mit `run_prepared` bzw. `run_tour_prepared`. Der Rohframe lebt nur in `load_prepared` und ist vor dem
  Walk-forward frei, wie in `memprofile`. Vorher hielt `backtest.main` den Rohframe und `experiment.main` beide Touren
  plus die Kopie der Tour den ganzen Lauf über fest; ein `del df` in `run`/`run_tour` gab nichts frei, weil der
  Aufrufer ihn noch hielt. Das waren (ATP, Daten 2015–2024, `memory_usage(deep=True)`, 12.12.2026) rund 160 MB im
  Backtest und 470 MB im Runner zusätzlich zum gemessenen Peak. `tests/test_memory.py` prüft, dass zu Beginn des
  Walk-forward kein Rohframe mehr lebt. `run(df, …)` und `run_tour(df, …)` auf Rohdaten bleiben für Tests und
  `timing.py`, dort hält der Aufrufer den Rohframe.

`gbdt.DTYPE` bleibt float64. float32 spart nur noch rund 0,35 GB, ändert aber das Binning von LightGBM und damit die
Bäume (auf den Test-Matches bis 0,04 in p); ein Wechsel wäre ein Experiment nach `docs/EXPERIMENTS.md`. Für float32 liegen
Wahrscheinlichkeits-Spalten auf einem Raster, damit die Spiegelung exakt bleibt (`gbdt.on_grid`).

Je Schritt (ATP, 352.468 Matches, Spitzenspeicher privat, 11.12.2026):

| Schritt | vor #80 Peak | CPU | nach #80 Peak | CPU |
|---|---:|---:|---:|---:|
| Laden (`load_matches`, ganze CSV) | 1,8 GB | 5 s | 1,8 GB | 4 s |
| `prepare_matches` | 2,6 GB | 93 s | 1,4 GB | 24 s |
| Feature-Tabelle (`gbdt_table`) | 6,0 GB | 259 s | 1,4 GB | 153 s |
| ein gbdt-Fit (Historie bis 2023) | 5,9 GB | 920 s | 2,2 GB | 898 s |
| restlicher Walk-forward (zwei Fits, 36 Fenster) | 6,5 GB | 2.308 s | 2,5 GB | 2.186 s |

**Laden** (#113, 22.12.2026): `load_matches` liest die CSV in Blöcken zu 50.000 Zeilen und behält je Block nur Zeitraum
und Tour. Vorher lag die ganze Datei mit beiden Touren im Speicher. Spitze des Prozesses beim Laden, davon rund 550 MB
für die Bibliotheken:

| Aufruf | vorher | nachher |
|---|---:|---:|
| `load_matches`, ATP ab 2015 | 1.803 MB | 901 MB |
| `load_matches`, WTA ab 2015 | 1.808 MB | 895 MB |
| `history.load_long`, ATP ab 2005 (Standardmodell) | 2.791 MB | 1.617 MB |
| `history.load_long`, WTA ab 2005 (Standardmodell) | 2.767 MB | 1.474 MB |

Jeder Block rät seine Spaltentypen selbst. `match_num` ist deshalb je nach Block int oder float, und `match_id` ist ein
Hash über diese Texte. `_read_rows` stellt am Ende den Typ her, den die ganze Datei ergäbe, und liest am Stück, wenn sich
der Typ nicht eindeutig bestimmen lässt. Frames, Typen, Reihenfolge und `match_id` sind mit dem Stand davor identisch.
Ungenutzte Spalten auszulassen lohnt sich nicht: Das Modell braucht 53 der 56
Spalten, die übrigen drei machen 8 von 200 MB im ATP-Frame aus.

```bash
python -m src.evaluation.memprofile --tour atp --start 2025 --end 2026 --refit year          # Schritte
python -m src.evaluation.memprofile --tour atp --start 2025 --end 2026 --refit year --full \
    --save data/bench/neu.parquet                                                           # plus ganzer Lauf
python -m src.evaluation.memprofile --compare data/bench/alt.parquet data/bench/neu.parquet # Vorhersagen vergleichen
```

**Diagnose** (`src/evaluation/diagnose.py`, #39): Wo sitzt der Gap zum Markt? Liest eine Vorhersage-Datei des
Backtests und schreibt `data/eval/diagnose.md`: Gap und Anteil am Gap je Schnitt (Uneinigkeit zwischen Modell und
Markt, Pause, Aktivität und Karriere-Matches aus `data/matches.csv`, Runde, Turnierstufe, Untergrund, Favoriten-Band,
Jahr, Marktquelle), Platt-Steigung je Tour und Level und die 50 Matches mit dem größten Verlust gegen den Markt mit
Daten-Flags. `--compare` zeigt dieselben Schnitte als Differenz zu einer zweiten Datei.

```bash
python -m src.evaluation.diagnose --predictions data/eval/predictions.parquet --model gbdt
python -m src.evaluation.diagnose --predictions neu.parquet --compare alt.parquet
```

**Stand:** Jede Stufe schlägt die vorige, aber kein Modell und kein Stack senkt den Log Loss des Markts signifikant,
Go/No-Go überall **NO-GO**. Zahlen je Jahr und Level, Rauschgrenze und Befehl: [`BASELINE.md`](BASELINE.md).

| Datei | Inhalt |
|---|---|
| `predictors.py` | Pro Match `p` = P(Spieler A gewinnt). A ist per Hash der `match_id` (fester Seed) Sieger oder Verlierer, Quoten werden mitgedreht. Predictor: `market` (ohne Marge: Pinnacle → Betfair Exchange → Ø-Quote, Quelle in `market_source`), `rank` (logistisch auf log-Rang-Differenz), `elo` (bestehendes Elo), `elo2`, `gbdt`, `blend` (logistische Regression auf `logit(p_market)` + `logit(p_model)`), `stack` (siehe oben) |
| `backtest.py` | Walk-forward (Standard monatlich, `--freq week/quarter/year`). Ein Predictor sieht beim Fit nur Matches mit Datum < Testfenster (Assert im Code). Ergebnis: `data/eval/predictions.parquet` |
| `memprofile.py` | Spitzenspeicher und CPU-Zeit je Schritt des Walk-forward (#80), Vergleich zweier Vorhersage-Dateien |
| `noise.py` | Streuung des Log Loss über Seeds aus einer gemeinsamen Feature-Tabelle, nach jedem Seed gespeichert (#84, Quelle der Tabelle „Rauschgrenze“ in `BASELINE.md`) |
| `metrics.py` | Log Loss (Hauptmetrik), Brier, Accuracy, ECE, Kalibrierungstabelle, gepaarter Bootstrap und Diebold-Mariano-Test auf Log-Loss-Differenzen gegen den Markt, als Standard mit Clustern (Block-Bootstrap, cluster-robuster DM, #85) |
| `block_ci.py` | Naives KI gegen Block-KI auf gespeicherten Vorhersagen (Quelle der Tabelle „Block-KI (#85)“ in `BASELINE.md`) |
| `venues.py` | Venue-Profile: Preisquelle, Steuer/Gebühr, RET-Regel, max. Einsatz |
| `betting.py` | `simulate(predictions, strategy, venue, staking)`: Strategien und Staking als Parameter-Objekte |

**Metriken** werden immer auf derselben Stichprobe verglichen: Matches mit scharfem Marktpreis
(Pinnacle oder Betfair Exchange), ohne W/O und mit einer Vorhersage von jedem angeforderten Modell.
Modelle, die nur einen Teil der Matches vorhersagen, bekommen eine eigene Teilstichprobe, damit die
Hauptstichprobe nicht schrumpft.

**Konfidenzintervalle** (#85): Matches derselben Turnierwoche sind nicht unabhängig (ein Spieler, den das Modell
falsch einschätzt, verliert in mehreren Runden). `paired_bootstrap(..., groups=)` zieht deshalb ganze Cluster mit
Zurücklegen, der Mittelwert einer Ziehung ist Summe der Differenzen durch Zahl der Matches. `diebold_mariano(...,
groups=)` rechnet die Varianz des Mittels aus den Clustersummen der Residuen (G/(G−1) · Σ_g e_g² / n²; mit einem Match
je Cluster ist das die alte Formel). Die Cluster liefert `metrics.cluster_keys`:

| `cluster` | Cluster |
|---|---|
| `tourney_week` (Standard) | Tour × Turniername × Kalenderwoche des Matchdatums (Montag). Ein Grand Slam mit echten Matchdaten sind zwei Cluster, ITF-Turniere gleichen Namens in aufeinanderfolgenden Wochen bleiben getrennt |
| `player_week` (Vergleich) | Zusammenhangskomponenten: Matches hängen zusammen, wenn sie in derselben Woche einen Spieler teilen |
| `None` / `none` | jedes Match einzeln (naiv, wie vor #85) |

Fehlt ein Schlüssel (Turniername, Datum, Spieler), ist das Match ein eigener Cluster. Bei weniger als zwei Clustern
sind KI und p-Werte NaN, Go/No-Go ist dann NO-GO. `significance_vs_market`, `segment_table` und `compare_to_base`
nehmen `cluster=` (Standard `tourney_week`) und geben `n_clusters` aus, Backtest und Experiment-Runner haben
`--cluster`. Gleicher Seed, gleiches Ergebnis. Der Wett-Bootstrap (`betting.bootstrap_yield`, #24), der Timing-Backtest
und `odds/report.py` ziehen weiter einzelne Matches bzw. Wetten. Gemessene Verbreiterung: `BASELINE.md`, „Block-KI
(#85)“.

**Venues** (Steuer und Gebühr stecken in der Netto-Quote, mit der auch EV und Kelly rechnen):

| Profil | Preis | Kosten | RET (Annahme) |
|---|---|---|---|
| `pinnacle` | `PSW/PSL` | keine | gewertet |
| `bet365_de` | `B365W/B365L` | 5,3 % Wettsteuer auf den Einsatz | gewertet |
| `avg_de` | `AvgW/AvgL` | 5,3 % Wettsteuer auf den Einsatz | gewertet |
| `betfair` | `BFEW/BFEL` (Betfair Exchange, ab August 2025) | 5 % Kommission auf den Nettogewinn | gewertet |
| `betfair_proxy` (Proxy) | faire Pinnacle-Wahrscheinlichkeit | 5 % Kommission auf den Nettogewinn | gewertet |
| `kalshi` (Proxy) | faire Pinnacle-Wahrscheinlichkeit | Fee pro Kontrakt = ceil_to_cent(0,07 · p · (1−p)) | gewertet |
| `polymarket` (Proxy) | faire Pinnacle-Wahrscheinlichkeit + Spread (Standard 2 Punkte) | Taker-Gebühr Rate · p · (1−p) je Anteil, zusätzlich zum Preis (Rate je Markt: keine / 0,03 / 0,05 nach Datum) | gewertet |

W/O ist immer void. Alle Werte sind per `Venue.with_(...)` änderbar (z. B. `ret_rule='void'`,
`max_stake=50`). Die RET-Regeln unterscheiden sich je Anbieter und müssen vor echtem Einsatz in den
AGB geprüft werden. Für Kalshi und Polymarket (und Betfair vor August 2025) gibt es historisch keine
echten Preise. Ihr Preis ist ein Proxy aus Pinnacle, deshalb sind sie im Output als „Proxy“ markiert. Die
tennis-data-Quoten sind Schlussquoten, was den erreichbaren Preis überschätzt. CLV ist im Output
vorgesehen, bleibt aber leer, bis es Quoten-Snapshots mit Zeitstempel gibt.

**Strategien** (`betting.py`, Strategien als Parameter-Objekte):

| Strategie | Regel |
|---|---|
| `Favorite(model, min_odds=1.30)` | Auf den Favoriten des Modells ab Mindestquote |
| `Value(model, min_ev=0.0)` | Seite mit höherem EV = p · Netto-Quote − 1, wenn > Schwelle |
| `ConfidenceBand(model, 0.65, 0.80)` | Favorit, wenn sein p im Band liegt |
| `BetterRank()` | Immer auf den besser platzierten Spieler |
| `Value('market', 0.02)` | „Sharp vs. Rest“: faire Pinnacle-Wahrscheinlichkeit gegen den Preis der Venue |

Staking: `Flat(10)` oder `Kelly(fraction=0.25, cap=0.02)` (fraktionales Kelly auf die aktuelle
Bankroll, gedeckelt). Kennzahlen: Anzahl Wetten (und voids), Trefferquote, Ø-Quote, Yield mit
**Bootstrap-95-%-KI**, ROI auf die Bankroll, Max Drawdown.

**Go/No-Go:** Ein Modell darf erst dann live Wetten auslösen, wenn sein Stack (oder Blend) mit dem
Markt den Log Loss des Markts allein **signifikant senkt** (obere KI-Grenze der Log-Loss-Differenz < 0,
Bootstrap-p und Diebold-Mariano-p < 0,05, beide seit #85 über Cluster Turnier × Woche). Die CLI gibt das Urteil pro Modell aus und bei einem GO die
Segmente (Quotenbereich, Turnierstufe, Untergrund). Ein Yield ohne KI oder auf wenigen hundert
Wetten ist kein Beleg.

### Ortswechsel nach Halbfinale und Finale (#135)

`src/evaluation/travel.py` untersucht das erste gespielte Match in einem anderen Turnier nach
einer Halbfinalniederlage, einer Finalniederlage oder einem Titel. Die Vorgeschichte ab 2015
umfasst alle Level. Nur das unmittelbar vorige gespielte Match zählt. W/O werden übersprungen.
Die Einteilung beruht auf beiden Spielplänen vor dem Match, getrennt nach Tour. Treffen zwei
Rückkehrer aus späten Runden aufeinander, entfällt das Match. Ein weiterer Vergleich umfasst
frühere Niederlagen von R128 bis QF, wenn genau eine Seite so ausgeschieden ist und die andere
keinen der drei späten Turnierabschlüsse hatte.

- `strict` verlangt für das aktuelle Match und für den letzten Einsatz beider Spieler einen
  eigenen, chronologisch unveränderten Tag ungleich Turnierstart. `archive` lässt am Turnierstart
  zusätzlich einen Nachweis aus den lokalen tennis-data-Tabellen von 2020 bis 2024 zu.
  Tour, Tag, Ort und das ungeordnete Paar aus Nachnamen und Initialen müssen stimmen. Mehrdeutige
  Paarungen werden auf beiden Seiten des Abgleichs verworfen. Die Siegerreihenfolge ist unerheblich.
- `short` bedeutet ein bis drei Kalendertage, `4_7` vier bis sieben. Ein Ortswechsel setzt zwei
  verschiedene bekannte Orte voraus. Für die Länder zählt der IOC-Code des Turniers. Die optionale
  Bibliothek [geonamescache 3.0.2](https://pypi.org/project/geonamescache/3.0.2/) stellt die
  Ortsdaten von [GeoNames](https://www.geonames.org/export/) lokal bereit. Verwendet werden Orte
  ab 5.000 Einwohnern, mit eindeutigem Hauptnamen oder ersatzweise eindeutigem Alternativnamen im
  Land. [Queen’s Club](https://www.lta.org.uk/fan-zone/international/hsbc-championships/) zählt
  zu London. Die Großkreisentfernung zwischen den Ortszentren beschreibt weder die tatsächliche
  Reiseroute noch die Erholungszeit. Unbekannte Entfernungen bleiben im Vergleich der Orte enthalten.

```bash
python -m pip install geonamescache==3.0.2
python -m src.evaluation.travel
```

Mit `--csv <neuer Pfad>` werden ausschließlich aggregierte Werte geschrieben. In der
[Ergebnistabelle](experiments/travel-135.csv) sind `delta`, `lo` und `hi` Anteile.
Ist `comparison` belegt, bedeutet `delta` die Differenz zwischen `group` und `comparison`.
Die Turnierwochen werden für beide Gruppen gemeinsam gezogen.

### Reise und Erholung in Stunden (#137)

`src/evaluation/travel_load.py` verwendet den Ortswechsel aus #135 mit Archivnachweis für
2015–2024. Untersucht wird das erste Match in einer anderen Stadt nach Halbfinalniederlage,
Finalniederlage oder Titel. `short` umfasst ein bis drei, `week` ein bis sieben Kalendertage.
Vor der Messung müssen die lokalen tennis-data-Tabellen beider Touren und die optionale
GeoNames-Bibliothek aus #135 vorhanden sein.

```bash
python -m src.sources.match_times
python -m src.evaluation.travel_load
python -m src.evaluation.travel_load --verified data/verified_utc.csv
```

Der erste Befehl lädt einmalig die [ESPN-Spielpläne](https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard?dates=20240714)
in Quartalen nach `data/raw/match_times/`. Vorhandene Dateien bleiben unverändert. Gespeichert
werden Zeitangaben, Kennzeichen, ID und alphabetisch sortierte Namen aus den Einzeln.
Der zweite Befehl rechnet mit diesen Zeiten. Der dritte ist ein unabhängiger, optionaler Lauf
für extern bestätigte Uhrzeiten. Beide Auswertungen akzeptieren `--csv <neuer Pfad>` für Aggregate.

- **Näherung** (`estimated`). Der Abstand ist die Differenz der ESPN-Startzeiten in UTC abzüglich
  der gemeldeten Dauer der vorigen Partie. Bedingung sind `timeValid`, vollständige Namen nach
  Normalisierung und eine eindeutige Paarung je Tour im möglichen UTC-Fenster des lokalen Tages
  (UTC+14 bis UTC−12). Bis einschließlich 30.06.2018 entfallen die auffälligen Uhrzeiten
  04:00 und 05:00 UTC. Fehlt bei der vorigen Partie die Dauer oder die ausdrückliche Angabe
  `wasSuspended=false`, entfällt der Abstand. Das Archiv kann geplante Startzeiten enthalten,
  Unterbrechungen können fehlen. Die Endzeit eines Turniers wäre als Matchende ungeeignet.
- **Bestätigte Zeiten** (`verified`). Die lokale CSV braucht `tour,match_id,start_utc,end_utc`,
  mit der ID aus `prepare_matches` und ISO-Zeiten mit UTC-Offset. Für die aktuelle Partie reicht
  der Start. Für die vorige ist ein bestätigtes Ende nötig. Minuten werden nur für die Intensität
  verwendet. Diese Auswertung füllt keine Lücken aus dem ESPN-Archiv. In beiden Läufen bleiben
  negative Abstände unbekannt. Das Zeitfenster enthält auch die Reise und sagt nichts über Schlaf aus.

Für die Vorbelastung zählen die Punkte beider Spieler ohne Asse und Doppelfehler im letzten
gespielten Match. Fehlende Statistiken bleiben unbekannt. Für die Personalisierung werden bis
zu 80 frühere Abweichungen Sieg minus faire Marktprognose auf der Haupttour mit scharfem Preis
verwendet, auch innerhalb eines Turniers. Voraussetzung sind beobachtete Belastung und Pause im
Fenster von ein bis sieben Tagen. Ab 160 Punkten und bei höchstens 48 Stunden Abstand gilt die
Last als hoch. Die Ridge-Steigung `T` für hohe gegenüber sonstiger Last hat einen freien
Achsenabschnitt und Strafe 12. Fehlt eine der Gruppen, gilt `T = 0`. Ergebnisse werden erst
am nächsten Spieltag in die Historie aufgenommen.

Der Marktlogit bleibt als fester Ausgangswert erhalten. Pro Tour und Quartal lernt eine
logistische Regression mit L2-Strafe 12 nur aus früheren vollständigen Ortswechseln inklusive
früherer Niederlagen. Die Korrekturen bauen aufeinander auf.

1. `additive` verwendet Konstante, Distanz `D = ln(1 + km/1000)`, Erholungsdruck
   `R = 2^(−Stunden/36)` und Intensität `I = √(Minuten/120 × Punkte/150)`.
2. `joint` ergänzt die gemeinsame Last `B = D × R × I`.
3. `full` ergänzt die individuelle Reaktion `B × T / 0,05`.

Die [Ergebnistabelle](experiments/travel-load-137.csv) zählt alle passenden Ortswechsel
(`eligible`), davon Fälle mit Abstand (`timed`), zusätzlich Intensität (`with_intensity`) und
zusätzlich Entfernung (`complete`). `after_mask` zählt davon Fälle mit weiterhin verfügbarer
Statistik des vorigen Matches unter den Masken aus #127. Das ist eine Abdeckungsprüfung ohne
erneuten Fit. `personal_support` zählt Fälle mit beiden Belastungsgruppen in der Historie.
Bei `full-*` sind die verglichenen Werte Log Loss, bei `rare_won-market` Sieganteil und
mittlere Marktprognose für mindestens 1.000 km, höchstens 48 Stunden und mindestens 160 Punkte.

### Wechsel binnen 48 Stunden (#139)

`python -m src.evaluation.switch48` verwendet dieselben lokalen Dateien, Tagesnachweise
und geschätzten UTC-Abstände wie #137. Gezählt wird jede Seite eines Haupttour-Einzels
mit scharfem Preis nach der unmittelbar vorigen gespielten Partie aller Level. W/O zählt
nicht. Auch am selben Tag muss der geschätzte vorige Schluss vor oder genau auf dem neuen
Beginn liegen. Eine fehlende Uhrzeit sperrt den Abstand. Es gibt keine Bedingung an Runde,
Sieg, Punktzahl, Distanz, ersten Turniereinsatz oder die Historie der Gegenseite.

`any_change` ist die Vereinigung von Turnierwechsel (verschiedene bekannte Turnier-IDs)
und Ortswechsel (verschiedene bekannte Ortsnamen nach #135) bei 0 bis einschließlich 48
Stunden. `both_changes` ist der Schnitt, `same_city` ein Turnierwechsel am gleichen
bekannten Ort. `one_observed` schließt Matches mit zwei erkannten Wechslern aus.
`longer` umfasst Wechsel bei mehr als 48 bis einschließlich 96 Stunden, `stayed` höchstens
48 Stunden im selben Turnier und Ort.

In den [Aggregaten](experiments/switch-139.csv) zählt `n` Spielerseiten, `matches` Partien
und `bilateral` Partien mit zwei betroffenen Seiten. Deren Abweichungen heben sich auf.
`changes` zählt alle erkannten Wechsel unabhängig vom zeitlichen Abstand, `missing_hours`
davon die Fälle ohne zulässigen Abstand. Fehlende Angaben zu einer Seite erlauben keinen
Schluss auf ihre tatsächliche Pause. `delta` ist die Siegquote abzüglich der mittleren
fairen Marktprognose, bei Vergleichen die Differenz dieser Abweichungen (erste Gruppe
minus zweite Gruppe). Für beide Gruppen werden dieselben Turnierwochen gezogen.

### Sechs Jahre vor dem Holdout (#141)

`python -m src.evaluation.switch48 --six-years` beschreibt dieselben Gruppen wie #139
für die sechs Kalenderjahre bis zum Ende von Dev. Der Lauf nutzt ab 2015 die Vorgeschichte
für die Ermittlung des letzten gespielten Einzels. Er trainiert kein Modell. Das zusätzliche
historische Fenster dient ausschließlich der Beschreibung und ändert weder Dev noch Holdout.
In den [Aggregaten](experiments/switch-141.csv) kennzeichnet `period` das Gesamtfenster
2019–2024, seine beiden Hälften oder das ursprüngliche Kontrollfenster 2021–2024.
`late-early` vergleicht die Marktfehler bei kurzfristigem Wechsel in den letzten drei Jahren
mit den ersten drei Jahren. Positive Werte bedeuten ein besseres Abschneiden relativ zum
Markt im späteren Zeitraum. Die Marktfehler messen keine körperliche Belastung.

## Prediction-Market-Historie (`src/odds/`)

Historische Preise abgerechneter Tennis-Match-Märkte von Polymarket (Gamma-API, CLOB `prices-history`) und Kalshi
(Milestones, Candlesticks), Grundlage für den Timing-Backtest (#64) und Ergebnisquelle für `data/matches.csv`.

```bash
python -m src.odds.history                          # beide Venues nachladen, nur neue Märkte (erster Lauf ~1-2 h)
python -m src.odds.history --levels main,challenger # Kalshi ohne ITF (geteilte IP)
python -m src.odds.rounds                           # ITF-Runden aus den Regeltexten von Kalshi (einmalig, #160)
python -m src.odds.report                           # Log Loss / Kalibrierung der PM-Closing-Preise
```

Ablage (unter `data/`, nicht im Repo):
- `data/odds/history/{polymarket,kalshi}.parquet`: pro Match Eröffnung, Closing (letzter Preis vor der geplanten
  Startzeit), Preise bei −24 h/−6 h/−1 h, Volumen und Sieger aus der Markt-Auflösung
- `data/odds/snapshots/YYYY-MM-DD.parquet`: Snapshots des Collectors bis zum 27.11.2026 (`src/odds/schema.py`, laden
  mit `load_snapshots(start, end)`). Neue entstehen in `main` nicht mehr.

**Collector eingefroren (#94):** Der Collector für Live-Snapshots (`odds/collect.py`: Polymarket mit Orderbuch, Kalshi,
The Odds API mit Pinnacle/Betfair, Tipico/bwin über Playwright), die Live-Abfragen in `polymarket.py`/`kalshi.py` und
die Startskripte für die Aufgabenplanung (`scripts/windows/`) sind aus `main` gelöscht. Der letzte Stand mit Doku
liegt auf dem Tag [`betting-frozen`](https://github.com/DanielD0304/tennis_transformer/tree/betting-frozen). Wieder in Betrieb erst nach einem GO im Backtest (Entscheidungen in [`ROADMAP.md`](ROADMAP.md)).

## Timing-Backtest (`src/evaluation/timing.py`)

Frage: Lohnt sich ein früher Einstieg bei Polymarket oder Kalshi, wenn das eigene Modell vom Preis abweicht?
Frühe Preise sind ungenauer als das Closing (Log Loss je Zeitpunkt: [`BASELINE.md`](BASELINE.md#timing-backtest-log-loss-der-marktpreise)).

```bash
python -m src.odds.history --levels main,challenger,itf             # Historie inkl. Preise bei -24 h/-6 h/-1 h
python -m src.update_data                                           # Märkte als Ergebnisquelle einbinden
python -m src.evaluation.timing                                     # alle Venues, Level, Zeitpunkte, elo2+gbdt
python -m src.evaluation.timing --models elo2 --venues kalshi --levels challenger --pm-spread 0.03
```

- Zeitpunkte: Eröffnung, −24 h, −6 h, −1 h, Closing. Es zählt jeweils der letzte Preis ≤ t vor der geplanten
  Startzeit, nie ein späterer (`odds/history.price_at`).
- Erreichbarer Preis: Kalshi kauft zum Ask aus den Stunden-Candles (B über 1 − Bid von A), dazu kommt die
  Kalshi-Gebühr. Polymarket kauft zum Preis + halben Spread (`--pm-spread`, Standard 2 %), dazu die Taker-Gebühr mit
  der Rate des Spieldatums (keine bis 30.03.2026, 0,03 bis 10.07.2026, danach 0,05, siehe `venues.POLYMARKET_FEE_SINCE`
  und den Abschnitt zur Gebühr im Paper-Trading auf dem Tag `betting-frozen`). `--pm-fee` setzt eine Rate für alle Märkte, 0 = ohne. Die „Eröffnung“
  ist bei Polymarket der erste echte Kurs: Der erste Punkt ist
  meist der Mittelpreis 0,5 eines leeren Orderbuchs. Preise von genau 0,5 gelten dort als Platzhalter.
- Liquidität: Kalshi verlangt mindestens `--min-volume-kalshi` Kontrakte, die bis t gehandelt wurden.
  Polymarket kennt historisch nur das Gesamtvolumen. Dieser Filter ist deshalb ein Blick in die Zukunft
  und standardmäßig aus.
- p aus `elo2`/`gbdt` walk-forward (Fits nur auf Matches vor dem Testmonat, Leakage-Asserts) sowie
  `blend_<modell>`: eine logistische Regression aus Preis zum Zeitpunkt t und Modell, pro Quartal nur auf
  früheren Quartalen gefittet. Sie prüft, ob das Modell dem frühen Preis etwas hinzufügt.
- Wette, wenn p × Netto-Quote − 1 > Schwelle. Die Schwelle kommt pro Quartal aus den Quartalen davor.
- Ausgabe pro Venue × Level × Zeitpunkt × Modell: Wetten, Yield mit Bootstrap-KI, CLV gegen das Closing
  der Venue (und gegen Pinnacle/Betfair, wo vorhanden) sowie der Log Loss von p gegen den Preis zum
  Zeitpunkt t. GO gilt nur, wenn alle Bedingungen erfüllt sind: Holm-korrigiertes p < 0,05,
  KI-Untergrenze > 0 und CLV > 0. Außerdem muss der Gewinn über die Zeit tragen: In mindestens zwei Quartalen
  (je ≥ 30 Wetten) liegt die KI-Untergrenze einzeln über 0, und kein Quartal hat mehr als 60 % der Wetten.
  Die Polymarket-Eröffnung gilt als nicht handelbar und zählt nicht zum Mehrfachtest: Ohne Orderbuch-Tiefe ist ihr
  Gewinn ein Artefakt, bei Kalshi mit echtem Ask verliert dieselbe Strategie.
- **Ergebnis (30.10.2026): kein GO**, siehe [nächster Abschnitt](#ergebnis-des-timing-backtests-stand-30102026).
- Ablage: `data/eval/timing.{parquet,md}` und `timing_bets.parquet`. Dazu `timing_blend.json`
  (Blend-Gewichte für das Paper-Trading).

## Ergebnis des Timing-Backtests (Stand 30.10.2026)

Kurzfassung der früheren `docs/ERGEBNISSE_PHASE45.md` (bis #95, volle Fassung mit allen 120 Segmenten in der
Git-Historie: `git show betting-frozen:docs/ERGEBNISSE_PHASE45.md`). Lauf vom 30.10.2026, Daten bis 29.10., Walk-forward
01/2024 bis 10/2026, Flat-Einsatz, Polymarket-Spread 2 %, Kalshi zum Ask mit Gebühr ab 100 gehandelten Kontrakten.
Log Loss der Preise und Modelle: [`BASELINE.md`](BASELINE.md#timing-backtest-log-loss-der-marktpreise).

**Kein GO.** Von 120 Einzel-Segmenten (Venue × Level × Zeitpunkt × Modell) sind 91 NO-GO, 6 Kandidaten, 11 haben zu
wenig Wetten und 12 sind nicht handelbar (Polymarket-Eröffnung). Kalshi (vollständig, 63.431 Märkte von 02/2025 bis
10/2026, inklusive ITF) ist überall NO-GO, ab −6 h liegen gbdt und elo2 auf allen Leveln zwischen −6,5 und −28 %.
Die Haupttour ist überall NO-GO. Die sechs Kandidaten, alle Polymarket:

| Segment | Modell | Wetten | Yield [95-%-KI] | Warum kein GO |
|---|---|---:|---|---|
| ITF −6 h | `blend_gbdt` | 1.696 | +18,9 % | 99 % der Wetten in einem Quartal, dünne Märkte (unten) |
| ITF −1 h | `blend_gbdt` | 1.921 | +21,4 % [+15,2, +27,8] | 97 % im Oktober 2026; mit liquidem Kalshi-Gegenstück −4,9 % (491 Wetten) |
| ITF Closing | `blend_gbdt` | 1.386 | +10,0 % | 100 % in einem Quartal, CLV −2,7 % |
| Challenger −24 h | `blend_gbdt` | 298 | +13,8 % [−0,9, +28,4] | nur eines von drei Quartalen einzeln bestätigt |
| Challenger −24 h | `elo2` | 1.406 | +6,1 % [−2,1, +14,5] | kein Quartal bestätigt, verschwindet bei 4 % Spread |
| Challenger −24 h | `blend_elo2` | 99 | +31,5 % | ein Quartal, wenige Wetten |

**Artefakt 1, das GO vom 27.10.:** Polymarket ITF −1 h, `blend_gbdt`, +23,8 % [+17,1, +31,0] auf 1.669 Wetten, CLV
nur +2,0 %. 1.618 Wetten lagen im Oktober 2026, PM-ITF-Märkte tragen erst ab August eine Tour. Zur selben Zeit brach
die Preisqualität ein (Preise −1 h von genau 0,5: 1 bis 2 % von Mai bis Juli, 24 % im September). Aufgeteilt nach dem
Kalshi-Gegenstück desselben Matches:

| Kalshi-Gegenstück | Wetten | Yield | Trefferquote | CLV |
|---|---:|---:|---:|---:|
| ≥ 100 Kontrakte bis −1 h | 406 | −1,8 % | 50 % | −1,9 % |
| < 100 Kontrakte | 639 | +9,6 % | 54 % | −0,4 % |
| keines | 624 | +55,0 % | 72 % | +6,9 % |

Ohne Kalshi-Gegenstück ist der PM-Preis −1 h fast ein Münzwurf (39 % der Preise zwischen 0,46 und 0,54), mit liquidem
Gegenstück folgt er Kalshi (Korrelation 0,99). Dieselbe Strategie bei Kalshi: −9,8 % [−27,8, +10,4] auf 464 Wetten.
Der Blend folgt dem Preis (Gewicht Preis 0,90, Modell 0,19, gefittet auf den Quartalen davor). Steht der Preis ohne
Information bei 0,5, entscheidet das Modell: Der Gewinn misst Modell gegen Münzwurf, nicht Modell gegen Markt. gbdt
allein bringt im selben Segment +0,6 % [−4,1, +5,6]. Preise nahe 0,5 sind dabei nicht das Problem, in liquiden
Märkten sind es echte enge Matches. Das Problem ist der fehlende Handel, und den kennt die PM-Historie nicht.

**Artefakt 2, die Eröffnung:** Polymarket zur Eröffnung +25 bis +33 % Yield. 42 % der ersten PM-Preise sind genau 0,5
(Mittelpreis eines leeren Orderbuchs), und auch der erste echte Kurs ist ohne Orderbuch-Tiefe nicht handelbar. Bei
Kalshi mit echtem Ask verliert dieselbe Strategie (Challenger, gbdt −8,6 % [−15,4, −1,9]). Die PM-Eröffnung zählt
deshalb nicht zum Mehrfachtest (`timing.NOT_TRADABLE`).

**Folgen für die Regeln** (`timing.add_decision`): GO verlangt zusätzlich in mindestens zwei Quartalen mit je ≥ 30
Wetten eine KI-Untergrenze > 0 und kein Quartal mit mehr als 60 % der Wetten. Erst die zweite Bedingung stoppt das GO
vom 27.10., die 47 Q3-Wetten stammen aus denselben dünnen Märkten. Weil PM ITF nur August bis Oktober umfasst, braucht
ein GO dort weitere Quartale.

**Sensitivität:** Mit 4 % Spread kein GO, die Challenger-Kandidaten bei −24 h verschwinden. Ein Filter auf das
PM-Gesamtvolumen (≥ 500 $) macht gbdt bei ITF −1 h nominal signifikant, mit negativem CLV: Das Gesamtvolumen enthält
den Live-Handel und wählt Matches mit Außenseitersiegen aus, ein Blick in die Zukunft. Der Filter bleibt aus.

**Polymarket-Taker-Gebühr** (seit 05.11.2026 im Backtest, Rate je Spieldatum, `venues.POLYMARKET_FEE_SINCE`, auf der
Kette geprüft): Bei fester Schwelle streicht sie 29 bis 51 % der Wetten der vier Paper-Segmente mit `blend_gbdt`
(Challenger −24 h, ITF −6 h, −1 h, Closing), der Yield der übrigen bleibt gleich oder steigt, der Gewinn in Einheiten
sinkt von +45 / +308 / +397 / +160 auf +44 / +208 / +235 / +76. Mit je Quartal neu gewählter Schwelle springen
Wettenzahl und Yield, das spricht für eine wacklige Schwellenwahl, nicht für einen größeren Vorteil. Weiter kein GO,
alle vier bleiben Kandidat. Nicht gerechnet: das Rebate-Programm für Taker ab 28.05.2026.

**Lücken:** PM-ITF-Märkte von Mai bis Juli haben keine Tour und fehlen. „Sharp vs. Rest“ war ohne Snapshots der Odds
API nicht auswertbar (damals keine aktiven Tennis-Events). Die Kandidaten waren Material für das Paper-Trading, kein
Grund für echtes Geld; Paper v1 endete als NO-GO (siehe [Paper-Trading](#paper-trading-eingefroren-tag-betting-frozen)).

## Sharp vs. Rest (`src/evaluation/sharp.py`)

Strategie „Sharp vs. Rest“ auf den Quoten-Snapshots: Die faire Wahrscheinlichkeit kommt von Pinnacle bzw.
Betfair Exchange ohne Marge. Seit #94 liegen Collector und Paper-Loop, die diese Strategie live ausführten, auf dem Tag
`betting-frozen`; in `main` läuft sie nur noch auf vorhandenen Snapshots.

Die Marge entfernt die Power-Methode (`predictors.power_fair`): k so, dass (1/o_a)^k + (1/o_b)^k = 1, dann p = (1/o)^k.
Seit November 2026 gilt das auch in den Backtests (Abschnitt „Marge in den Backtests“ unten). Die proportionale Methode
(`predictors.remove_margin`) setzt Außenseiter zu hoch an, und beim Line Shopping wird genau dieser Fehler zur Edge: Alle 5 Signale bis zum 30.10.2026 lagen bei Quoten von 4,25 bis 10,5. Die
Tabelle zeigt, wie weit das mittlere p über der Siegquote der Außenseiter liegt, in Prozent, auf 49.703 Pinnacle-Matches
(2015 bis Januar 2026, ohne W/O). In Klammern stehen nur beendete Matches, das gilt für Bücher, die bei Aufgabe stornieren.

| Quote des Außenseiters | n | proportional | Shin | Power | Standardfehler |
|---|---|---|---|---|---|
| bis 2,75 | 22.153 | −1,8 (−1,5) | −2,3 (−1,9) | −2,5 (−2,1) | 0,8 |
| 2,75 bis 4,25 | 15.824 | +1,6 (+3,3) | −0,3 (+1,4) | −1,2 (+0,5) | 1,2 |
| 4,25 bis 7 | 7.393 | +5,0 (+9,5) | +0,6 (+4,8) | −1,9 (+2,3) | 2,5 |
| 7 bis 10,5 | 2.432 | +15,8 (+21,9) | +6,3 (+12,0) | +0,8 (+6,1) | 6,0 |
| ab 10,5 | 1.901 | +54,9 (+72,9) | +30,7 (+45,9) | +14,3 (+27,6) | 11,0 |

- Betfair zeigt nur Back-Preise. Der Back auf den Außenseiter ist sein Ask, der Back auf den Favoriten spiegelt sein Bid,
  der faire Preis liegt dazwischen. Jede der drei Methoden bleibt auf Betfairs eigenen Quoten in dieser Spanne. Verglichen
  wird Pinnacle deshalb mit deren Mitte, auf denselben 1.222 Matches (August 2025 bis Januar 2026), proportional, Shin,
  Power: Quote 4,25 bis 7 +7,8 %, +2,1 %, −1,0 %, Quote 7 bis 10,5 +18,2 %, +5,5 %, −2,3 %. Die 88 Live-Paare desselben
  Zeitpunkts bis zum 31.10.2026 liegen näher an Shin (4,25 bis 7, n = 13: +5,0 %, −1,5 %, −5,1 %).
- Shin ist bei zwei Ausgängen dasselbe wie additiv, also (1 + 1/o_a − 1/o_b) / 2, auf Betfair genau die Mitte. Über alle
  Matches liegen Shin und Power beim Log Loss gleichauf, ab Quote 4,25 ist Power auf den beendeten Matches signifikant
  besser, mit Aufgaben nicht (Werte: [`BASELINE.md`](BASELINE.md#marge-methoden-im-vergleich)). Gewählt ist Power, weil der Fehler beim Außenseiter teurer ist: Ein Punkt Wahrscheinlichkeit sind bei Quote 10
  rund 10 % Edge, bei Quote 1,1 rund 1 %. Gewählt nach Kalibrierung, nicht nach dem Paper-Gewinn, gefittet ist nichts.
- Was keine der Methoden löst: Ab Quote 10,5 setzt auch Power den Außenseiter zu hoch an, die Schwelle von 2 % schützt
  dort nicht. Nahe 50:50 liegen alle rund einen Punkt zu niedrig, der Favorit also rund einen Punkt zu hoch.
- Wirkung auf den Snapshots bis zum 31.10.2026: Von 5 Signalen bleibt mit Power 1, die Ausreißer-Quote von Putintseva bei
  William Hill, und die fällt durch die Regel weiter unten. Im 5-Minuten-Fenster ist damit keines mehr übrig. Polymarket und
  Kalshi lagen dort bisher nie. In einem 30-Minuten-Fenster mit ihnen bleiben 4 von 13, die Preise sind dort aber verschoben,
  das zeigt nur die Größenordnung. Wetten, die vorher abgerechnet wurden, behalten p, Edge und `clv_sharp` der alten Methode.

### Marge in den Backtests

`predictors.market_probability` (also `p_market_fair`, `MarketPredictor`, Baseline, Blend, Stack, `Value('market')` und
`clv_sharp` im Timing-Backtest) und `odds/report.vs_pinnacle` rechnen seit November 2026 mit Power statt proportional.
`fair_ps`, der Preis-Proxy für `betfair_proxy`, Kalshi und Polymarket, bleibt proportional. Ältere Backtest-Ausgaben sind
deshalb nicht direkt vergleichbar. Gemessen auf Kopien der Daten vom 31.10.2026:

- **GO und Kandidaten ändern sich nicht.** Im Timing-Backtest steckt die Marge nur in `clv_sharp`. Wetten, Yield, CLV,
  `p_holm` und Entscheidung sind mit beiden Methoden gleich (105.216 Wetten, 112 Segmente). Die Kandidaten liegen bei
  Challenger und ITF, dort gibt es keinen Pinnacle-Preis. Blend und Stack bleiben gegen den Markt NO-GO.
- **`Value('market', 0.02)`** (Haupttour 2015 bis 10/2026, Yield mit 95-%-KI, proportional / Power): bet365 mit Steuer
  −16,6 % [−28,4, −4,9] auf 719 Wetten / +0,7 % [−20,3, +22,2] auf 285. Bestquote ohne Steuer (Ausreißer über dem
  1,5-Fachen von Pinnacle entfernt) +1,9 % [−0,4, +4,0] auf 20.563 / +4,1 % [+2,4, +5,9] auf 17.749. Die Wetten, die nur
  proportional macht, verlieren ab Quote 10,5 klar: Bestquote −26,8 % [−47,2, −4,5] auf 993, bet365 −80,9 % auf 119,
  vorhergesagt waren +10 bis +13 %. Das gilt in allen drei Perioden seit 2015 und bei ATP wie WTA.
- **`clv_sharp`** fällt im Mittel über 60 Haupttour-Segmente von +3,2 % auf 0,0 %. Bei Polymarket ab Quote 10,5 von +15,9 %
  auf +6,2 %, bei Kalshi von −0,6 % auf −13,0 %.
- **`vs_pinnacle`:** Polymarket ist gegen das Pinnacle-Closing mit Power nicht mehr signifikant besser (Werte:
  [`BASELINE.md`](BASELINE.md#marge-methoden-im-vergleich)).
- **Warum `fair_ps` proportional bleibt:** Kalshi und Polymarket bewerten Außenseiter höher als jede faire
  Pinnacle-Schätzung. Abweichung des Proxys vom echten Kalshi-Closing, Median, proportional / Power: Quote 4,25 bis 7
  +3,6 % / −3,5 %, 7 bis 10,5 +5,0 % / −10,3 %, ab 10,5 −1,2 % / −28,5 % (329, 114, 86 Märkte). Mit Power würden die
  Proxy-Backtests auf Außenseiter wetten (Anteil bei `blend_gbdt` 11 % statt 28 %), mit Edges, die es am Markt nicht gibt.
- Zu beobachten: Ab Februar 2026 ist Betfair die Quelle, dessen Preis sich mit Power kaum ändert, die Gewichte von Blend
  und Stack stammen aber aus der Pinnacle-Zeit. Auf `betfair` steigt der Außenseiteranteil der Stack-Wetten dadurch von
  29 % auf 44 %, noch im Rauschen.

Gewettet wird beim besten Netto-Preis über Polymarket, Kalshi, Tipico/bwin und
die Buchmacher der Odds API. Bei deutschen Büchern gehen 5,3 % Steuer ab, bei den Prediction Markets die
Gebühren. Ein Signal entsteht, wenn p_fair × netto − 1 > Schwelle. Snapshots verschiedener Venues werden
nur verknüpft, wenn sie höchstens 5 Minuten auseinanderliegen. Einsatz: Viertel-Kelly mit Deckel 2 % der
Bankroll, p vorher zur Hälfte Richtung Venue-Preis geschrumpft. Flat läuft zum Vergleich mit. Ohne
Sharp-Snapshots (Odds API) gibt es keine Signale.

Polymarket zählt beim Line Shopping nur mit echtem Ask (Paper-Trading, Tag `betting-frozen`): Die höchste Quote gewinnt, ein erfundener
Preis würde also gerade wegen seiner Quote gewählt. Aus demselben Grund scheiden Ausreißer vor dem Line Shopping aus. Eine
Quote fällt weg, wenn sie mehr als 6 Punkte Wahrscheinlichkeit oder mehr als das 1,5-Fache über dem Median aller Quoten
desselben Sharp-Zeitpunkts und derselben Seite liegt. Das gilt ab 6 Quoten, darunter trägt der Median nicht, weil sich
Bücher Feeds teilen. Die nächste Quote kann weiter ein Signal sein. Anlass: Am 27.10.2026 stand Putintseva bei William
Hill und 888 auf 10,0, der Median auf 5,75, acht Stunden später standen beide auf 6,5. Das waren mit der alten Marge 36 %
Edge und eine Wette, mit Power wären es immer noch 23 %.
- Die Grenzen kommen aus der Verteilung, nicht aus dem Gewinn (5.934 Quoten, 182 Märkte, 55 Matches, 27. bis 30.10.2026).
  In Punkten ist der Abstand über alle Quotenbereiche gleich (p99 3,1 bis 3,6), halbiert sich je halben Punkt und endet
  bei 5,2. Über 6 Punkten wäre rechnerisch weniger als eine Zeile normal. Die größten normalen Abstände haben Quellen ohne
  Marge: Exchanges im Median 2,0 Punkte, im Replay Polymarket und Kalshi 2,3. Als Quotient wächst der Abstand mit der
  Quote (p99 1,04 bis 1,34, Maximum 1,36), deshalb gilt er nur als Riegel für lange Außenseiter, bei denen Punkte nicht
  greifen.
- Die Stichprobe enthält nur diesen einen echten Ausreißer (7,4 Punkte, das 1,74-Fache). Von 5,5 bis 7 Punkten und vom
  1,4- bis zum 1,6-Fachen fällt jeweils genau er heraus.
- Eine Obergrenze der Edge träfe hier dasselbe, misst aber schlechter: Ein Punkt Abstand ist bei Quote 1,3 rund 1,3 % Edge,
  bei Quote 10 rund 10 %. Ein veralteter Favorit (Median 1,50, Quote 1,75, also 9,5 Punkte) hat nur 7 % Edge, Putintseva mit
  7,4 Punkten 23 %. Ein Deckel, der auch den Favoriten trifft, ließe über der Schwelle von 2 % kaum Platz.
- Die Regel prüft die Quote, nicht den fairen Preis. Den sichert `SHARP_BOOK`: Die Wette mit 86 % Edge vom 27.10. (Pohánková
  bei coolbet, Quote 4,0 normal) kam von Betfair 1,10/1,06 und entstünde heute nicht mehr. Mit `SHARP_BOOK` weicht der
  faire Preis an allen 91 Zeitpunkten höchstens 2,2 Punkte vom Median der Bücher ab, beide mit Power ohne Marge.
- Ob ein Buch aus Deutschland nutzbar ist, prüft sie auch nicht. 11 der 35 Bücher tragen ein anderes Land im Namen, eine
  Liste der nutzbaren Bücher gibt es noch nicht.

Das Mitabfragen von Polymarket und Kalshi bei jedem Lauf der Odds API, damit beide im 5-Minuten-Fenster liegen, und
das Log der Paper-Runde gehören zum Collector und sind mit ihm auf dem Tag `betting-frozen` dokumentiert.

## Paper-Trading (eingefroren, Tag `betting-frozen`)

Das Paper-Trading (`src/paper/`: Strategien `modell` und `sharp`, Kauf zum echten Ask mit Orderbuch-Tiefe und
Polymarket-Taker-Gebühr, Abrechnung über die Markt-Auflösung, CLV, Go/No-Go je Segment), die Dashboard-Seite
`/scraper/paper/` und die geplanten Aufgaben `TennisPaper`, `TennisOddsApi` und `TennisNightly` sind seit #94 aus
`main` gelöscht. Code, Tests und die ausführliche Doku dieses Abschnitts liegen auf dem Tag [`betting-frozen`](https://github.com/DanielD0304/tennis_transformer/tree/betting-frozen).

Stand bei der Auslagerung: Paper v1 ist NO-GO (434 Modell-Wetten, CLV −4,9 %, siehe [`ROADMAP.md`](ROADMAP.md)), seit dem
27.11.2026 lief nichts mehr. Die Wetten liegen weiter lokal in `data/paper/bets.parquet`. Zurück nach `main` erst
nach einem GO im Backtest und mit Vorregistrierung nach #27.
