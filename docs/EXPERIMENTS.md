# Experimente: Protokoll und Log

Jede Änderung, die den Log Loss verbessern soll (Feature, Rating, Hyperparameter, Kalibrierung, Datenkorrektur mit
Modellwirkung), wird nach diesem Protokoll gemessen und hier eingetragen, auch wenn sie nichts bringt. Ein
verworfenes Experiment ist ein Ergebnis.

Anlass: Am 27.10.2026 erschien ein GO im Timing-Backtest, das sich als Artefakt herausstellte, und die Regeln wurden
danach angepasst (#27). Je öfter man am selben Backtest dreht, desto weniger sagt er.

## Fenster

| Fenster | Jahre | Wofür |
|---|---|---|
| Historie | ab 2015 | Elo, Features, Training. Elo2-Parameter werden nur auf Daten vor 2020 gewählt |
| **Dev** | 2021–2024 | Alle Experimente, alle Entscheidungen |
| Verbraucht | 2025–2026 | Bis 22.12.2026 Holdout, aber mehrfach angesehen (#86). Baseline, Rauschgrenze, Datenkorrekturen, Diagnose. Keine Entscheidungen, kein Out-of-sample-Beleg |
| **Holdout** | ab 01.01.2027 | Nur zur Abnahme eines Milestones, einmal, mit allen angenommenen Änderungen zusammen. Bis dahin wertet niemand ein Modell darauf aus |
| Forward | ab Start des Ledgers (#38) | Der eigentliche Test, lässt sich nicht überanpassen |

Ende des Holdouts und Mindestzahl der Matches stehen vor dem ersten Blick in `ROADMAP.md` unter „Entscheidungen“.

Seit Juni 2026 sind die Daten schlechter (Scores, Ränge, siehe `ROADMAP.md`). 2025–2026 wird deshalb getrennt
berichtet: bis 05/2026 und ab 06/2026. Der neue Holdout liegt nach heutigem Stand ganz in der Zeit mit diesen Lücken.

Innerhalb des Dev-Fensters gilt für Suchen (Hyperparameter, #52): wählen auf 2021–2022, bestätigen auf 2023–2024.

## Ablauf eines Experiments

1. **Vorher aufschreiben** (im Issue): Hypothese, erwartete Größe, welche Schnitte der Diagnose (#39) sich bewegen
   sollen.
2. **Variante bauen**, ohne das Standardmodell zu ändern: `gbdt.<gruppe>` für Zusatz-Features
   (`src/feature_groups.py`, die Gruppen kommen mit #47), `gbdt:<key>=<wert>` für Einstellungen.

**Bedeutungswechsel seit #47 (18.12.2026).** Die Basis `gbdt` ist das Standardmodell der Tour mit den Gruppen aus
`feature_groups.DEFAULT_GROUPS` (seit der Kombination M2 vom 19.12.2026: ATP `activity` + `context` + `speed`, WTA
`serve` + `elox` + `activity`, `ROADMAP.md`). Gruppen im Variantennamen kommen dazu: `gbdt.form` ist heute auf ATP
`activity` + `context` + `speed` + `form`, auf WTA `serve` + `elox` + `activity` + `form`.
Seit #123 verwenden die CLIs für Basis und Varianten die Vorgeschichte der Tour aus `DEFAULT_HISTORY` (2005).
Ein explizites `:history=<jahr>` hat Vorrang. Ein früheres `--data-start` zieht auch den voreingestellten
Beginn der Vorgeschichte vor. Die separate Datei entsteht mit `python -m src.update_data --first-year 2005`.
Das Modell vor #47 heißt deshalb `gbdt.plain:history=2015`, das frühere `gbdt.serve` heißt
`gbdt.plain.serve:history=2015`. Die Log-Zeilen bis einschließlich
18.12.2026 sind gegen `gbdt` ohne Gruppen gemessen; welche Basis eine Zeile hat, steht in der Spalte `basis` der
Log-CSV (in der Tabelle unten als „Basis …“ in der Spalte „Fenster, Refit“).
3. **Vorlauf** mit jährlichem Refit (`--gbdt-refit year`), um grobe Fehler billig zu finden.
4. **Messung** mit quartalsweisem Refit auf dem Dev-Fenster, beide Touren, Variante gegen Basis auf derselben
   Stichprobe (gepaarter Block-Bootstrap über Turnier × Woche, seit #85).
5. **Entscheidung** nach der Annahmeregel.
6. **Eintrag** im Log unten, Ergebnis ins Issue, bei Annahme: Standardmodell, Live-Pfad und Live-Modell nachziehen.

### Befehl (#37)

```bash
python -m src.evaluation.experiment --variants gbdt.form,gbdt.plain --issue 47                   # Messung, beide Touren
python -m src.evaluation.experiment --tour atp --variants gbdt.form --issue 47 --gbdt-refit year  # Vorlauf
python -m src.evaluation.experiment --variants gbdt:num_leaves=31 --params max_bin=63 --issue 52  # Einstellungen
python -m src.evaluation.experiment --variants gbdt.form --mask-scores itf,challenger=0.35 --issue 42
python -m src.evaluation.experiment --tour wta --variants gbdt.plain --mask-scores itf,main=0.42 --mask-stats itf,main=0.42 --issue 47
```

- Rechnet je Tour einen Walk-forward über das Dev-Fenster mit `market`, `gbdt` und den Varianten, druckt die Tabelle
  von `metrics.compare_to_base` (gepaarter Bootstrap auf derselben Stichprobe, je Level, „main, scharfer Preis") und
  die Entscheidung nach der Annahmeregel.
- Das KI ist ein Block-Bootstrap (#85): gezogen werden ganze Cluster aus Tour, Turniername und Kalenderwoche
  (`metrics.cluster_keys`, Spalte `n_clusters` in der Tabelle), weil Matches einer Turnierwoche nicht unabhängig sind.
  `--cluster player_week` zieht stattdessen Gruppen von Matches, die in einer Woche einen Spieler teilen,
  `--cluster none` jedes Match einzeln wie vor #85. Beides steht dann in der Notiz der Log-Zeile; entschieden wird mit
  dem Standard (Entscheidung vom 11.12.2026 in `ROADMAP.md`). Je Tour und Variante kommt eine Zeile in `docs/experiments/log.csv`, die
  Tabelle unten wird daraus neu erzeugt. `--no-log` für Probeläufe.
- Die Spalte `daten` im CSV-Log (#115) nennt je eingelesener Datei ihren Namen, die letzte Änderung in UTC,
  die Anzahl der Datenzeilen vor dem Filtern und die ersten zwölf Hex-Zeichen des SHA-256 über die ganze Datei.
  Bei langer Vorgeschichte stehen dort beide Dateien, getrennt durch ` | `. Ältere Zeilen bleiben in dieser
  Spalte leer. Ein gleicher Hash bei anderer Änderungszeit spricht für eine identische Kopie.
  Backtest und Runner drucken den Stand beim Laden. Der Runner verwendet ihn auch im Cache-Schlüssel nach
  einer etwaigen Aktualisierung. Für eine Wiederholung die passenden CSV-Dateien lokal aufbewahren.
- Variantennamen: `gbdt.<gruppe>.<gruppe>:<key>=<wert>`. Ein Schlüssel ist ein Feld von `GBDTParams`, `seeds`,
  `half_life`, `val_months`, `calibration` oder `refit_all`; alles andere geht über `GBDTParams.extra` an LightGBM.
  `--params key=value` gilt für alle Varianten, nie für die Basis.
- `--base <modell>` misst gegen ein anderes Modell als das Standardmodell, etwa `--base gbdt.plain --variants
  gbdt,gbdt.plain.elox`; `gbdt` darf dann selbst Variante sein, die Spalte `basis` im Log nennt die Basis.
- `--gbdt-refit year` ist ein Vorlauf: Die Entscheidung steht als „Vorlauf: …" im Log und zählt nicht.
- `--window holdout` nur mit `--confirm`, mit Warnung und dem Vermerk HOLDOUT im Log. `evaluation.backtest` und
  `evaluation.timing` brechen ohne `--confirm` ab, sobald `--end` in den Holdout reicht (#86).
- `--mask-scores <level>[=<anteil>]` entfernt ab Fensterbeginn die Scores dieser Level, für Basis und Varianten (#42).
  `--mask-stats` macht dasselbe mit den Aufschlag-Stats (`w_`/`l_`-Spalten, #47) und trifft bei gleichem Anteil
  dieselben Matches. Beides dient Punkt 5 der Annahmeregel: Fehlt ein Eingang live zum Teil, wird die Gruppe mit
  diesem Anteil maskiert gemessen.
- Die Feature-Tabelle liegt im Cache (`data/cache/gbdt_table.pkl`, Schlüssel: Stempel von `data/matches.csv`, Hash des
  Codes, der sie baut, Tour, Jahre, Gruppen, Masken). Ein zweites Experiment auf demselben Stand baut sie nicht neu.
  Die Daten werden nur mit `--refresh` aktualisiert.
- Fenster und Rauschgrenze stehen als `DEV`, `HOLDOUT` und `NOISE_LL` nur in `src/evaluation/experiment.py`.

So setzt der Befehl die Annahmeregel um (`experiment.decide`): Punkt 1, 2 und 4 auf der Haupttour mit allen Matches
(nicht nur denen mit scharfem Preis, die stehen als eigene Spalte daneben), die KI in Punkt 1 und 3 aus dem
Block-Bootstrap, die Quartale in Punkt 2 sind die
Quartale der Haupttour, „zwei Drittel" heißt mindestens 2/3 (z.B. 8 von 12). Punkt 3 prüft Challenger und ITF der
gemessenen Tour, Punkt 4 verlangt eine Verbesserung von mindestens `NOISE_LL` = 0,0007 (seit 24.12.2026, #84; vorher 0,0005 aus #36).
Punkt 5 prüft niemand automatisch: Erfüllt eine Variante 1 bis 4, steht „angenommen, wenn live verfügbar (Punkt 5)"
im Log.

## Annahmeregel

Eine Variante wird nur übernommen, wenn alle Punkte gelten:

1. Haupttour: Log Loss besser als die Basis, das 95-%-Konfidenzintervall der Differenz schließt die 0 aus
   (Block-Bootstrap über Turnier × Woche, seit #85; die Schwelle selbst ist unverändert).
2. Die Variante ist in mindestens zwei Dritteln der Quartale besser.
3. Kein Level wird signifikant schlechter (Challenger, ITF, jeweils beide Touren).
4. Die Differenz liegt über der Rauschgrenze (Streuung über Seeds, Messung unten und in
   [`BASELINE.md`](BASELINE.md#rauschgrenze)).
5. Die Features sind live verfügbar. Ein Feature, das im Betrieb fehlt, zählt nicht.

Gilt 1 bis 4 nur für eine Tour, wird die Variante nur dort übernommen. Mehrere kleine Änderungen, die einzeln
unter der Rauschgrenze liegen, werden nicht gebündelt durchgewinkt, sondern als Bündel neu gemessen.

**Rauschgrenze** (#84, [`BASELINE.md`](BASELINE.md#rauschgrenze)): Standardmodell mit zehn Seeds, 2025–2026, jährlicher
Refit, Haupttour mit allen Matches. ATP: σ 0,00027, 95-%-KI [0,00019, 0,00049], 95 % der Seed-Paare liegen
höchstens 0,00065 auseinander. WTA: σ 0,00018 [0,00013, 0,00033], höchstens 0,00050. Die alte Grenze
von 0,0005 war damit für ATP zu niedrig. Seit dem 24.12.2026 gelten 0,0007 ([`ROADMAP.md`](ROADMAP.md#entscheidungen)).
Log-Zeilen bis dahin sind mit 0,0005 entschieden und bleiben so stehen.

Mit der alten Grenze einzeln angenommen und unter oder knapp über der neuen, markiert seit #84:

| Variante | Issue | Haupttour | Mit der Grenze 0,0007 | Heute |
|---|---|---:|---|---|
| ATP `gbdt.speed` | #54 | −0,00062 | **fällt durch** | gilt seit 19.12.2026 nur als Hinweis (gegen `serve` + `elox` gemessen) |
| ATP `gbdt.matchup` | #54 | −0,00083 | besteht knapp | nur Hinweis, später in der Kombination verworfen (#68) |
| ATP `gbdt.context` | #51 | −0,00092 | besteht knapp | nur Hinweis, wie `speed` |
| ATP `marktfehler` | #162 | −0,00094 | besteht knapp | nur Kandidat bis zum einmaligen Test auf dem Holdout; anderes Modell, sein Seed-Rauschen ist nicht gemessen |

Am Standardmodell ändert das nichts: ATP wurde als Kombination mit −0,0032 angenommen, WTA mit −0,0047 (#68).

**Laufzeit eines Experiments**: immer als **CPU-Zeit plus Spitzenspeicher** angeben, nicht als Uhrzeit. Die Uhrzeit
hängt davon ab, ob der Rechner schläft, auslagert oder ein zweiter Lauf parallel rechnet; der Runner und der Backtest
drucken beides am Ende jeder Tour („Laufzeit …: x CPU-Minuten, …, Spitzenspeicher y GB“, Prozess-Peak, braucht
`psutil`). Je Schritt misst `python -m src.evaluation.memprofile` (#80).

ATP-Walk-forward 2025–2026, jährlicher Refit, Warm-up 1 Jahr, nur market + gbdt, Daten ab 2015 (352.468 Matches),
gemessen am 11.12.2026 mit
`python -m src.evaluation.memprofile --tour atp --start 2025 --end 2026 --refit year --full`:

| Stand | Spitzenspeicher (privat) | CPU-Zeit | Uhrzeit |
|---|---:|---:|---:|
| vor #80 (a3998f8) | 6,5 GB | 3.588 s | 12 min |
| nach #80 | 2,5 GB | 3.268 s | 9 min |

Die Vorhersagen sind bitgleich (75.083 Matches, größte Abweichung in `p_gbdt` 0). Die CPU-Zeit streut zwischen
Läufen stark (einzelne Schritte um 35 % bis Faktor 2), weil parallel ein zweiter Agent rechnete; belastbar sind
Speicher und Bitgleichheit; den größten Teil nehmen die drei gbdt-Fits (je rund
900 CPU-Sekunden auf 16 Kernen). Je Schritt in `docs/DETAILS.md` unter „Speicher des Walk-forward“.

Ein Experiment mit dem Runner (#37) auf dem Dev-Fenster 2021–2024 mit quartalsweisem Refit, Basis und einer Variante:
ATP 362 CPU-Minuten (11.12.2026, erster Lauf, Feature-Tabelle neu gebaut, vor #80). Mit `--gbdt-refit year` als Vorlauf
deutlich weniger.

## Was nicht erlaubt ist

- Auf dem Holdout abstimmen oder nach einem Blick auf den Holdout nachbessern.
- Schwellen, Fenster oder die Annahmeregel nach einem Ergebnis ändern. Wer die Regel ändern will, schreibt das
  vorher in `ROADMAP.md` unter „Entscheidungen".
- Features, die das Match selbst sehen. `tests/test_features.py` erzwingt das für die vorhandenen Gruppen, neue
  Gruppen brauchen denselben Test.
- Ergebnisse nur im Docstring oder im PR-Text festhalten.

## Log

Differenzen als Log Loss Variante minus Basis, negativ ist besser. „Quartale" = Quartale, in denen die Variante
besser ist.

### Vor dem Protokoll (aus Docstrings und PRs übernommen, nicht nach der Regel oben gemessen)

| Datum | Variante | Tour, Fenster | alle Level | Haupttour | Quartale | Entscheidung | Quelle |
|---|---|---|---|---|---|---|---|
| 09.11.2026 | `refit_all` (Bäume nach dem Early Stopping auf allen Daten neu) | ATP, 2024–2026 | −0,0022 (0,5745 → 0,5723) | −0,0003 (0,6029 → 0,6026, nicht signifikant) | 11/12 | übernommen | PR #33 |
| 09.11.2026 | Zeitgewichte, Halbwertszeit 3 Jahre | ATP, 2024–2026 | +0,0000 | +0,0012 | | verworfen | `gbdt.py` |
| 09.11.2026 | 3 Seeds gemittelt | ATP, 2024–2026 | −0,0001 | | | verworfen (zu klein) | `gbdt.py` |
| 09.11.2026 | Level-Feature (main, challenger, itf) | ATP, 2024–2026 | +0,0002 | | | verworfen | `gbdt.py` |
| 09.11.2026 | `max_rounds` 6000 statt 2000 | WTA, 2024–2026 | −0,0001 (0,5415 → 0,5414) | | | 4000 übernommen | `gbdt.py` |
| 15.11.2026 | Mittel der Logits elo2 und gbdt (Gewicht 0,2) | ATP und WTA, 2024–2026, Haupttour | | 0,0000 | | verworfen | Analyse, #55 |
| 15.11.2026 | Platt-Kalibrierung je Level | 2024–2026 | Steigung 0,95 bis 1,02, also kaum etwas zu holen | | | nicht verfolgt | Analyse, #39 |

### Individuelle Reaktionen in der Simulation (#144)

21.12.2026 auf `d7da2d3`, `python -m src.evaluation.simulate_response --csv docs/experiments/style-144.csv`
(für Wiederholung neuen Pfad verwenden), 126,3 CPU-s, 0,2 GB Spitze.
[Protokoll](https://github.com/DanielD0304/tennis-market-efficiency/issues/144),
[Aufbau](DETAILS.md#individuelle-reaktion-auf-gegnerstile-144), [alle 24 Vergleiche](experiments/style-144.csv).
24 Welten, Seeds 0–23. Erwarteter Log Loss auf den wahren Wahrscheinlichkeiten für neue Paarungen.
Gepaarter Bootstrap über Welten mit 2.000 Ziehungen, Seed 0. Die CSV enthält zusätzlich die Differenz
auf simulierten Ausgängen (`observed`) und die mittlere Korrelation zwischen wahrem und geschätztem
persönlichem Logit-Anteil, sofern dieser variiert.

| Welt | Spiele je Person | Individuell minus gemeinsam | 95-%-KI | Welten besser |
|---|---:|---:|---:|---:|
| Nur Stärke | 60 | +0,000430 | [+0,000341, +0,000514] | 1/24 |
| Nur gemeinsame Reaktion | 60 | +0,000465 | [+0,000391, +0,000535] | 0/24 |
| Persönlich SD 0,04 | 20 | +0,000146 | [+0,000079, +0,000217] | 6/24 |
| Persönlich SD 0,04 | 60 | +0,000264 | [+0,000192, +0,000336] | 2/24 |
| Persönlich SD 0,04 | 180 | +0,000496 | [+0,000389, +0,000606] | 0/24 |
| Persönlich SD 0,12 | 60 | −0,001482 | [−0,001606, −0,001365] | 24/24 |

**Stopp nach der Simulation.** Bei 60 Matches und SD 0,04 schlägt die individuelle Variante zwar die
reine Reststärke um 0,000729 [−0,001213, −0,000286], verfehlt gegen die gemeinsame Reaktion aber die
Vorgabe von mindestens 0,0005 Verbesserung mit negativer KI-Obergrenze. Korrelation des persönlichen
Anteils 0,116. Die stärkere Welt bestätigt die Funktion des Verfahrens. Der feste Prior ist bei kleinen
Effekten relativ breit. Weder ein Nachweis gegen persönliche Effekte im Tennis noch ein Marktvergleich.
Kein Fit mit echten Ergebnissen und keine Änderung am Standardmodell.

### Aufschlag- und Returnvektoren in der Simulation (#143)

[Vorabfestlegung](https://github.com/DanielD0304/tennis-market-efficiency/issues/143) und
Messung vom 20.12.2026 auf `dc857c7` mit
`python -m src.evaluation.simulate_serve --csv docs/experiments/serve-143.csv`
(für Wiederholung neuen Pfad verwenden). 146,9 CPU-Sekunden, 0,2 GB Spitze. Im ersten
Probelauf erreichte ein Fit die Grenze von 300 Iterationen. Mit Obergrenze 3.000 bei
unveränderter Toleranz und Modellvorgabe konvergierten alle 192 Fits.
[Versuchsaufbau](DETAILS.md#gelernte-aufschlag--und-returnvektoren-143) und
[alle Vergleiche](experiments/serve-143.csv).

Differenz im Log Loss **je simuliertem Aufschlagpunkt** auf 480 neuen Paarungen je Welt,
vier Dimensionen minus separat geschätzter Stärke ohne Interaktion. Gepaarte 95-%-Intervalle
über 16 Welten (Seeds 0–15), 2.000 Ziehungen, Seed 0. Die Korrelation misst die Übereinstimmung
des wahren und des geschätzten Paarungseffekts, gemittelt über die Welten.

| Effektgröße | Trainingsmatches je Spieler | Differenz [95-%-KI] | Welten besser | Korrelation |
|---|---:|---|---:|---:|
| 0 | 48 | −0,0000001 [−0,00000055, +0,00000021] | 10/16 | – |
| 0 | 192 | +0,000104 [+0,000081, +0,000127] | 0/16 | – |
| 0,12 | 48 | −0,000270 [−0,000339, −0,000210] | 16/16 | 0,519 |
| 0,12 | 192 | −0,001231 [−0,001403, −0,001088] | 16/16 | 0,868 |
| 0,32 | 48 | −0,007405 [−0,008074, −0,006751] | 16/16 | 0,905 |
| 0,32 | 192 | −0,010004 [−0,010746, −0,009306] | 16/16 | 0,970 |

Bei eingebautem Effekt war der vollständige Fit auch besser als derselbe Fit mit entferntem
Term oder vertauschten Identitäten. Ohne Wechselwirkung gab es bei kurzer Historie kaum einen
Unterschied, bei langer Historie einen kleinen Nachteil in allen Welten. Die Simulation erzeugt
genau die vom Modell angenommene Struktur, konstante Stärken und dichte Spielpläne.
Kein Beleg für einen Effekt im Tennis, keine Änderung des Standardmodells.

### Rating aus früheren Schlusskursen (#49)

**Festlegung vom 02.01.2027, vor der ersten Messung.** Ein Rating, das nach jedem bepreisten Match ein Stück auf den fairen
Schlusskurs zu rückt, trägt das Wissen des Markts in spätere Matches. Der Preis des vorhergesagten Matches wird nie gelesen.

Zwei Varianten, beide mit `MKT_RATE = 0,3` ohne Abstimmung:

- `gbdt.marketlag`: Ein Preis zählt erst ab dem Montag nach Turnierende (`predictors.market_release`), weil tennis-data
  erst dann veröffentlicht. Bei Grand Slams frühestens nach der zweiten Woche. **Nur diese Variante kann übernommen werden.**
- `gbdt.market`: Der Preis zählt sofort nach dem Match. Das ist eine Obergrenze zum Vergleich, im Betrieb fehlt der Preis.

Ein Lauf je Tour mit beiden Varianten gegen `gbdt`, Dev 2021–2024, Quartals-Refit, Vorgeschichte ab 2005, mit Score- und
Stat-Maske wie im Betrieb (#42): ATP `itf,challenger=quali`, WTA Scores `itf,challenger=quali,main=quali`, Stats
`itf,challenger,main=quali`. Daten `matches.csv` `ebbbe9b20763`, Vorgeschichte `9d56ec5e4829`.

- **Erwartung:** Haupttour −0,001 bis −0,003 mit Verzögerung, −0,003 bis −0,006 ohne (Hypothese aus #49).
- **Entscheidung:** Für `marketlag` gilt die Annahmeregel unverändert, je Tour. Die Zahlen gegen den scharfen Markt stehen
  daneben und entscheiden nicht.
- **Abbruch:** Besteht `marketlag` nicht, wird es auf dieser Tour verworfen, ohne Schrittweite oder Verzögerung
  nachzustellen. Besteht auch `market` nicht, steckt in früheren Schlusskursen für dieses Modell nichts Nachweisbares.
- **Bei Annahme:** Vor der Übernahme braucht der Live-Pfad die früheren Quoten (`predict.py` bricht bis dahin ab). Das Modell
  kennt dann frühere Marktpreise und wird getrennt ausgewiesen (Entscheidung vom 15.11.2026).

### Fehlende Spielstände (#42)

**Festlegung vom 27.12.2026, vor der ersten Messung.** Ein Match ohne Spielstand trägt heute Game- und Satz-Anteil 0,5,
keinen Tiebreak, 0 Sätze und 0 Minuten in den Stand der Spieler ein. Das Modell hat auf fast vollständigen
Spielständen gelernt und sieht live etwas anderes.

Seit dem 08.06.2026 (Datenstand nach #179, ohne W/O) fehlt der Spielstand hier:

| Tour | Haupttour | Challenger | ITF |
|---|---:|---:|---:|
| ATP | 0,0 % von 2.056 | 33,2 % von 6.986 | 100 % von 19.799 |
| WTA | 32,5 % von 1.974 | 20,0 % von 1.545 | 99,8 % von 16.899 |

Außerhalb der ITF sind es die Matches aus den Marktquellen, die in keiner Ergebnisquelle stehen. TennisMyLife liefert
in diesem Zeitraum für ATP-Challenger und WTA kein einziges Qualifikationsmatch. Im selben Zeitraum 2025 stellte die
Qualifikation 35 % der ATP-Challenger- und 32 % der WTA-Haupttour-Matches.
Die Live-Maske nimmt deshalb die ganze ITF und die Qualifikation, nicht wie in #47 einen zufälligen Anteil: ATP
`itf,challenger=quali`, WTA `itf,challenger=quali,main=quali`.

Drei Arten, mit der Lücke umzugehen (`features.SCORE_GAPS`):

- `gbdt`, heute (`gaps=half`).
- `gbdt.known:gaps=nan`, der Vorschlag aus dem Issue: Anteile und Tiebreaks unbekannt, typische Sätze und Minuten,
  dazu der Anteil der letzten zehn Matches mit bekanntem Spielstand. Bedenken: Im Training kommt ein leerer
  Game-Anteil fast nur bei Spielern ohne jedes Match vor.
- `gbdt:gaps=typical`: der Sieger bekommt den typischen Anteil eines Siegers, der Verlierer den eines Verlierers, dazu
  typische Tiebreaks, Sätze und Minuten. Alle Werte stammen aus beendeten Matches 2015–2020.

Drei Läufe je Tour, Dev 2021–2024, quartalsweiser Refit, Vorgeschichte ab 2005: **A** ohne Maske, **B** mit Live-Maske
ab 2021, **C** mit derselben Maske schon ab 2015, also auch im Training („Score-Dropout“ aus dem Issue).

Regel, je Tour angewandt:

1. *Schaden:* `gbdt` ist in B über alle Level schlechter als in A, KI ganz über 0.
2. *Korrektur:* Eine Variante kommt in Frage, wenn sie in B über alle Level besser ist als `gbdt` (KI ganz unter 0),
   kein Level signifikant schlechter wird und die Haupttour höchstens 0,0007 verliert.
3. *Ohne Lücke:* In A verliert sie auf keinem Level mehr als 0,0007.
4. Bestehen beide, gewinnt der kleinere Log Loss über alle Level in B. Liegen sie unter 0,0007 auseinander, gewinnt
   `typical`, weil es keine neue Spalte braucht.
5. „Holt den größten Teil zurück“ heißt: mindestens die Hälfte des Schadens aus Punkt 1, über alle Level. Wird das
   verfehlt, kommt die Korrektur trotzdem, der Akzeptanzpunkt gilt dann als nicht erfüllt.
6. *Training mit Lücken* (C gegen B, gewählte Variante) ist eine Modelländerung. Dafür gilt die normale Annahmeregel.
7. Zum Schluss läuft die gewählte Variante gegen `gbdt` noch einmal mit Score- und Stat-Maske wie live.

Punkt 2 und 3 sind die Akzeptanz aus dem Issue, nicht die Annahmeregel: Der Fehler trifft vor allem ITF und
Qualifikation, auf der Haupttour ist wenig zu erwarten. Was die Annahmeregel sagen würde, steht trotzdem im Log.

**Ergänzt am 27.12.2026 nach einer Gegenprüfung des Aufbaus, vor dem ersten Ergebnis:**

- Zu 1: Ist der Schaden auf einer Tour nicht signifikant, entscheiden Punkt 2 bis 4 trotzdem, Punkt 5 entfällt dort.
- Zu 2 und 4: B trainiert ab dem zweiten Quartal 2021 selbst zunehmend auf Matches mit Lücke (ATP 12 % der
  Trainingszeilen Anfang 2022, 40 % Ende 2024; live sind es heute 8 %). Es entscheidet das ganze Fenster. Die Jahre stehen
  daneben, und in 2021 allein, das dem heutigen Stand am nächsten kommt, darf die gewählte Variante über alle Level nicht
  signifikant schlechter sein als `gbdt`. C gegen B vergleicht also Lücken ab 2015 mit Lücken ab 2021.
- Zu 5: Zurückgeholt ist (LL_B(`gbdt`) − LL_B(Variante)) / (LL_B(`gbdt`) − LL_A(`gbdt`)). Auf der WTA enthält der Schaden
  auch Satz- und Game-Elo, die ohne Spielstand stehen bleiben. Keine der Varianten ändert daran etwas.
- Zu 7: Stat-Maske ATP `itf,challenger=quali`, WTA `itf,challenger,main=quali`, denn bei WTA-Challengern fehlen die Stats
  live auch im Hauptfeld. Punkt 2 muss dort ebenfalls gelten, sonst bleibt es bei `half`.
- Fallen die Touren verschieden aus, gilt die Art je Tour, im Backtest und live.
- Die Maske nimmt nur Spielstand und Spielzeit. Live fehlen bei denselben Matches auch Runde und Aufgabe, bei ATP-ITF
  öfter der Rang. Gemessen wird also der Schaden durch fehlende Spielstände, nicht der ganze Schaden der Lücke.

**Ergebnis vom 02.01.2027: ATP bekommt `typical`, die WTA bleibt bei `half`.** Sieben Läufe auf Kaggle mit dem Code
`27563a9`, `matches.csv` `ebbbe9b20763` und `matches_from2005.csv` `9d56ec5e4829`, gestartet am 27.12.2026 (A, B, C der
ATP, A und B der WTA) und am 02.01.2027 (C der WTA, Schlusslauf). `gbdt` heißt hier immer `half`. Seit dieser Änderung ist
das auf der ATP `gbdt:gaps=half`, eine Wiederholung braucht also `--base gbdt:gaps=half`. Differenzen im Log Loss über alle Level, negativ ist
besser, 95-%-KI aus dem Block-Bootstrap, zwischen den Läufen mit `python -m src.evaluation.compare_runs`:

| Punkt | ATP | WTA |
|---|---|---|
| 1 Schaden, B gegen A | +0,0039 [+0,0034, +0,0044] | +0,0174 [+0,0163, +0,0184] |
| davon Haupttour | +0,0003 [−0,0002, +0,0010] | +0,0029 [+0,0013, +0,0045] |
| 2 `typical` in B | **−0,0006 [−0,0008, −0,0003]**, besteht | +0,0020 [+0,0018, +0,0023], fällt durch |
| 2 `known` mit `nan` in B | +0,0003 [−0,0000, +0,0006], fällt durch | −0,0003 [−0,0006, +0,0001], fällt durch |
| 3 `typical` in A, größter Verlust auf einem Level | +0,0001 (Challenger), besteht | entfällt |
| 2021 allein, `typical` in B | −0,0024 [−0,0031, −0,0017], besteht | entfällt |
| 5 zurückgeholt | 14 %, **nicht erfüllt** (verlangt 50 %) | nichts |
| 6 C gegen B, gewählte Art, Haupttour | −0,0004 [−0,0009, +0,0001], verworfen | −0,0012 [−0,0026, +0,0002], verworfen |
| 7 `typical` mit Score- und Stat-Maske | **−0,0006 [−0,0009, −0,0004]**, besteht | entfällt |

- **ATP:** Im Schlusslauf wird kein Level schlechter (Haupttour −0,0004 [−0,0009, +0,0001], Challenger −0,0008
  [−0,0012, −0,0004], ITF −0,0006 [−0,0010, −0,0003]), in 2021 allein sind es −0,0022 [−0,0029, −0,0016]. Nach Punkt 5 kommt
  die Korrektur, obwohl der Akzeptanzpunkt des Issues verfehlt ist. Nach der normalen Annahmeregel wäre sie verworfen, so steht
  es im Log.
- **Der Nutzen ist klein und nimmt ab.** In B ist er 2021 und 2022 nachweisbar, 2023 nicht, 2024 steht +0,0003
  [−0,0001, +0,0007]. Je mehr Matches mit Lücke im Training stehen, desto weniger bringt die Korrektur. Auf der Haupttour mit
  scharfem Preis ist in keinem Lauf über das ganze Fenster ein Unterschied nachweisbar, am Gap zum Markt ändert sich also nichts.
- **WTA:** `typical` schadet vor allem in der ITF (+0,0023 [+0,0020, +0,0026]). Der Schaden durch die Lücke ist viermal so groß
  wie auf der ATP und bleibt bestehen. Ein Teil davon dürfte aus Satz- und Game-Elo (`elox`) kommen, getrennt gemessen ist das nicht.
- **Training mit Lücken auf der WTA** hilft über alle Level (`half`: −0,0033 [−0,0040, −0,0026], ITF −0,0035), verfehlt auf der
  Haupttour aber Punkt 1 der Annahmeregel (13 von 16 Quartalen besser). Mit `known` und `typical` läge das KI der Haupttour knapp
  unter 0 (−0,0015 [−0,0030, −0,0000] und −0,0016 [−0,0032, −0,0000]). Beide sind an Punkt 2 gescheitert, danach noch zu ihnen
  zu wechseln wäre eine Auswahl nach dem Ergebnis. Mit scharfem Preis bringt es in keiner Art etwas Nachweisbares.
- **Folge:** Ein ATP-Live-Modell von vor dieser Änderung lehnt `predict.py` ab, es muss neu trainiert werden
  (`python -m src.models.gbdt --tour atp`). Die ATP-Zahlen in `BASELINE.md` sind noch mit `half` gerechnet.
- **Aufwand:** 496 bis 967 CPU-Minuten je Lauf, Spitze 5,9 bis 7,3 GB.

### Marktfehler direkt lernen (#162)

22.12.2026, Messcommit `b387fea`, `python -m src.evaluation.market_error` (vier `--build`, dann `--issue 162`),
matches.csv SHA-256 `ec05a37a3d94`, matches_from2005.csv `9d56ec5e4829`, zusammen rund 25 CPU-Minuten, 2,7 GB Spitze.
[Vorabprotokoll](https://github.com/DanielD0304/tennis-market-efficiency/issues/162),
[Methode](DETAILS.md#marktfehler-direkt-lernen-162), [alle Vergleiche](experiments/market-error-162.csv).
Haupttour Dev 2021–2024 mit Pinnacle-Preis, Referenz ist der faire Schlusskurs, Block-Bootstrap über Turnierwochen
(2.000 Ziehungen, Seed 0).

| Tour | Live-Lücken | n | Δ Log Loss gegen Markt | 95-%-KI | Bessere Quartale | Rolle |
|---|---|---:|---:|---:|---:|---|
| ATP | ja | 10.278 | −0,000937 | [−0,001828, −0,000009] | 11/16 | **entscheidet** |
| ATP | nein | 10.278 | −0,000928 | [−0,001776, −0,000018] | 12/16 | Vergleich |
| WTA | ja | 9.519 | +0,000052 | [−0,000784, +0,000870] | 8/16 | Kontrolle |
| WTA | nein | 9.519 | +0,000019 | [−0,000867, +0,000857] | 8/16 | Kontrolle |

**ATP erfüllt die vorab festgelegte Regel, aber so knapp wie möglich.** 11 von 16 Quartalen ist genau die
Mindestzahl, die obere KI-Grenze liegt praktisch auf null. Nach dem Protokoll macht das den Befund zum Kandidaten.
Standardmodell, Live-Pfad und Holdout bleiben unverändert. Die Live-Lücken ändern fast nichts.

Nachträglich gerechnet, ohne Einfluss auf die Entscheidung, zeigen diese Zahlen, wie wenig das Bestehen trägt:

- Mit 200 anderen Bootstrap-Seeds liegt die obere Grenze nur in 73 % der Fälle unter null (−0,000085 bis +0,000074).
  Mit 100.000 Ziehungen ist sie −0,000012, der p-Wert 0,046. Der cluster-robuste Diebold-Mariano-Test ergibt ebenfalls 0,046.
- ATP wurde erst nach dem Blick auf beide Touren ausgewählt. Beide zusammen ergeben −0,000461
  [−0,001069, +0,000175], p = 0,15.
- Ohne die fünf besten von 308 Turnierwochen bleiben −0,000537. Nur mit beendeten Matches schließt das KI die Null ein
  (−0,000872, [−0,001756, +0,000077]).
- Die Exploration vor dem Protokoll kam auf fast denselben Mittelwert (−0,00096) und verfehlte die Regel knapp. Neu sind
  hier Vorgeschichte ab 2005 und Live-Lücken. Es ist dasselbe Fenster, also kein zweiter Beleg.

Bei dieser Streuung brauchte ein Nachweis mit 80 % Trefferquote rund 20.000 ATP-Matches, also etwa acht Saisons. Die
rund 5.000 Matches 2025–2026 fänden einen echten Effekt dieser Größe nur in gut einem Viertel der Fälle. Der Bezug
ist der Schlusskurs, ein handelbarer Vorteil ist damit nicht belegt (#49, #64).

Nachtrag vom 22.12.2026: Nach #86 ist der einmalige Lauf für den Holdout ab 2027 vorgesehen, nicht mehr für 2025–2026.
Eine einzelne Saison bringt nur rund 2.500 ATP-Matches und sagt damit noch weniger.

### Historische Schlagprofile (#149, #151)

21.12.2026, Messcommit `48af61b`, `python -m src.evaluation.charting`, matches.csv SHA-256 `ec05a37a3d94`,
29,1 CPU-s, 1,1 GB Spitze. [Vorabprotokoll](https://github.com/DanielD0304/tennis-market-efficiency/issues/151),
[Methode](DETAILS.md#historische-schlagprofile-149-151), [alle Vergleiche](experiments/charting-151.csv).
Haupttour Dev 2021–2024 mit scharfem Preis, Training ab 2019, Quartalsrefit, gepaarter Block-Bootstrap über
Turnierwochen (2.000 Ziehungen, Seed 0). Vor 2021 gibt es 662 ATP- und 353 WTA-Trainingszeilen.

| Tour | Abgedeckt | Vergleich auf denselben Spielen | Δ Log Loss | 95-%-KI | Bessere Quartale |
|---|---:|---|---:|---:|---:|
| ATP | 1.224/10.295 | Schlagdaten zusätzlich zur einfachen Kontrolle ohne Markt | +0,002052 | [−0,001312, +0,005451] | 8/16 |
| ATP | 1.224/10.295 | Schlagdaten zusätzlich zur Kontrolle mit Markt | +0,001193 | [−0,001554, +0,004177] | 7/16 |
| ATP | 1.224/10.295 | Markt mit Kontrolle und Schlagdaten gegen Markt | +0,002045 | [−0,001019, +0,005134] | 8/16 |
| WTA | 2.452/9.527 | Schlagdaten zusätzlich zur einfachen Kontrolle ohne Markt | −0,000236 | [−0,002376, +0,002001] | 8/16 |
| WTA | 2.452/9.527 | Schlagdaten zusätzlich zur Kontrolle mit Markt | +0,000423 | [−0,001128, +0,001972] | 5/16 |
| WTA | 2.452/9.527 | Markt mit Kontrolle und Schlagdaten gegen Markt | +0,002544 | [−0,000884, +0,006222] | 9/16 |

Die CSV nennt die einfache Kontrolle `simple`, mit Schlagdaten `shots`, die entsprechenden Marktmodelle
`control` und `plus`. Auf seit 2015 erstmals beobachteten Haupttourpaarungen (`new`, ATP 254, WTA 619)
liegt `plus` ebenfalls hinter dem Markt. Bei `all` bleibt außerhalb von `covered` der Marktpreis unverändert.
Auf 188 bzw. 238 abgedeckten Turnierwochen kommen nur 86 bzw. 108 Spieler vor. Die zehn häufigsten stellen
824 von 2.448 bzw. 1.211 von 4.904 Spielerauftritten. Grand Slams stellen 276 bzw. 520 Matches.

Die ATP hat 2024 nur 15 abgedeckte Spiele. Im [Stand vom 11.09.2023](https://github.com/JeffSackmann/tennis_MatchChartingProject/tree/e5bf7a2bde0446798374584442ceeeae1e49a725)
die eindeutigen match_id mit Präfix 2021–2023 in matches je Tour mit points-2020s und den drei Statistikdateien
schneiden. ATP 1.286 IDs mit Punktzeilen, davon 106 mit allen drei Tabellen. WTA 892 bzw. 877.
Keine nachträgliche Auffüllung. #152 hält diese Datenlücke fest.

**Verworfen für beide Touren.** Für weitere Arbeit waren mit Markt gegenüber beiden Referenzen jeweils
Δ ≤ −0,0005, obere KI-Grenze unter null und mindestens 11/16 bessere Quartale gefordert. Kein Nachweis
für einen Zusatznutzen. Kleine Vorteile bleiben mit den Intervallen vereinbar. Kein GBDT-Vergleich,
keine Aussage über Videomerkmale jenseits der geprüften Summen. Holdout und Live-Pfad unverändert.

### Punktprognosen auf der Haupttour (#147)

[Vorabfestlegung](https://github.com/DanielD0304/tennis-market-efficiency/issues/147)
und Messung am 20.12.2026 auf `199050e`, Dev 2021–2024 mit quartalsweisem Refit.
`matches.csv` (677.640 Zeilen, 27.11.2026 14:27:46 UTC) SHA-256-Präfix `ec05a37a3d94`,
tennis-data 2015–2024 in Jahresfolge ATP `3021342dc677`, WTA `6ea3e4881050`.
Laufzeit ATP 63,0 und WTA 51,1 CPU-Sekunden, je 1,2 GB Spitze.
Wiederholungen mit neuen Dateinamen.

```bash
python -m src.evaluation.serve_points --tour atp --csv docs/experiments/serve-147-atp.csv
python -m src.evaluation.serve_points --tour wta --csv docs/experiments/serve-147-wta.csv
```

[Verfahren](DETAILS.md#punktprognosen-auf-der-haupttour-147), [ATP](experiments/serve-147-atp.csv)
und [WTA](experiments/serve-147-wta.csv). Log Loss **je Aufschlagpunkt**, vier Dimensionen
minus neu geschätzte Stärke ohne Interaktion. Positive Differenzen sind schlechter.
Gepaarte 95-%-Intervalle aus 2.000 Ziehungen von Turnierwochen, Seed 0.

| Tour | Paarungen | Matches | Punkte | Differenz [95-%-KI] | Quartale besser |
|---|---|---:|---:|---|---:|
| ATP | alle | 9.686 | 1.579.167 | +0,000113 [+0,000077, +0,000147] | 0/16 |
| WTA | alle | 8.753 | 1.268.415 | +0,000141 [+0,000104, +0,000180] | 0/16 |
| ATP | im Training ungesehen | 5.604 | 914.824 | +0,000064 [+0,000029, +0,000099] | 4/16 |
| WTA | im Training ungesehen | 5.504 | 799.947 | +0,000108 [+0,000074, +0,000143] | 1/16 |

Von 16.548 abgeschlossenen ATP- und 15.664 WTA-Einzeln waren 9.686 bzw. 8.753 auswertbar.
Auch mit Spielerwochen liegen alle vier Intervalle oberhalb von null. Gegenüber demselben
Fit mit ausgeschaltetem Skalarprodukt beträgt die Differenz auf allen Paarungen +0,000113
bzw. +0,000135. Gegenüber den einfachen Profilen der letzten 30 Spiele ist das Modell
besser (−0,000318 bzw. −0,000420). Auf beiden Touren erzielt das einfachere Modell aus
Belag und Spielstärken einen noch geringeren Log Loss.

**Entscheidung.** Keine Integration dieser Interaktion in das Matchmodell. Die synthetische
Wiederfindung aus #143 überträgt sich hier nicht auf echte Punktprognosen. Der Test erfasst
nur zeitlich konstante Vektoren je Fit und einen Teil der Matches. Keine Bewertung anderer
Stilmodelle oder eines Vorteils gegenüber dem Markt.

### Ortswechsel nach späten Runden (#135)

[Vorabfestlegung](https://github.com/DanielD0304/tennis-market-efficiency/issues/135) am 20.12.2026
nach dem ersten Titelbefund aus #133. Messung am selben Tag mit `c480562` und
`python -m src.evaluation.travel --csv docs/experiments/travel-135.csv` (für Wiederholungen neuen
Dateinamen verwenden). ATP und WTA zusammen 50,4 CPU-Sekunden, 1,4 GB Spitze.
SHA-256-Präfixe von `matches.csv` und den je Tour in Jahresfolge verketteten tennis-data-Dateien
2020–2024 sind `ec05a37a3d94`, ATP `9ad20356a01d`, WTA `a3746319535f`.

Haupttour Dev 2021–2024 mit scharfem Preis, [Definitionen](DETAILS.md#ortswechsel-nach-halbfinale-und-finale-135)
und [vollständige Ergebnisse](experiments/travel-135.csv). Siegquote minus mittlere faire
Marktprognose in Prozentpunkten beim ersten Match in einem anderen Ort, mit Archivnachweis für
Spiele am Turnierstart. Einzelne 95-%-Intervalle aus 2.000 Ziehungen von Turnierwochen, Seed 0.

| Abschluss des vorigen Turniers | ATP n | ATP Abweichung [95-%-KI] | WTA n | WTA Abweichung [95-%-KI] |
|---|---:|---|---:|---|
| SF oder Finale verloren, 1–3 Tage | 146 | +0,5 [−6,3, +7,4] | 74 | −4,9 [−16,8, +6,9] |
| Nur SF verloren, 1–3 Tage | 86 | −3,1 [−12,5, +6,7] | 44 | −9,8 [−24,2, +6,6] |
| Nur Finale verloren, 1–3 Tage | 60 | +5,7 [−5,4, +15,2] | 30 | +2,3 [−13,4, +16,4] |
| Titel, 1–3 Tage | 72 | −10,4 [−19,9, −1,2] | 39 | +3,1 [−11,0, +16,1] |
| SF oder Finale verloren, 4–7 Tage | 109 | +4,5 [−2,2, +11,5] | 78 | −4,3 [−12,4, +4,4] |

Beim primären Vergleich nach Niederlage lagen 87 ATP-Siege gegenüber 86,2 erwarteten und
41 WTA-Siege gegenüber 44,6 erwarteten vor. Ohne Tage gleich Turnierstart verbleiben 113 bzw.
30 Matches mit +2,9 bzw. +4,2 Punkten. Auch der ATP-Titelbefund wird schwächer (46 Matches,
−4,4 [−16,7, +8,0]). Die Titelstichprobe unterscheidet sich von #133 durch Datum, Ortswechsel
und den Ausschluss beidseitiger später Turnierabschlüsse.

Nach einer Niederlage in SF oder Finale und kurzer Pause waren 123 von 146 ATP- und 64 von
74 WTA-Strecken zuzuordnen. Ab 1.000 km im Vergleich zu kürzeren Strecken betrug die Differenz
der Abweichungen +9,2 [−6,8, +25,5] bzw. +16,6 [−8,5, +38,6] Punkte. Auch beim Vergleich
Ausland gegen Inland und der kurzen gegen die längere Pause enthalten alle Intervalle die Null.
Nur drei ATP- und sechs WTA-Fälle blieben am gleichen Ort. Die Auswahl der Spieler, die schnell
wieder antreten, die Datenlücken und die vielen Auswertungen erlauben keine kausale Aussage.
Keine Änderung des Modells oder der Annahmeregel.

### Reise und Erholung in Stunden (#137)

[Vorabfestlegung](https://github.com/DanielD0304/tennis-market-efficiency/issues/137) und Messung
am 20.12.2026 mit `86be588`. Nach `python -m src.sources.match_times` lief
`python -m src.evaluation.travel_load --csv docs/experiments/travel-load-137.csv` für beide Touren
in 107,2 CPU-Sekunden mit 1,2 GB Spitze. Für Wiederholungen einen neuen Dateinamen wählen.
SHA-256-Präfixe von `matches.csv` (677.640 Zeilen, 27.11.2026 14:27:46 UTC) `ec05a37a3d94`,
tennis-data 2015–2024 in Jahresfolge ATP `3021342dc677`, WTA `6ea3e4881050`, ESPN 2015–2024
in Quartalsfolge ATP `5db4d01c6df4`, WTA `e5ec4e096643`.

**Zeitquelle.** Unter 30.942 ATP- und 33.566 WTA-IDs gab es kein Matchende im Feld `endDate`.
18.794 bzw. 17.355 Startzeiten konnten zugeordnet werden. Kein Eintrag meldete eine Unterbrechung.
Das ist keine Gewähr für unterbrechungsfreie Matches. Ausgewertet wurde ausschließlich die
[Näherung aus Startzeiten und Dauer](DETAILS.md#reise-und-erholung-in-stunden-137).
Für verifizierte Endzeiten liegt kein Messwert vor.

**Vergleich.** Haupttour mit scharfem Preis auf Dev 2021–2024, Ortswechsel nach verlorenen
Halbfinals, verlorenen Finals und Titeln zusammen. Quartalsweise Korrektur des Marktlogits nur
mit früheren Fällen ab 2015. Angegeben ist Log Loss der personalisierten Korrektur minus Referenz
auf denselben Partien. 95-%-Intervalle aus 2.000 gepaarten Ziehungen von Turnierwochen, Seed 0.
Die [vollständige Tabelle](experiments/travel-load-137.csv) enthält auch die Einzelwerte und
Fallzahlen. Negative Differenzen sind besser.

| Tour, Tage | vollständig / möglich | gegen Markt [95-%-KI] | gegen additive Korrektur [95-%-KI] | gegen gemeinsame Last ohne Personalisierung [95-%-KI] |
|---|---:|---|---|---|
| ATP, 1–3 | 161 / 218 | −0,00116 [−0,00752, +0,00554] | −0,00405 [−0,01141, +0,00276] | −0,00349 [−0,01061, +0,00327] |
| WTA, 1–3 | 77 / 113 | +0,02117 [+0,00169, +0,04327] | +0,00201 [−0,00068, +0,00533] | +0,00136 [−0,00051, +0,00374] |
| ATP, 1–7 | 255 / 361 | +0,00107 [−0,00325, +0,00543] | −0,00192 [−0,00684, +0,00280] | −0,00182 [−0,00659, +0,00279] |
| WTA, 1–7 | 130 / 212 | +0,01691 [+0,00331, +0,03195] | +0,00123 [−0,00036, +0,00339] | +0,00097 [−0,00016, +0,00252] |

Im kurzen Fenster hatten 160 ATP- und 77 WTA-Fälle eigene Beobachtungen zu beiden Laststufen.
Mit den Statistikmasken aus #127 blieben 138 bzw. 45 der vollständigen Fälle übrig. Bei mindestens
1.000 km, höchstens 48 Stunden und mindestens 160 Punkten ohne Ass oder Doppelfehler gab es nur
zwei ATP-Partien (beide gewonnen, im Mittel 65,5 % erwartet) und eine WTA-Partie (verloren,
49,7 % erwartet). Bei einem oder zwei Blöcken ist auch ein rechnerisches Bootstrap-Intervall
inhaltlich nicht belastbar. Die spezifische Hypothese für extreme Belastung bleibt offen.

**Entscheidung.** Keine Übernahme. Auf ATP war der Punktwert im kurzen Fenster besser als der
Markt, das Intervall enthält null und über die ganze Woche wechselt das Vorzeichen. Auf WTA war
die Korrektur in beiden Fenstern schlechter. Ein eigener Nutzen der Personalisierung ist auf
keiner Tour belegt. Explorative Anschlussdiagnose zu #135 auf demselben Dev-Fenster, keine neue
GBDT-Gruppe oder Änderung der Annahmeregel. Die Stichprobe enthält nur tatsächlich angetretene
Spieler mit verfügbaren Eingängen. Aussagen über die Ursache eines Leistungseinbruchs sind daraus
nicht möglich.

### Wechsel binnen 48 Stunden (#139)

[Vorabfestlegung](https://github.com/DanielD0304/tennis-market-efficiency/issues/139) und Messung
am 20.12.2026 mit `ee93264`, Daten und Prüfsummen wie #137.
`python -m src.evaluation.switch48 --csv docs/experiments/switch-139.csv` (für Wiederholungen
neuen Pfad wählen). 79,2 CPU-Sekunden, 1,4 GB Spitze. Haupttour, scharfer Markt, Dev 2021–2024,
alle Runden. [Definitionen](DETAILS.md#wechsel-binnen-48-stunden-139) und
[Aggregate](experiments/switch-139.csv). Abweichung vom Markt in Prozentpunkten und
95-%-Intervall aus 2.000 Ziehungen von Turnierwochen mit Seed 0.

| Gruppe | ATP n | ATP Abweichung [95-%-KI] | WTA n | WTA Abweichung [95-%-KI] |
|---|---:|---|---:|---|
| Wechsel, 0–48 h | 44 | −7,5 [−22,9, +7,1] | 41 | +1,1 [−11,9, +13,5] |
| Davon andere Stadt | 41 | −8,2 [−25,0, +7,5] | 33 | +1,2 [−14,4, +15,6] |
| Wechsel, >48 bis 96 h | 598 | +2,4 [−0,9, +5,8] | 362 | −2,0 [−6,9, +2,8] |
| Gleiches Turnier und Ort, 0–48 h | 6.689 | +0,05 [−0,52, +0,60] | 5.461 | +0,30 [−0,25, +0,87] |

Alle 85 kurzfristigen Wechsel betrafen ein anderes Turnier, davon 74 auch einen anderen Ort.
In keiner Partie trafen zwei erkannte kurzfristige Wechsler aufeinander. Auf ATP standen
23 Siege 26,31 erwarteten gegenüber, auf WTA 28 Siege 27,55 erwarteten. Gegenüber längerer
Pause beim Wechsel betrug die Differenz auf ATP −9,9 [−25,9, +4,9] und auf WTA +3,1
[−10,6, +17,0] Punkte. Gegenüber derselben kurzen Pause ohne Wechsel waren es −7,6
[−23,0, +7,7] und +0,8 [−13,0, +13,9] Punkte.

Die Abstände sind Näherungen. Von allen Wechseln unabhängig vom Abstand fehlten auf ATP
3.814 von 8.950 und auf WTA 4.077 von 8.027 Zeitpaaren. Wer gar nicht antritt, fehlt ebenfalls.
Die ATP-Abweichung ist unsicher und auf WTA nicht zu sehen. Kein belastbarer Hinweis auf einen
gemeinsamen Marktfehler. Keine Änderung des Modells oder der Annahmeregel.

### Sechs Jahre vor dem Holdout (#141)

[Festlegung](https://github.com/DanielD0304/tennis-market-efficiency/issues/141) und Auswertung
am 20.12.2026 mit `ac26f74`, Daten und Prüfsummen wie #137.
`python -m src.evaluation.switch48 --six-years --csv docs/experiments/switch-141.csv`
(bei Wiederholung neuer Pfad), 51,7 CPU-Sekunden, 1,4 GB Spitze.
[Definitionen](DETAILS.md#sechs-jahre-vor-dem-holdout-141) und [Aggregate](experiments/switch-141.csv).
Die 20 Kontrollzeilen 2021–2024 stimmen in allen ursprünglichen Spalten exakt mit #139 überein.

Haupttour, Turnier- oder Ortswechsel in höchstens 48 geschätzten Stunden. Abweichung der
Siegquote von der fairen Marktprognose in Prozentpunkten, 95-%-Intervalle aus 2.000 Ziehungen
von Turnierwochen, Seed 0. Rein deskriptiv, kein Training und keine Modellentscheidung.

| Zeitraum | ATP Siege / n | ATP Abweichung [95-%-KI] | WTA Siege / n | WTA Abweichung [95-%-KI] |
|---|---:|---|---:|---|
| 2019–2024 | 35 / 62 | −3,5 [−16,0, +7,7] | 33 / 54 | −3,0 [−15,6, +9,6] |
| 2019–2021 | 19 / 31 | +3,2 [−11,4, +16,2] | 15 / 25 | −3,2 [−20,5, +17,0] |
| 2022–2024 | 16 / 31 | −10,3 [−28,3, +8,1] | 18 / 29 | −2,9 [−20,9, +13,7] |
| Spät minus früh | | −13,5 [−36,4, +9,9] | | +0,3 [−27,8, +23,9] |

Insgesamt waren auf ATP 37,19 und auf WTA 34,64 Siege erwartet. Bei zusätzlichem Ortswechsel
lagen 59 ATP- und 46 WTA-Fälle vor (−3,8 bzw. −3,7 Punkte). Von allen erkannten Wechseln
ohne Zeitgrenze fehlten auf ATP 5.094 von 12.203 und auf WTA 5.545 von 10.892 Zeitpaaren.
Unterschiedliche Abdeckung und die Pandemie in der ersten Hälfte erschweren den Vergleich.
Der Rückgang auf ATP bleibt unsicher, auf WTA ist kein entsprechendes Muster erkennbar.
Die Auswertung kann weder eine Zunahme der Belastung noch einen Marktvorteil belegen.

### WTA-Rang von nach dem Turnier (#179)

Datenprüfung und Bericht vom 27.12.2026. TennisMyLife trägt bei einigen WTA-Turnieren die Rangliste ein, die erst nach
dem Turnier erschien. Das Ergebnis steckt dann schon im Merkmal. Der Build nimmt den WTA-Rang jetzt aus der
tennis-data-Zeile desselben Matches, ohne Gegenstück aus dem letzten früheren Match (Regel in `DETAILS.md`).

Neubau ohne Netz aus denselben Rohdaten wie bei #170, vorher der Endstand von #170 (`03a6bb070353`), nachher
`ebbbe9b20763` (bytegleich mit `589c58b` und `4f7afbf`). 401 bis 459 CPU-Sekunden, 4,0 GB Arbeitsspeicher in der Spitze. `data/matches.csv` ist nicht neu gebaut.

**Betroffen sind neun Turniere mit 366 der 1.284 WTA-Haupttour-Matches**, die TennisMyLife und tennis-data gemeinsam
führen. Anteil gleicher Ränge in beiden Quellen, zwei je Match:

| Turnier 2026 | Matches | gleicher Rang |
|---|---:|---:|
| Iasi | 31 | 2 % |
| Prag | 31 | 5 % |
| Hamburg | 31 | 8 % |
| Queen's | 26 | 10 % |
| 's-Hertogenbosch | 31 | 11 % |
| Athen | 31 | 11 % |
| Wimbledon | 127 | 12 % |
| Osaka | 31 | 13 % |
| Ningbo | 27 | 39 % |
| Toronto (kein Fehler, siehe unten) | 95 | 38 % |
| alle übrigen seit Juni | | über 96 % |

- **Toronto zählte im Issue zu Unrecht mit.** TennisMyLife führt dort die Liste vom Montag nach dem Start am Sonntag,
  tennis-data die der Vorwoche. Der Rang im Datensatz ist dort jetzt eine Woche älter als nötig, aber kein Blick in die
  Zukunft. Eine Ausnahme dafür gibt es nicht.
- **Was sich ändert:** 2.247 Ränge der WTA seit Juni 2026, davon 831 direkt bei TennisMyLife. Die übrigen 1.416 stehen
  bei Matches aus ESPN und den Märkten, die ihren Rang vom vorigen Match erben (Haupttour 296, Challenger 465, ITF 655).
  Dazu kommen Rang-Punkte. ATP und Dev-Fenster bleiben gleich. Vor Juni ändert sich eine Zelle: Danka Kovinics Punkte bei
  Roland Garros stammten ebenfalls von TennisMyLife und sind jetzt leer.
- **Zeitprobe ohne Rangliste** (nach dem 08.06.2026 liegt keine datierte vor): Von den Spielerinnen mit mindestens drei
  Siegen in einem Turnier stehen beim nächsten Turnier 68 % besser als bei diesem (n = 90). Bis Mai waren es 67 %
  (n = 98), mit den alten Rängen ab Juni nur 46 %, weil ein Teil der Verbesserung schon im Turnier selbst stand.
- **tennis-data als Quelle:** Bis zum 08.06.2026 passt jedes der 26 WTA-Turniere zu einer Liste von spätestens einem Tag
  nach dem Start. Danach bringen eigene Siege in keinem Turnier Punkte im selben Turnier. Zwei Schwächen bleiben: In
  Cincinnati (Start am Donnerstag) gilt die Liste vom Montag danach, ohne eigene Ergebnisse, und im Finale der US Open
  steht Sabalenka mit Rang 2 statt 1.
- **Billie Jean King Cup:** 37 Matches ohne Gegenstück. 69 Ränge kommen aus einem früheren Match, 22 davon sind älter als
  90 Tage, 5 bleiben leer.
- **ATP:** Haupttour, Qualifikation und Challenger führen die Liste vom Turnierstart (177 Turniere bis zum 08.06.2026).
  Ausnahme ist der United Cup mit der Liste drei Tage nach dem Start. Auf der Haupttour stimmen je Turnier mindestens
  85 % der Ränge mit tennis-data überein, bei Challengern zeigen auch Punktesprünge nach dem 08.06. nichts Verspätetes.

**Bericht 2026 für die WTA** (Code `589c58b`, Haupttour mit scharfem Preis, jährlicher Refit, Befehl wie bei
[#41](#markt-namen-über-dasselbe-match-41)). 2026 ist verbraucht (#86), davon hängt keine Entscheidung ab. Vorher ist der
Lauf mit dem Endstand von #41, er unterscheidet sich von dem nach #170 nur in 14 Rängen aus ITF-Matches. Das Modell lernt
hier nur bis Ende 2025, die Änderung wirkt also allein über den Rang im vorhergesagten Match.

| Match für Match | n | Gap vorher | Gap nachher | Differenz je Match | 95-%-KI |
|---|---:|---:|---:|---:|---|
| WTA 2026 | 2.391 | +0,0082 | +0,0083 | +0,00007 | [−0,00002, +0,00019] |
| davon Turniere ab 08.06. | 1.265 | +0,0089 | +0,0090 | +0,00013 | [−0,00004, +0,00034] |
| davon die neun Turniere | 363 | +0,0077 | +0,0082 | +0,00048 | [−0,00010, +0,00082] |

Der Gap wird etwas größer, wie es zu erwarten ist, wenn ein Blick in die Zukunft wegfällt. Nachweisbar ist das nicht: Die
Differenz liegt unter der Rauschgrenze von 0,0007, die Intervalle enthalten null (Block-Bootstrap über Turniere, 2.000
Ziehungen, Seed 0, lokales Skript). Von 447 Matches mit geändertem Rang ändert sich die Prognose in 193, höchstens um 2,7
Prozentpunkte. In den 1.944 übrigen ist sie bis auf die letzte Stelle gleich. Der Vorbehalt gegen die WTA-Zahlen ab Juni
2026 entfällt damit. Aufwand 153 CPU-Minuten, 4,4 GB. Nicht gemessen ist die Wirkung auf Fits, die 2026 mitlernen.

Nebenbefunde zu Punkten, Entry-Codes und Halle bei TennisMyLife stehen in #183.

### Rang aus der Zukunft (#170)

Datenprüfung vom 26.12.2026: Neubau ohne Netz aus denselben Rohdaten wie bei #41 (`src.update_data.update(full=True)`,
Downloads deaktiviert, `PYTHONHASHSEED=0`), vorher der Endstand von #41 (`8f29fe2`), nachher `9c6bfd1`. SHA-256 der CSV
`c0e0d5e36c7e` und `03a6bb070353`, 385 CPU-Sekunden, 4,0 GB Arbeitsspeicher in der Spitze. `data/matches.csv` ist nicht
neu gebaut.

ESPN, Kalshi und Polymarket nennen keinen Rang. Für ihre Matches nimmt der Build den letzten aus einem früheren Match des
Spielers. Gab es keinen, nahm er bis jetzt den ersten späteren. Das traf 227 Ränge von 25 Spielern, im Median 47 und
höchstens 160 Tage nach dem Match (das Issue nennt 283, gezählt vor den Aliasen aus #41). Sie bleiben jetzt leer.

| Matches aus ESPN und Märkten seit Juni 2026 | Ränge (zwei je Match) | aus der Zukunft | fehlen vorher | fehlen nachher |
|---|---:|---:|---:|---:|
| ATP ITF | 40.238 | 198 | 34,6 % | 35,1 % |
| ATP Challenger | 4.756 | 15 | 5,8 % | 6,1 % |
| WTA ITF | 34.106 | 14 | 32,9 % | 32,9 % |
| WTA Challenger | 3.134 | 0 | 2,4 % | 2,4 % |
| Haupttour (ATP und WTA) | 1.392 | 0 | 1,7 % | 1,7 % |

- Beide Stände haben 678.158 Zeilen und unterscheiden sich nur in diesen 227 Feldern, der früheste Tag ist der 02.06.2026.
- Das Dev-Fenster 2021–2024 bleibt samt Training gleich, ein Walk-forward wurde deshalb nicht gerechnet. Auf der Haupttour
  ändert sich keine Zeile. Ein Fit ab Juli 2026 sieht die 227 Zeilen aber im Training, Prognosen danach können sich
  minimal verschieben. Das ist nicht gemessen.

**Ränge von nach dem Turnier in der Quelle (#179, am 27.12.2026 behoben).** Bei der Gegenprüfung fiel auf, dass TennisMyLife
bei einigen WTA-Turnieren eine Rangliste einträgt, die erst nach dem Turnier erschien. Charleston 2026 (Start 30.03.) stimmt zu
92 % mit der Liste vom 13.04. überein und zu 17 % mit der vom Turnierstart. In Wimbledon steht bei allen 24 Spielerinnen
mit abweichendem Rang, bei denen sich das entscheiden lässt, der spätere (Siegerin Noskova: 7 statt 12). Bei der ATP gibt
es das Muster nicht. Umfang, Korrektur und Bericht stehen [oben](#wta-rang-von-nach-dem-turnier-179).

Dev ist nicht betroffen: Dort kommt der Rang aus Sackmann. In den 484 Turnieren der Haupttour 2021–2024 mit mindestens 16
Spielern stimmen über 99,9 % der Ränge mit der Liste von spätestens einem Tag nach dem Turnierstart überein (Start am
Sonntag, Liste vom Montag).

**Andere Ergänzungen.** Turnierstufe, Belag und Halle/Freiluft sucht der Build über Wörter im Turniernamen und den Ort,
dort gewinnt der neueste Eintrag. Das Level kommt vom Turnier mit dem nächsten Termin im Kalenderjahr. Verglichen ist der
Wert mit dem, den nur die Einträge bis zum Matchtag ergeben:

| Feld | Abfragen | bis zum Matchtag kein Eintrag | anderer Wert |
|---|---:|---:|---:|
| Level | 1.370 | 0 | 0 |
| Turnierstufe | 473 | 26 | 24 |
| Belag | 41.813 | 0 | 2.539 |
| Halle/Freiluft, nur 2021–2024 | 225.449 | 45.118 | 1.391 |

Keiner dieser Werte verrät ein Ergebnis, Belag und Halle stehen vor dem Turnier fest. Falsch werden sie, wenn ein Wort im
Namen ein anderes Turnier trifft. Wie viele falsch sind, ist damit nicht gezählt. Nur frühere Einträge zuzulassen wäre
keine Lösung: Meist fehlt dann der Wert, und bei der WTA in Hamburg, Nottingham und Sao Paulo stimmt der Belag der 42
Matches vor dem Hauptfeld nur, weil auch der ein bis drei Tage spätere Turnierstart zählt.

- **Belag (#75):** 2.318 der 2.539 Zeilen heißen „ATP Challenger …“. Sie bekommen den Belag des neuesten Turniers mit dem
  Wort „Challenger“ im Namen, derzeit Bangkok (14.12.2026, Hard).
- **Halle/Freiluft (#180):** Bei 7.621 Zeilen aus 2021–2024 hängt das Merkmal `indoor` am späteren Eintrag. Alle
  Haupttour-Matches mit Quote haben ihren Wert direkt aus tennis-data, betroffen ist nur das Training.
- **Nationalität (#181):** Die Spielerliste mit dem heutigen Stand gilt rückwirkend. Auf der WTA-Haupttour 2021–2024 weicht
  der Heimvorteil dadurch in 60 Matches von Sackmanns Match-Zeile ab, fast immer bei Daria Kasatkina.

### Quoten am falschen Match (#83)

Datenprüfung vom 24. und 25.12.2026. Neubau ohne Netz aus denselben Rohdaten wie bei #40 (Stand vorher `fd62b621a974`,
nachher `7c10abd8e2f2`). Die Regel steht in `DETAILS.md` unter „Neuauflagen“, die Wirkung auf den Gap in
[`BASELINE.md`](BASELINE.md#wirkung-von-83).

**Ursache.** Das Zeitfenster zu Sackmann reicht 16 Tage. Spielte dieselbe Paarung darin zweimal, nahm der Abgleich das
erste Match. Beispiel: Li – Stephens spielten in Auckland (Start 30.12.2024) und eine Woche später in Hobart. Auckland
trug den Spieltag aus Hobart, Hobart hatte keine Quote. Von den tennis-data-Zeilen mit mehreren Kandidaten (ATP 719,
WTA 477) landeten 468 und 285 am falschen Match.

| | ATP vorher | ATP nachher | WTA vorher | WTA nachher |
|---|---:|---:|---:|---:|
| Matches mit Bet365-Quote seit 2015 | 29.575 | 30.008 | 27.900 | 28.188 |
| Haupttour 2021–2024 mit scharfem Preis | 10.390 | 10.536 | 9.649 | 9.764 |
| Spätere Runde an einem früheren Tag | 219 | 1 | 115 | 0 |
| Spieltag über 15 Tage nach Turnierstart | 18 | 5 | 17 | 0 |

- **Unabhängige Kontrolle:** Der Weltranglistenplatz aus tennis-data dient der Regel nicht. Er stimmt bei neuen
  Zuordnungen für beide Spieler in 98,2 % (ATP, 455) und 95,7 % (WTA, 279) der Fälle mit Sackmann überein, bei
  unveränderten in 98,2 % und 96,8 %, bei aufgelösten in 29 % (38 Fälle).
- tennis-data führt keine Qualifikation. Vorher trugen trotzdem 40 Qualifikationsspiele der Haupttour eine Quote, jetzt
  keines.
- Haupttour 2021–2024: 282 Matches bekommen eine Quote (ATP 160, WTA 122), 20 verlieren eine falsche, bei 4 wechselt
  sie. Vor Juni 2026 kommt keine Zeile hinzu und keine fällt weg, dort ändern sich nur Quoten und Spieltage.
- Ab Juni 2026 kommen 207 Matches hinzu, die bisher als Duplikat der ersten Begegnung wegfielen, 11 Duplikate gehen.
- Übrig bleibt ein Fall mit falscher Reihenfolge (Challenger Neapel, 24.03.2026). Die 5 späten Spieltage sind die US
  Open 2026, deren Start dort ab der Qualifikation zählt.
- Der Neubau ist wiederholbar: `PYTHONHASHSEED` 0 und 3 ergeben auf beiden Touren dieselben Zeilen in derselben
  Reihenfolge. Die Bauzeit ist unverändert (rund 150 CPU-Sekunden für ATP, 130 für WTA).

**Falsche Quoten in der Quelle.** Die beiden Beispiele aus dem Issue (Tour Finals 14.11.2025, Shanghai 12.10.2026) stehen
schon in der Datei von tennis-data falsch. Verglichen mit Kalshi und Polymarket eine Stunde vor Beginn (4.429 Matches ab
29.09.2025, beide Märkte stabil und einig) liegt der Abstand der Siegchance im Median bei 0,007 und in 99,5 % der Fälle
unter 0,053. Bei 7 Matches sind es mehr als 0,15, ihre Quoten werden geleert:

| Match | Siegchance laut tennis-data | Kalshi und Polymarket |
|---|---:|---:|
| Tour Finals RR, 14.11.2025: Auger-Aliassime – Zverev | 0,81 | 0,39 |
| Madrid R32, 25.04.2026: Osaka – Kalinina | 0,97 | 0,58 |
| Madrid R64, 26.04.2026: Tsitsipas – Bublik | 0,82 | 0,37 |
| Madrid QF, 29.04.2026: Fils – Lehecka | 0,80 | 0,62 |
| Madrid QF, 30.04.2026: Zverev – Cobolli | 0,90 | 0,68 |
| Wimbledon SF, 10.07.2026: Zverev – Fery | 0,16 | 0,86 |
| Shanghai R32, 12.10.2026: Bergs – Alcaraz | 0,92 | 0,08 |

Angegeben ist die Chance des späteren Siegers. Bis auf diese 7 Zeilen gleicht der endgültige Stand dem gemessenen.

- **Richtung:** In 6 der 7 Fälle gibt tennis-data dem späteren Sieger eine zu hohe Chance. Solche Quoten lassen den Markt
  besser aussehen, als er war. Auf den Vorhersagen aus „Wirkung von #40 und #76“ (2025–2026) sinkt der ATP-Gap ohne die
  3 betroffenen Matches mit scharfem Preis von +0,00920 auf +0,00895, WTA bleibt gleich.
- **Grenze:** Vor Herbst 2025 fehlt ein unabhängiger Preis. Dort können vergleichbare Fehler stehen, bei gleicher
  Häufigkeit ein bis zwei je 1.000 Matches. Die Abweichung vom eigenen Modell taugt nicht als Beleg, weil das dem Modell
  helfen würde.
- **Späte Kurse:** tennis-data hat keinen Zeitstempel. 6.119 Preise der Betfair Exchange weichen höchstens 0,067 vom
  Durchschnitt derselben Zeile ab, Betfair allein ist also nicht auffällig. Spätkurse, die alle Anbieter einer Zeile
  betreffen, fallen so nicht auf. Die vier Fälle aus Madrid 2026 sehen danach aus, belegt ist es nicht.
- **Gleiche Quoten bei zwei Matches eines Turniers:** Jede tennis-data-Zeile hängt an höchstens einem Match und umgekehrt.
  Gleiche Quoten von Pinnacle, Bet365 und das gleiche Maximum haben seit 2015 trotzdem 28 ATP- und 16 WTA-Paare. Das ist
  fast immer Zufall durch gerundete Quoten. Mit gemeinsamem Spieler sind es 5 und 1, auf ATP mehr als erwartet
  (1,1 statt 0,3 je 10.000 Paare). Darunter sind die Tour Finals 2025 und zwei Fälle im Dev-Fenster, bei denen auch der
  Durchschnitt gleich ist (Giron, Melbourne 2021; Maria, Rabat 2023). Welches der beiden Matches dort die fremde Quote
  trägt, ist nicht belegbar, sie bleiben stehen.

### Doppelte Markt-Zeilen (#40)

Datenprüfung vom 24.12.2026: Neubau ohne Netz aus denselben Rohdaten wie bei #41 (`src.update_data.update(full=True)`,
Downloads deaktiviert), vorher `1c1d9c9` (in `src/sources` gleich `main` vom 24.12.), nachher mit dem zweiten Abgleich
der Markt-Zeilen. SHA-256 der CSV `ea4cf1389724` und `fd62b621a974`.

| | vorher | nachher |
|---|---:|---:|
| Matches | 678.215 | 678.173 |
| davon mit Quote | 57.716 | 57.716 |
| Paare mit gleichem Tag, gleichem Gegner und verträglichem Namen seit 01/2026 | 116 | 82 |
| davon mit einer Markt-Zeile | 34 | 0 |

- Weg sind 42 Zeilen, alle aus Kalshi (8) oder Polymarket (34) und alle ab Juni 2026. Zu jeder gibt es im neuen Stand
  das Gegenstück, einzeln geprüft. 6 Matches bekommen dabei ihren echten Spieltag, 1 Kalshi-Zeile einen anderen Rang.
- Der Neubau ist nicht exakt wiederholbar: Zwei Läufe mit gleichem Code, aber anderem `PYTHONHASHSEED` unterscheiden
  sich in 2 Zeilen ab Juni 2026, weil `MatchIndex.find` in der Reihenfolge einer Menge sucht (behoben mit #83). Die Zahlen
  darüber zur Wirkung stammen deshalb aus einem Vergleich mit gleichem Startwert (Daten ab 2025).
- Die übrigen 82 Paare sind echte Neuauflagen: beide aus Sackmann, mit verschiedenem Ergebnis.
- Vor Juni 2026 ist jede Zeile gleich. Das Dev-Fenster 2021–2024 und die Annahmen darauf ändern sich also nicht. Ein
  Walk-forward wurde deshalb nicht gerechnet: 42 von 678.173 Zeilen liegen weit unter dem, was die Rauschgrenze zeigt.
- Nicht erfasst: Matches, deren Spieltag schon falsch im Datensatz steht (gefunden: Genua, 21.09.2026). Ursache war #83, die
  Dublette ist dort behoben.

### ITF-Abdeckung nach Runden (#160)

Diagnose vom 26.12.2026 auf dem Neubau `8f29fe2` aus dem nächsten Abschnitt (678.158 Partien, Märkte bis 27.11.2026). Kein
Match entfernt, keine Runde in den Datensatz übernommen, keine Modellentscheidung.

```bash
python -m src.odds.rounds                 # Regeltexte von Kalshi, einmalig, etwa 80 Sekunden
python -m src.sources.round_audit --matches <csv> --output <freier-pfad>
```

**Ergebnis: Der Zuwachs seit Juni 2026 ist fast ganz Qualifikation, das Hauptfeld ist so groß wie im Vorjahr.** Das
Sackmann-Archiv führt bei ATP-ITF in keinem Jahr seit 2019 eine Qualifikation, bei WTA-ITF nur bis 2024. Die Märkte bieten sie
an. Matches vom 01.06. bis 15.11.:

| Tour | Jahr | gesamt | Hauptfeld | Qualifikation | unklar | doppelt? |
|---|---|---:|---:|---:|---:|---:|
| ATP | 2023 | 9.914 | 9.914 | 0 | 0 | 0 |
| ATP | 2024 | 10.269 | 10.269 | 0 | 0 | 0 |
| ATP | 2025 | 10.138 | 10.138 | 0 | 0 | 0 |
| ATP | 2026 | 19.261 | 10.415 | 8.515 | 323 (1,7 %) | 8 |
| WTA | 2023 | 15.319 | 9.178 | 6.141 | 0 | 0 |
| WTA | 2024 | 18.942 | 10.227 | 8.715 | 0 | 0 |
| WTA | 2025 | 9.960 | 9.960 | 0 | 0 | 0 |
| WTA | 2026 | 16.340 | 9.747 | 6.265 | 311 (1,9 %) | 17 |

Bei der WTA fehlen darin 52 Matches des Billie Jean King Cup, die im Datensatz fälschlich als ITF stehen. Nach Quelle 2026:
Kalshi führt 10.005 (ATP) und 9.275 (WTA) Matches im Hauptfeld, 4.890 und 4.538 in der Qualifikation. Von den nur bei
Polymarket geführten Matches sind 3.625 von 3.745 (ATP) und 1.727 von 1.804 (WTA) Qualifikation.

Unklarer Anteil je Monat 2026:

| | 06 | 07 | 08 | 09 | 10 | 11 (bis 15.) |
|---|---:|---:|---:|---:|---:|---:|
| ATP | 1,6 % | 1,3 % | 2,5 % | 1,2 % | 1,4 % | 2,6 % |
| WTA | 1,6 % | 2,5 % | 4,4 % | 0,6 % | 1,8 % | 0,7 % |

**Verfahren.** Kalshi nennt die Runde im Regeltext, `history.py` speichert sie nicht. Auch Qualifikationsspiele heißen dort
„Round of 32“ oder „Round of 16“, die Bezeichnung allein trennt also nicht. Den Unterschied macht der Turnierbaum rückwärts ab
dem Viertelfinale (Regeln in `src/sources/round_audit.py`). Zeilen nur von Polymarket folgen dem nächsten Match des Siegers.

**Prüfung 1, Archiv.** Verglichen sind 217 Turniere vom 13.04. bis 07.06.2026, von denen das Archiv mindestens 20 Matches
mit gleichen Namen führt. Den Zeitraum begrenzen die Quellen: ITF gibt es bei Kalshi erst ab dem 11.04.2026, das Archiv endet
mit den Turnieren vom 01.06.2026. Das Modul gibt Zahl und Zeitraum mit aus.

| abgeleitet | im Archiv mit derselben Runde | mit anderer Runde | nicht gefunden |
|---|---:|---:|---:|
| Hauptfeld | 5.743 | 0 | 457 |
| Qualifikation | – | 1 | 5.577 |
| unklar | 320 (alle R16 oder R32) | – | 320 |

Von den Hauptfeld-Matches findet der Vergleich 93 %, der Rest sind meist abweichende Schreibweisen. Von den als Qualifikation
eingestuften steht genau eins im Archiv: Beide Spieler trafen sich in Louny am 11.05. in der Qualifikation und am 13.05. noch
einmal im Hauptfeld.

**Prüfung 2, öffentliche Tableaus nach Juni** (coretennis.net, abgerufen am 26.12.2026). Zehn zufällig gezogene Turnierwochen,
je Tour eine pro Monat von Juli bis November (Startwert 160, nur Wochen ab 20 Zeilen): 544 von 544 dort gefundenen Matches
stimmen in der Klasse, 307 von 307 im Hauptfeld auch in der Runde. In 13 gezielt gewählten schwierigen Wochen (viele unklare
Zeilen, 48er-Felder) stimmen 658 von 658 eingeordneten. Von 157 dort unklar gebliebenen sind 61 Hauptfeld und 96 Qualifikation.
Es ist nur eine Quelle, eine zweite war nicht erreichbar.

**Prüfung 3, Gegenprobe für Polymarket.** Diese Zeilen haben keine Bezeichnung, die Archivprüfung erreicht sie nicht. Versteckt
man ein zufälliges Zehntel der Kalshi-Matches (Startwert 160) und ordnet sie nach derselben Regel ein, landen 4 von 2.685
Hauptfeld-Matches in der Qualifikation und 4 von 1.505 Qualifikationsspielen im Hauptfeld. 206 und 101 werden unklar, darunter
alle Finale.

**Neue Namen bei gleicher Abdeckung** (Nachtrag zu #41, dessen Kennzahl unverändert bleibt). Neu heißt: im Fenster zum ersten
Mal im Datensatz. In den Zeilen mit „erster Auftritt“ fehlt die ITF-Qualifikation in allen Jahren, auch in den Jahren davor:

| | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|
| ATP, alle Matches (Maß aus #41) | 495 | 387 | 403 | 408 | 2.152 |
| ATP, erster Auftritt im ITF-Hauptfeld | 478 | 376 | 379 | 398 | 394 bis 483 |
| ATP, erster Auftritt bei Challenger oder Haupttour | 17 | 11 | 24 | 10 | 102 |
| WTA, alle Matches (Maß aus #41) | 861 | 535 | 679 | 247 | 943 |
| WTA, erster Auftritt im ITF-Hauptfeld | 417 | 306 | 311 | 464 | 296 bis 336 |
| WTA, erster Auftritt bei Challenger oder Haupttour | 5 | 4 | 4 | 10 | 72 |

- Die Spanne 2026 kommt von den unklaren und möglicherweise doppelten Matches: einmal weggelassen, einmal mitgezählt.
- Im ITF-Hauptfeld gibt es damit keinen auffälligen Anstieg neuer Namen. 1.568 der 2.152 neuen ATP-Namen haben im Fenster nur
  ITF-Qualifikation gespielt, 607 der 943 bei der WTA.
- Das Ziel aus #41 (höchstens das 1,3-Fache der Vorjahre) bleibt nach seinem eigenen Maß verfehlt.
- **Offen:** der Anstieg bei den Challengern. Bei der ATP treten 91 dieser Namen erstmals an einem Sonntag auf, also in der
  Challenger-Qualifikation, die das Archiv auch früher führte. Mit der ITF-Abdeckung ist das nicht erklärt (#176). Bei der WTA
  sind 37 der 72 aus dem Billie Jean King Cup (#177).

**Grenzen.**
- Der Turnierbaum benutzt spätere Matches. Die Klasse taugt nur für die Rückschau und nicht als Merkmal.
- „Doppelt?“ ist ein Verdacht (zwei Quellen, ein Spieler gleich, der andere ähnlich). Unter zwei ganz verschiedenen Namen bleibt
  ein Match unerkannt, bekannt ist eins (Kayseri, Kostenko/Diatlova, siehe #41).
- 24 Matches bei Polymarket („ITF M15 Hurghada 6 Men“, 24. und 25.08.2026) sind Damen-Matches und zählen hier als ATP
  (#177).
- Auch das Hauptfeld ist nicht deckungsgleich: Zeilen aus Märkten haben keine Scores (#44) und seltener Ränge (#45).
- Seit Juni 2026 stehen Qualifikationsspiele im Datensatz, die es bei ATP-ITF davor nie gab. Das betrifft Elo und die Zahl
  bisheriger Matches. Ob es den Gap ändert, ist nicht gemessen (#175).

Aufwand: 83 CPU-Sekunden, Spitzenspeicher 695 MB.

### Markt-Namen über dasselbe Match (#41)

Datenprüfung vom 25.12.2026, Nachtrag zum nächsten Abschnitt. Zwei Neubauten ohne Netz aus denselben Rohdaten
(`src.update_data.update(full=True)` ab 2015, `PYTHONHASHSEED=0`), vorher `e6482eb` (Stand nach #83), nachher `8f29fe2`.
Auf beiden `python -m src.sources.identity_audit --matches <csv> --cutoff 20260601 --output <freier-pfad>`.

**Ursache.** Von 190 am 22.12.2026 geprüften getrennten Schreibweisen waren 110 nur gesperrt, weil Kalshi und Polymarket
dasselbe Turnier verschieden nennen („M15 Bastad“, „ITF M15 Båstad Men“). Das galt als Widerspruch. Jetzt ist dasselbe
Match bei zwei Quellen der Beleg (Regel in `DETAILS.md`), dazu kommen 48 neue Einträge in `src/sources/aliases.csv`.

**Kontrolle am Sieger**, den die Regel nicht kennt. Gezählt sind Tage, an denen Kalshi und Polymarket gegen denselben Gegner
genau je einen Spieler führen, aber verschieden geschrieben:

| Abweichung der Namen | Paare ATP + WTA | verschiedene Sieger |
|---|---:|---:|
| nur Schreibung, Reihenfolge, fehlender Namensteil oder gleicher Nachname | 3.230 | 0 |
| nur irgendein gemeinsamer Namensteil (die Regel verlangt dafür zwei Tage) | 155 | 2 |
| kein gemeinsamer Namensteil (meist zwei verschiedene Spieler) | 193 | 97 |

**Wirkung auf die Daten:**

| | ATP vorher | ATP nachher | WTA vorher | WTA nachher |
|---|---:|---:|---:|---:|
| Neue Namen 01.06.–15.11.2026 | 2.293 | 2.152 | 1.082 | 943 |
| davon mit mindestens 5 Matches | 503 | 438 | 204 | 152 |
| neue Namen im selben Zeitraum 2024 / 2025 | 403 / 408 | | 679 / 247 | |
| Historien (≥ 50 Matches) mit Ende 01.–20.06.2026 | 21 | 18 | 37 | 34 |
| dieselbe Zahl 2024 / 2025 | 18 / 23 | | 25 / 30 | |
| Etablierte Spieler, die nach dem 07.06.2026 fehlen (¹) | 27 | 20 | 33 | 22 |
| dieselbe Zahl 2025 | 17 | | 20 | |
| Verdacht auf doppelt geführte Matches (²) | 157 | 28 | 64 | 22 |

(¹) Mindestens 50 Matches insgesamt, mindestens 10 vom 01.01. bis 07.06., keines vom 08.06. bis 15.11. (²) Gleicher Gegner,
gleicher Ausgang, höchstens ein Tag Abstand, passender Turniername, eine Zeile aus einem Markt, gemeinsamer Namensteil.

- 678.369 Partien vorher, 678.158 nachher. Zu jeder der 369 entfallenen Zeilen gibt es ein Gegenstück. Bei 153 davon
  (Sackmann und TML) ist es dasselbe Match, jetzt mit dem echten Spieltag statt des Turnierstarts.
- **Vor 2025 ist jede Zeile gleich**, das Dev-Fenster 2021–2024 und die Annahmen darauf bleiben also bestehen. 2025 ändern
  sich vier Zeilen (drei Spieltage, einmal kommen Quoten dazu).
- Kein Blick in die Zukunft: Lässt man alle Zeilen nach einem Stichtag weg, tauscht Sieger und Verlierer oder mischt die
  Reihenfolge, bleibt jede Zuordnung gleich (118.351 Markt-Zeilen, Stichtage 31.05., 03.07. und 10.09.2026).
- Eine Gegenprüfung aller 238 umbenannten Paare des ersten Stands fand keine nachgewiesene Verwechslung zweier Personen im
  Datensatz, aber ein falsches Ziel (Amr Elsayed, per Alias behoben) und fünf Paare, die sich lokal nicht klären lassen.

**Aliase aus dem Rückblick.** Die Notiz vom 21.12.2026 in #41 rät von einer im Rückblick erzeugten Aliasliste ab. Die 48
Einträge sind so entstanden, weil die Regel nur nach vorn wirkt und Schreibweisen aus TML und ESPN nicht erreicht. Sie legen
fest, wer jemand ist, nicht wie ein Match ausging. Live stünde eine solche Zuordnung aber erst fest, nachdem jemand sie
eingetragen hat. Die Auswahl hat auch die Sieger verglichen, anders als die Regel: 45 von 79 Vorschlägen wurden aufgenommen,
bei ihnen nennen die Quellen in 558 gemeinsamen Matches denselben Sieger und in einem verschiedene (Dimitris Azoidis, gleiches
Geburtsdatum). Wegen des Siegers fiel kein Vorschlag heraus. Daniel hat die Aliase am 25.12.2026 bestätigt (`ROADMAP.md`).

Seit dem Review gelten die 48 Aliase im Code erst ab 2025 (`since`). Auf allen 825.670 Quellzeilen liefert diese Fassung
dieselben Namen wie `8f29fe2`, die Zahlen hier gelten also weiter. Vor 2025 trifft keiner von ihnen eine Zeile.

**Ziel aus #41 weiter verfehlt.** Höchstens das 1,3-Fache der Vorjahre wären bei den ATP-Namen rund 530. Schreibweisen
erklären den Rest nicht: 2.052 der 2.152 ATP- und 917 der 943 WTA-Namen stehen in keiner Reihenfolge der Namensteile in der
Spielerliste von Sackmann. Die meisten spielten nur
Qualifikation, die das Archiv vorher nicht führte (Abschnitt „ITF-Abdeckung nach Runden“, #160).

Offen: 33 Schreibweisen ohne ausreichenden Beleg, die meisten mit nur ein oder zwei gemeinsamen Matches, eine mit völlig
anderem Namen (Kateryna Diatlova / Lyubov Kostenko, vier gemeinsame Matches). Eigene Issues: #170 (Rang aus der
Zukunft), #171 (Spieler, die das Archiv doppelt führt), #172 (Stammdaten von Namensvettern).

**Marktvergleich.** Auf dem Dev-Fenster ist kein Walk-forward gerechnet, weil sich dort keine Zeile ändert. Das gilt auch für
die lange Historie ab 2005: Die neuen Aliase treffen dort nur Zeilen aus 2026, „J J Wolf“ steht schon in der richtigen
Schreibweise. Betroffen sind auf der Haupttour seit Juni 2026 484 von 3.436 Matches (ATP 219, WTA 265), in denen mindestens
ein Spieler jetzt eine andere Vorgeschichte hat.

Zur Einordnung ein Bericht für 2026 (Code `3b9c9f8`, Haupttour mit scharfem Preis, jährlicher Refit). 2026 ist verbraucht
(#86), davon hängt keine Entscheidung ab. Je Datenstand und Tour einmal
`python -m src.evaluation.backtest --start 2026 --end 2026 --tour <tour> --models market,elo2,gbdt --level all --gbdt-refit year --no-refresh --out <datei>`.
Scharfe Preise gibt es nur auf der Haupttour, deshalb ist die ausgegebene Hauptstichprobe auch mit `--level all` reine
Haupttour. Der Befehl selbst nennt für gbdt:

| Ausgabe des Befehls | n | Gap vorher | Gap nachher |
|---|---:|---:|---:|
| ATP 2026 | 2.474 | +0,0061 | +0,0063 |
| WTA 2026 | 2.391 | +0,0083 | +0,0082 |

Für die Differenz sind die beiden gespeicherten Vorhersagen Match für Match verglichen, über Spielerpaar, Turnier und Runde.
Je Tour fällt dabei ein Match heraus, in dem ein Spieler jetzt anders heißt:

| Match für Match | n | Gap vorher | Gap nachher | Differenz je Match | 95-%-KI |
|---|---:|---:|---:|---:|---|
| ATP 2026 | 2.473 | +0,0063 | +0,0064 | +0,0001 | [−0,0001, +0,0003] |
| davon ab Juni | 1.297 | +0,0065 | +0,0067 | +0,0002 | [−0,0001, +0,0006] |
| WTA 2026 | 2.390 | +0,0084 | +0,0082 | −0,0002 | [−0,0011, +0,0008] |
| davon ab Juni | 1.275 | +0,0082 | +0,0080 | −0,0002 | [−0,0017, +0,0013] |

**Kein messbarer Effekt auf den Gap.** Alle Differenzen liegen unter der Rauschgrenze von 0,0007, und alle Intervalle enthalten
null. Das Intervall ist ein Block-Bootstrap über Turniere (2.000 Ziehungen, Seed 0), gerechnet mit einem lokalen Skript.
Auf der ATP sind die Prognosen bis Mai identisch. Auf der WTA ändern sich fast alle leicht, weil vier Zeilen aus 2025 im
Training anders sind. Aufwand je Lauf 125 bis 179 CPU-Minuten, Spitzenspeicher 4,5 GB.

Aufwand des Neubaus: 649 CPU-Sekunden, Spitzenspeicher 4,0 GB.

### Markt-Namen und ITF-Touren (#41, #28)

Datenprüfung vom 21.12.2026. Getrennte Worktrees auf Basis von `cf2e4ed` und `129f2c1`.
Je ein Offline-Lauf von `src.update_data.update(full=True)` mit deaktivierten Downloads,
beiden Touren, allen Leveln und identischem Cache ab 2015 wie bei #46, hier mit beiden
Markt-Parquets bis 27.11.2026. `python -m src.sources.identity_audit --matches <csv> --cutoff 20260601 --output <freier-pfad>`
auf beiden Ständen. Die letzte Ergänzung zur Konfliktsperre wurde gegen den vollständigen
Marktimport des Neuaufbaus geprüft. Für 68.563 ATP- und 49.788 WTA-Zeilen blieben alle Felder
und das Zuordnungsprotokoll identisch. Die CSV erfasst den gesamten Zeitraum ab Juni. Für den Jahresvergleich
zählt der erste Auftritt vom 01.06. bis 15.11. einschließlich, mit Spieltag bzw. ersatzweise
Turnierstart. Die Spielanzahlen enden je Jahr am 15.11. Als „um den 10. Juni“ zählt hier
der letzte Einsatz vom 01.–20.06. bei mindestens 50 bisherigen Spielen. Das ursprüngliche
Fenster für die Enden ist im Issue nicht genau angegeben.

| Tour, Stand | Neu 2024 | 2025 | 2026 | Davon ≥5 Spiele 2026 | Enden 2024 / 2025 / 2026 |
|---|---:|---:|---:|---:|---|
| ATP vorher | 401 | 408 | 2.013 | 412 | 18 / 23 / 19 |
| ATP nachher | 403 | 408 | 2.295 | 504 | 18 / 23 / 21 |
| WTA vorher | 678 | 247 | 861 | 145 | 25 / 30 / 33 |
| WTA nachher | 679 | 247 | 1.083 | 203 | 25 / 30 / 37 |

Vorher 678.352, nachher 678.215 Partien. Im Ausgangsbestand finden sich für 67 der neuen
ATP- und 57 der neuen WTA-Namen überhaupt ältere Kandidaten. Das sind mögliche Treffer.
8 bzw. 1 Name kommen im Fenster ausschließlich in ausgeschlossenen Partien vor.
Bei 300 ATP- und 183 WTA-Schreibweisen lieferte die alte Vollnamen-Suche über den
Namensschlüssel eine andere, weder normalisierungsgleiche noch rotierte Schreibweise.
Davon bestehen 204 bzw. 107 nicht einmal `_same_player`. Darunter können Spitznamen sein.
Der Filter entfernt 376 Junioren-, 15 Doppel- und 8 Show-Märkte mit Sieger und bekannter Tour.

**Ziel aus #41 verfehlt.** Die strengere Regel verhindert falsche Verknüpfungen, trennt auch
echte Varianten und lässt mehr Namen offen. Nach dem Umbau haben 231 neue ATP- und 202 neue
WTA-Namen einen älteren Kandidaten, davon 96 bzw. 94 sogar mit denselben sortierten Namensteilen.
Eine bestätigte Identität folgt daraus allein nicht. Es gibt keinen Beleg für weniger fehlende Prognosen
im eingefrorenen Paper-Log. Ein Teil des Sprungs könnte an zusätzlichen Qualifikationsrunden
liegen. ATP ITF im selben Zeitraum vor der Korrektur 10.138 Matches 2025 und 19.240 im Jahr
2026, davon 18.847 ohne Rundenangabe. Von 1.954 neuen Namen mit ITF-Auftritt 2026 erscheinen
1.700 erstmals im ITF sonntags oder montags. Den tatsächlichen Rundenmix
zeigt der Abschnitt „ITF-Abdeckung nach Runden“ (#160).

**Kontrolle der zeitlichen Trennung.** Vergleich aller 65 CSV-Felder in Reihenfolge
(`csv.reader`, Turnierbeginn vor 2025) mit dem Aufbau von #46 ohne spätere Märkte.
Bei `cf2e4ed` weichen 1.448 Felder in 882 Zeilen ab, darunter 502 Namens- und
521 Geburtsdatumsfelder. Nach der Korrektur sind alle 548.139 Zeilen von 2015–2024
identisch mit dem marktfreien Kontrollbestand. Ein Dev-Vergleich gegen den alten Aufbau
mit rückwirkenden Markt-Aliasen würde Informationen aus 2025–2026 in die Basis übernehmen.
Daher kein Fit gegen diese Basis, kein Holdout-Test und keine Aussage über den Log Loss.

**Zuordnung in #28.** Auf gespeicherten Prognosen vom 27.10.2026 über
`timing.eligible_history` und `timing.link_predictions` je Tour 9.694 von 10.410 zuvor tourlosen
Polymarket-ITF-Märkten einer Tour zugeordnet und 9.511 mit einem Match verknüpft.
Im Ergebnisimport zusätzlich 9.428 Märkte mit Sieger vor dem Duplikatabgleich.
[Monatsfenster und Kontrolle mit ausgeblendeter Tour](https://github.com/DanielD0304/tennis-market-efficiency/issues/28#issuecomment-7915306598).
Keine Ertragsauswertung und keine Änderung der M4-Entscheidung.

### Zusätzliche Quellenspalten (#46)

Am 21.12.2026 je ein Neuaufbau mit `python -m src.update_data --full` ab 2015 in getrennten Worktrees
auf identischen lokalen Quellen. Für den Vergleich lieferte eine lokale Testhülle die gespeicherten
Dateien als HTTP-Antworten an den unveränderten CLI-Einstieg. Beide Touren und alle Level, je 62
Sackmann-, 7 TML- und 24 tennis-data-Dateien, ESPN-Tagescache bis 19.12.2026, ohne die optionalen
Markt-Parquets. Vier nicht vorhandene ESPN-Tagesdateien blieben in beiden Läufen leer.
Die Zeiten enthalten keine Netzwartezeit. Ein einzelner Lauf je Stand erlaubt keine belastbare
Aussage über den Einfluss des Schemas auf die Laufzeit.

| Stand | Spalten | Bytes | CPU-s | Sekunden verstrichen | Spitze privat in MiB | SHA-256-Präfix CSV |
|---|---:|---:|---:|---:|---:|---|
| `ebf6469` | 56 | 144.302.489 | 251,12 | 258,16 | 2.836 | `1adc9c523f3d` |
| `3c39dbe` | 65 | 156.749.152 | 128,66 | 132,63 | 2.836 | `aa161c24b318` |

Vorher und nachher 637.496 Zeilen. Paarweise mit `csv.reader` verglichen, alle ursprünglichen Felder
und die Reihenfolge stimmen überein. [Abdeckung je Feld, Tour und Level](https://github.com/DanielD0304/tennis-market-efficiency/issues/46).
Die zusätzlichen Spalten stehen am Ende. Auf den Haupttourzeilen mit Turnierbeginn 2021–2024
je Tour `prepare_matches(..., columns=MODEL_COLUMNS)` und anschließend
`gbdt_table(..., groups=DEFAULT_GROUPS[tour])` bei identischem Start 2021 mit und ohne die Spalten
verglichen. ATP 17.093 Zeilen × 164 Spalten, WTA 16.271 × 188.
In der optionalen Gruppe `entry` waren die Rangpunkte auf beiden Seiten in 16.863 bzw. 15.920 Zeilen
verfügbar. #158 betrifft 98 WTA-Spielerauftritte mit Entry-Code im Feld für die Setznummer.
Die Merkmale beider Standardmodelle sind exakt gleich. Kein Fit, keine Auswahl
anhand von Ergebnissen. Ein möglicher Nutzen der optionalen Gruppe `entry` ist mit #51 zu prüfen.

### Gleichnamige Spieler im Live-Pfad (#124)

Am 20.12.2026 auf dem Datenstand von #127 (SHA-256-Präfixe `ec05a37a3d94` und `9d56ec5e4829`).
Geprüft wurde die Menge der vollständigen Namen, die beim Aufbau des Live-Stands auf beiden Touren
vorkommen. Der Abgleich erfolgt wie in `_build_history` vor dem Überspringen von Walkovers.

| Vorgeschichte | Namen auf beiden Touren |
|---|---:|
| ab 2015 | 27 |
| ab 2005 | 29 |

Von den zwei zusätzlichen Kollisionen betrifft eine einen seit 2015 geführten WTA-Namen und
einen nur in der älteren ATP-Historie geführten Namen. Bei der anderen ist es umgekehrt.
Das sind potenzielle Verwechslungen. Wie viele Anfragen betroffen waren, ist unbekannt.
Die Korrektur betrifft die Zuordnung von Eingaben im Live-Pfad. Der Walk-forward verarbeitet
bereits nach Tour getrennte Identitäten und ruft die Namensauflösung nicht auf. Kein neuer
Fit, keine Auswertung von Spielergebnissen oder Marktpreisen.

Reproduktion aus dem Projektverzeichnis mit `python` und den lokalen CSV-Dateien.

```python
from src.history import load_long
from src.chronology import match_dates
from src.update_data import FIRST_YEAR

def names(tour):
    frame = load_long(2005, None, tour, refresh=False).dropna(subset=['winner_name', 'loser_name', 'tourney_date'])
    dt = match_dates(frame)
    frame = frame.loc[dt.notna()]
    def unique(f):
        return set(f.winner_name) | set(f.loser_name)
    return unique(frame), unique(frame.loc[frame.tourney_date.str[:4].astype(int) >= FIRST_YEAR])

a, b = names('atp')
w, v = names('wta')
print(len(b & v), len(a & w), len((a - b) & v), len((w - v) & b))
```

### Nach Protokoll

| Datum | Issue | Commit | Tour | Variante | Fenster | n | alle Level | Haupttour | Haupttour scharf | 95-%-KI Haupttour | Quartale | Entscheidung |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 08.12.2026 | #40 | 93deb08 | ATP | Namensabgleich (Kurzformen, Schreibweisen, Ergebnis-Abgleich) | 2025–2026, Refit jährlich | 4.985 | 0,5765 (±0,0000) | | +0,0007 auf 0,0085 | [+0,0044, +0,0126] | | übernommen (Datenkorrektur, kein Modell-Experiment) |
| 08.12.2026 | #76 | 2d3d2a5 | ATP | spätere Runde nie vor der früheren (Leck behoben) | 2025–2026, Refit jährlich | 4.985 | 0,5767 (+0,0002) | | +0,0007 auf 0,0092 | [+0,0049, +0,0135] | | übernommen (Leck, nicht verhandelbar) |
| 08.12.2026 | #40 | 93deb08 | WTA | Namensabgleich (Kurzformen, Schreibweisen, Ergebnis-Abgleich) | 2025–2026, Refit jährlich | 4.757 | 0,5566 (−0,0005) | | +0,0017 auf 0,0143 | [+0,0099, +0,0188] | | übernommen (Datenkorrektur, kein Modell-Experiment) |
| 08.12.2026 | #76 | 2d3d2a5 | WTA | spätere Runde nie vor der früheren (Leck behoben) | 2025–2026, Refit jährlich | 4.757 | 0,5567 (+0,0001) | | +0,0005 auf 0,0148 | [+0,0105, +0,0191] | | übernommen (Leck, nicht verhandelbar) |

Die beiden Zeilen vom 08.12. sind Datenkorrekturen, keine Modell-Experimente, und auf 2025–2026 gemessen, nicht auf dem Dev-Fenster. „alle Level“ ist der Log Loss von gbdt mit der Änderung gegenüber dem Stand davor, „Haupttour scharf“ die Änderung des Gaps gbdt − Markt. Bei #40 ändert sich auch die Stichprobe (mehr Matches mit Quote). Details in `docs/BASELINE.md`.

### Mit dem Experiment-Runner

Erzeugt von `python -m src.evaluation.experiment` aus `docs/experiments/log.csv`, nicht von Hand bearbeiten.
Zeilen bis zum 11.12.2026 (#37) haben ein naives KI (jedes Match einzeln), danach ist es der Block-Bootstrap (#85).
„n" ist die Zahl der Matches auf der Haupttour, „CPU" die CPU-Zeit des ganzen Laufs je Tour.

<!-- experiment-log:start -->
| Datum | Issue | Commit | Tour | Variante | Fenster, Refit | n (Haupttour) | alle Level | Haupttour | Haupttour scharf | 95-%-KI Haupttour | Quartale | Entscheidung | CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11.12.2026 | #37 | b283256 | ATP | `gbdt:seed=1` | dev 2021–2024, quarter, Probelauf: nur anderer Seed, Basis gbdt ohne Gruppen | 16.977 | −0,0001 | −0,0001 | −0,0001 | [−0,0005, +0,0002] | 8/16 | verworfen (1: Haupttour -0.0001, KI [-0.0005, +0.0002]; 2: Quartale besser 8/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0005) | 362 min |
| 18.12.2026 | #47 | 41d2fb9 | ATP | `gbdt.serve` | dev 2021–2024, year, Vorlauf nach Port auf main, Basis gbdt ohne Gruppen | 16.977 | −0,0001 | −0,0014 | −0,0023 | [−0,0024, −0,0004] | 13/16 | Vorlauf: verworfen (3: itf signifikant schlechter (+0.0010)) | 224 min |
| 18.12.2026 | #47 | 41d2fb9 | ATP | `gbdt.form` | dev 2021–2024, year, Vorlauf nach Port auf main, Basis gbdt ohne Gruppen | 16.977 | −0,0008 | +0,0002 | −0,0001 | [−0,0006, +0,0011] | 6/16 | Vorlauf: verworfen (1: Haupttour +0.0002, KI [-0.0006, +0.0011]; 2: Quartale besser 6/16; 4: +0.0002 liegt nicht über der Rauschgrenze 0.0005) | 224 min |
| 18.12.2026 | #47 | 41d2fb9 | ATP | `gbdt.elox` | dev 2021–2024, year, Vorlauf nach Port auf main, Basis gbdt ohne Gruppen | 16.977 | −0,0035 | −0,0013 | −0,0016 | [−0,0025, −0,0002] | 13/16 | Vorlauf: angenommen, wenn live verfügbar (Punkt 5) | 224 min |
| 18.12.2026 | #47 | 8c16068 | ATP | `gbdt.serve` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.977 | −0,0003 | −0,0017 | −0,0023 | [−0,0027, −0,0008] | 11/16 | verworfen (3: itf signifikant schlechter (+0.0007)) | 1165 min |
| 18.12.2026 | #47 | 8c16068 | ATP | `gbdt.form` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.977 | −0,0009 | −0,0002 | −0,0006 | [−0,0011, +0,0008] | 8/16 | verworfen (1: Haupttour -0.0002, KI [-0.0011, +0.0008]; 2: Quartale besser 8/16; 4: -0.0002 liegt nicht über der Rauschgrenze 0.0005) | 1165 min |
| 18.12.2026 | #47 | 8c16068 | ATP | `gbdt.elox` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.977 | −0,0035 | −0,0018 | −0,0019 | [−0,0029, −0,0006] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 1165 min |
| 18.12.2026 | #47 | 8c16068 | ATP | `gbdt.serve.elox` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.977 | −0,0033 | −0,0024 | −0,0028 | [−0,0039, −0,0011] | 13/16 | angenommen, wenn live verfügbar (Punkt 5) | 1165 min |
| 18.12.2026 | #47 | 8c16068 | WTA | `gbdt.serve` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.123 | −0,0001 | −0,0020 | −0,0024 | [−0,0032, −0,0008] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 1378 min |
| 18.12.2026 | #47 | 8c16068 | WTA | `gbdt.form` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.123 | −0,0042 | −0,0011 | −0,0022 | [−0,0029, +0,0005] | 9/16 | verworfen (1: Haupttour -0.0011, KI [-0.0029, +0.0005]; 2: Quartale besser 9/16) | 1378 min |
| 18.12.2026 | #47 | 8c16068 | WTA | `gbdt.elox` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.123 | −0,0081 | −0,0026 | −0,0043 | [−0,0042, −0,0011] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 1378 min |
| 18.12.2026 | #47 | 8c16068 | WTA | `gbdt.serve.elox` | dev 2021–2024, quarter, Basis gbdt ohne Gruppen | 16.123 | −0,0080 | −0,0031 | −0,0052 | [−0,0049, −0,0015] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 1378 min |
| 19.12.2026 | #47 | 7b6491d | ATP | `gbdt.plain` | dev 2021–2024, quarter, Punkt 5: Masken wie live (DETAILS.md, Bekannte Lücken); Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14, Basis gbdt + serve + elox | 16.977 | −0,0010 | +0,0012 | +0,0019 | [−0,0003, +0,0028] | 5/16 | verworfen (1: Haupttour +0.0012, KI [-0.0003, +0.0028]; 2: Quartale besser 5/16; 4: +0.0012 liegt nicht über der Rauschgrenze 0.0005) | 451 min |
| 19.12.2026 | #47 | 7b6491d | WTA | `gbdt.plain` | dev 2021–2024, quarter, Punkt 5: Masken wie live (DETAILS.md, Bekannte Lücken); Maske itf=1,main=0.42; Stat-Maske itf=1,main=0.42, Basis gbdt + serve + elox | 16.123 | −0,0003 | +0,0025 | +0,0046 | [+0,0006, +0,0046] | 6/16 | verworfen (1: Haupttour +0.0025, KI [+0.0006, +0.0046]; 2: Quartale besser 6/16; 4: +0.0025 liegt nicht über der Rauschgrenze 0.0005) | 545 min |
| 19.12.2026 | #48 | 5be83b5 | ATP | `gbdt.activity` | dev 2021–2024, quarter, elox als Referenz aus #47 mitgerechnet, Basis gbdt ohne Gruppen | 16.977 | −0,0015 | −0,0005 | −0,0004 | [−0,0018, +0,0007] | 11/16 | verworfen (1: Haupttour -0.0005, KI [-0.0018, +0.0007]) | 836 min |
| 19.12.2026 | #48 | 5be83b5 | ATP | `gbdt.elox` | dev 2021–2024, quarter, elox als Referenz aus #47 mitgerechnet, Basis gbdt ohne Gruppen | 16.977 | −0,0035 | −0,0018 | −0,0019 | [−0,0029, −0,0006] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 836 min |
| 19.12.2026 | #48 | 5be83b5 | ATP | `gbdt.elox.activity` | dev 2021–2024, quarter, elox als Referenz aus #47 mitgerechnet, Basis gbdt ohne Gruppen | 16.977 | −0,0048 | −0,0022 | −0,0020 | [−0,0037, −0,0007] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 836 min |
| 19.12.2026 | #48 | 5be83b5 | WTA | `gbdt.activity` | dev 2021–2024, quarter, elox als Referenz aus #47 mitgerechnet, Basis gbdt ohne Gruppen | 16.123 | −0,0017 | −0,0027 | −0,0032 | [−0,0043, −0,0012] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 1097 min |
| 19.12.2026 | #48 | 5be83b5 | WTA | `gbdt.elox` | dev 2021–2024, quarter, elox als Referenz aus #47 mitgerechnet, Basis gbdt ohne Gruppen | 16.123 | −0,0081 | −0,0026 | −0,0043 | [−0,0042, −0,0011] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 1097 min |
| 19.12.2026 | #48 | 5be83b5 | WTA | `gbdt.elox.activity` | dev 2021–2024, quarter, elox als Referenz aus #47 mitgerechnet, Basis gbdt ohne Gruppen | 16.123 | −0,0093 | −0,0044 | −0,0067 | [−0,0065, −0,0025] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 1097 min |
| 19.12.2026 | #48 | d91f914 | ATP | `gbdt.activity` | dev 2021–2024, quarter, activity auf serve + elox, Basis gbdt + serve + elox | 16.977 | −0,0016 | −0,0013 | −0,0012 | [−0,0023, −0,0004] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 668 min |
| 19.12.2026 | #48 | d91f914 | WTA | `gbdt.activity` | dev 2021–2024, quarter, activity auf serve + elox, Basis gbdt + serve + elox | 16.123 | −0,0013 | −0,0017 | −0,0017 | [−0,0028, −0,0004] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 749 min |
| 19.12.2026 | #51 | b7e335c | ATP | `gbdt.context` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0005 | −0,0009 | −0,0007 | [−0,0017, −0,0001] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 452 min |
| 19.12.2026 | #51 | b7e335c | WTA | `gbdt.context` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.123 | −0,0003 | +0,0000 | −0,0006 | [−0,0008, +0,0008] | 8/16 | verworfen (1: Haupttour +0.0000, KI [-0.0008, +0.0008]; 2: Quartale besser 8/16; 4: +0.0000 liegt nicht über der Rauschgrenze 0.0005) | 550 min |
| 19.12.2026 | #54 | b3fd10a | ATP | `gbdt.speed` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0002 | −0,0006 | −0,0009 | [−0,0011, −0,0001] | 12/16 | angenommen, wenn live verfügbar (Punkt 5) | 1147 min |
| 19.12.2026 | #54 | b3fd10a | ATP | `gbdt.lefty` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0005 | −0,0004 | −0,0004 | [−0,0008, −0,0000] | 12/16 | verworfen (4: -0.0004 liegt nicht über der Rauschgrenze 0.0005) | 1147 min |
| 19.12.2026 | #54 | b3fd10a | ATP | `gbdt.venue` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0003 | −0,0004 | −0,0003 | [−0,0010, +0,0002] | 10/16 | verworfen (1: Haupttour -0.0004, KI [-0.0010, +0.0002]; 2: Quartale besser 10/16; 4: -0.0004 liegt nicht über der Rauschgrenze 0.0005) | 1147 min |
| 19.12.2026 | #54 | b3fd10a | ATP | `gbdt.matchup` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0008 | −0,0008 | −0,0008 | [−0,0015, −0,0002] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 1147 min |
| 19.12.2026 | #53 | 0313b51 | ATP | `gbdt:history=2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0014 | −0,0011 | −0,0005 | [−0,0023, +0,0001] | 13/16 | verworfen (1: Haupttour -0.0011, KI [-0.0023, +0.0001]) | 891 min |
| 19.12.2026 | #53 | 0313b51 | ATP | `gbdt:elo2=alle2015` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0001 | +0,0010 | +0,0010 | [+0,0002, +0,0018] | 4/16 | verworfen (1: Haupttour +0.0010, KI [+0.0002, +0.0018]; 2: Quartale besser 4/16; 4: +0.0010 liegt nicht über der Rauschgrenze 0.0005) | 891 min |
| 19.12.2026 | #53 | 0313b51 | ATP | `gbdt:history=2005:elo2=h2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.977 | −0,0009 | +0,0006 | +0,0008 | [−0,0006, +0,0017] | 5/16 | verworfen (1: Haupttour +0.0006, KI [-0.0006, +0.0017]; 2: Quartale besser 5/16; 4: +0.0006 liegt nicht über der Rauschgrenze 0.0005) | 891 min |
| 19.12.2026 | #53 | 0313b51 | WTA | `gbdt:history=2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.123 | −0,0019 | −0,0030 | −0,0034 | [−0,0045, −0,0014] | 14/16 | angenommen, wenn live verfügbar (Punkt 5) | 1132 min |
| 19.12.2026 | #53 | 0313b51 | WTA | `gbdt:elo2=alle2015` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.123 | −0,0009 | −0,0009 | −0,0005 | [−0,0018, −0,0000] | 10/16 | verworfen (2: Quartale besser 10/16) | 1132 min |
| 19.12.2026 | #53 | 0313b51 | WTA | `gbdt:history=2005:elo2=h2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.123 | −0,0019 | −0,0022 | −0,0024 | [−0,0038, −0,0007] | 11/16 | angenommen, wenn live verfügbar (Punkt 5) | 1132 min |
| 19.12.2026 | #47 | ec05ab0 | ATP | `gbdt.plain.elox` | dev 2021–2024, quarter, Punkt 5: Masken wie live (DETAILS.md, Bekannte Lücken); Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14, Basis gbdt ohne Gruppen | 16.977 | +0,0012 | +0,0005 | +0,0001 | [−0,0009, +0,0019] | 8/16 | verworfen (1: Haupttour +0.0005, KI [-0.0009, +0.0019]; 2: Quartale besser 8/16; 3: itf signifikant schlechter (+0.0019); 4: +0.0005 liegt nicht über der Rauschgrenze 0.0005) | 383 min |
| 19.12.2026 | #68 | 52fbe68 | WTA | `gbdt.activity:history=2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.123 | −0,0035 | −0,0047 | −0,0053 | [−0,0066, −0,0028] | 15/16 | angenommen, wenn live verfügbar (Punkt 5) | 553 min |
| 19.12.2026 | #68 | 52fbe68 | WTA | `gbdt.activity.lefty:history=2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox + activity (history=2005) | 16.123 | −0,0005 | −0,0001 | +0,0002 | [−0,0007, +0,0005] | 9/16 | verworfen (1: Haupttour -0.0001, KI [-0.0007, +0.0005]; 2: Quartale besser 9/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0005) | 1187 min |
| 19.12.2026 | #68 | 52fbe68 | WTA | `gbdt.activity.venue:history=2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox + activity (history=2005) | 16.123 | −0,0001 | +0,0004 | +0,0010 | [−0,0002, +0,0010] | 3/16 | verworfen (1: Haupttour +0.0004, KI [-0.0002, +0.0010]; 2: Quartale besser 3/16; 4: +0.0004 liegt nicht über der Rauschgrenze 0.0005) | 1187 min |
| 19.12.2026 | #68 | 52fbe68 | WTA | `gbdt.activity.lefty.venue:history=2005` | dev 2021–2024, quarter, Kaggle (4 Kerne), Basis gbdt + serve + elox + activity (history=2005) | 16.123 | −0,0006 | +0,0001 | +0,0006 | [−0,0006, +0,0008] | 7/16 | verworfen (1: Haupttour +0.0001, KI [-0.0007, +0.0008]; 2: Quartale besser 7/16; 4: +0.0001 liegt nicht über der Rauschgrenze 0.0005) | 1187 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | −0,0015 | −0,0004 | −0,0003 | [−0,0016, +0,0009] | 10/16 | verworfen (1: Haupttour -0.0004, KI [-0.0017, +0.0009]; 2: Quartale besser 10/16; 4: -0.0004 liegt nicht über der Rauschgrenze 0.0005) | 764 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.context` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | +0,0000 | +0,0005 | +0,0004 | [−0,0004, +0,0014] | 5/16 | verworfen (1: Haupttour +0.0005, KI [-0.0004, +0.0014]; 2: Quartale besser 5/16; 4: +0.0005 liegt nicht über der Rauschgrenze 0.0005) | 764 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.speed` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | −0,0000 | −0,0004 | −0,0009 | [−0,0013, +0,0003] | 8/16 | verworfen (1: Haupttour -0.0004, KI [-0.0013, +0.0003]; 2: Quartale besser 8/16; 4: -0.0004 liegt nicht über der Rauschgrenze 0.0005) | 764 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt:history=2005` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | −0,0014 | −0,0010 | −0,0001 | [−0,0023, +0,0002] | 10/16 | verworfen (1: Haupttour -0.0010, KI [-0.0023, +0.0002]; 2: Quartale besser 10/16) | 764 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity.context.speed` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | −0,0016 | −0,0006 | −0,0008 | [−0,0023, +0,0009] | 9/16 | verworfen (1: Haupttour -0.0006, KI [-0.0023, +0.0009]; 2: Quartale besser 9/16) | 927 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity.context.matchup` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | −0,0024 | −0,0009 | −0,0009 | [−0,0026, +0,0007] | 9/16 | verworfen (1: Haupttour -0.0009, KI [-0.0026, +0.0007]; 2: Quartale besser 9/16) | 927 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity.context.speed:history=2005` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt ohne Gruppen | 16.977 | −0,0037 | −0,0032 | −0,0024 | [−0,0051, −0,0014] | 13/16 | angenommen, wenn live verfügbar (Punkt 5) | 927 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity.context.speed.lefty` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt + activity + context + speed | 16.977 | −0,0006 | −0,0001 | −0,0001 | [−0,0006, +0,0004] | 9/16 | verworfen (1: Haupttour -0.0001, KI [-0.0006, +0.0004]; 2: Quartale besser 9/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0005) | 985 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity.context.speed.venue` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt + activity + context + speed | 16.977 | −0,0001 | −0,0001 | +0,0001 | [−0,0007, +0,0005] | 8/16 | verworfen (1: Haupttour -0.0001, KI [-0.0007, +0.0005]; 2: Quartale besser 8/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0005) | 985 min |
| 19.12.2026 | #68 | 8faa62f | ATP | `gbdt.activity.context.matchup` | dev 2021–2024, quarter, Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14; Kaggle (4 Kerne), Basis gbdt + activity + context + speed | 16.977 | −0,0008 | −0,0003 | −0,0000 | [−0,0009, +0,0003] | 8/16 | verworfen (1: Haupttour -0.0003, KI [-0.0009, +0.0003]; 2: Quartale besser 8/16; 4: -0.0003 liegt nicht über der Rauschgrenze 0.0005) | 985 min |
| 19.12.2026 | #68 | f09c901 | WTA | `gbdt.activity:history=2005` | dev 2021–2024, quarter, Maske itf=1,main=0.42; Stat-Maske itf=1,main=0.42; Kaggle (4 Kerne), Basis gbdt + serve + elox | 16.123 | −0,0033 | −0,0043 | −0,0047 | [−0,0059, −0,0026] | 15/16 | angenommen, wenn live verfügbar (Punkt 5) | 627 min |
| 20.12.2026 | #127 | e9b85b4 | ATP | `gbdt.style:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14, Basis gbdt + activity + context + speed (history=2005) | 16.977 | +0,0003 | +0,0000 | −0,0000 | [−0,0005, +0,0006] | 6/16 | verworfen (1: Haupttour +0.0000, KI [-0.0005, +0.0006]; 2: Quartale besser 6/16; 3: challenger signifikant schlechter (+0.0004); 3: itf signifikant schlechter (+0.0003); 4: +0.0000 liegt nicht über der Rauschgrenze 0.0005) | 998 min |
| 20.12.2026 | #127 | e9b85b4 | ATP | `gbdt.style.response:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14, Basis gbdt + activity + context + speed (history=2005) | 16.977 | +0,0002 | −0,0005 | −0,0005 | [−0,0010, +0,0000] | 12/16 | verworfen (1: Haupttour -0.0005, KI [-0.0010, +0.0000]; 3: itf signifikant schlechter (+0.0004); 4: -0.0005 liegt nicht über der Rauschgrenze 0.0005) | 998 min |
| 20.12.2026 | #127 | e9b85b4 | ATP | `gbdt.recovery:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14, Basis gbdt + activity + context + speed (history=2005) | 16.977 | +0,0002 | +0,0002 | −0,0001 | [−0,0002, +0,0007] | 6/16 | verworfen (1: Haupttour +0.0002, KI [-0.0002, +0.0007]; 2: Quartale besser 6/16; 4: +0.0002 liegt nicht über der Rauschgrenze 0.0005) | 998 min |
| 20.12.2026 | #127 | e9b85b4 | ATP | `gbdt.condition:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,challenger=0.37; Stat-Maske itf=1,challenger=0.37,main=0.14, Basis gbdt + activity + context + speed (history=2005) | 16.977 | +0,0001 | −0,0002 | −0,0004 | [−0,0009, +0,0005] | 8/16 | verworfen (1: Haupttour -0.0002, KI [-0.0009, +0.0005]; 2: Quartale besser 8/16; 3: itf signifikant schlechter (+0.0002); 4: -0.0002 liegt nicht über der Rauschgrenze 0.0005) | 998 min |
| 20.12.2026 | #127 | e9b85b4 | WTA | `gbdt.style:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,main=0.42; Stat-Maske itf=1,main=0.42, Basis gbdt + serve + elox + activity (history=2005) | 16.123 | +0,0005 | +0,0004 | +0,0001 | [−0,0003, +0,0011] | 8/16 | verworfen (1: Haupttour +0.0004, KI [-0.0003, +0.0011]; 2: Quartale besser 8/16; 3: itf signifikant schlechter (+0.0005); 4: +0.0004 liegt nicht über der Rauschgrenze 0.0005) | 1344 min |
| 20.12.2026 | #127 | e9b85b4 | WTA | `gbdt.style.response:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,main=0.42; Stat-Maske itf=1,main=0.42, Basis gbdt + serve + elox + activity (history=2005) | 16.123 | +0,0007 | +0,0005 | +0,0003 | [−0,0002, +0,0012] | 6/16 | verworfen (1: Haupttour +0.0005, KI [-0.0002, +0.0012]; 2: Quartale besser 6/16; 3: itf signifikant schlechter (+0.0007); 4: +0.0005 liegt nicht über der Rauschgrenze 0.0005) | 1344 min |
| 20.12.2026 | #127 | e9b85b4 | WTA | `gbdt.recovery:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,main=0.42; Stat-Maske itf=1,main=0.42, Basis gbdt + serve + elox + activity (history=2005) | 16.123 | −0,0001 | +0,0003 | +0,0005 | [−0,0002, +0,0009] | 9/16 | verworfen (1: Haupttour +0.0003, KI [-0.0002, +0.0009]; 2: Quartale besser 9/16; 3: challenger signifikant schlechter (+0.0015); 4: +0.0003 liegt nicht über der Rauschgrenze 0.0005) | 1344 min |
| 20.12.2026 | #127 | e9b85b4 | WTA | `gbdt.condition:history=2005` | dev 2021–2024, quarter, Daten SHA256 ec05a37a3d94 / 9d56ec5e4829, OMP_NUM_THREADS=6; Maske itf=1,main=0.42; Stat-Maske itf=1,main=0.42, Basis gbdt + serve + elox + activity (history=2005) | 16.123 | +0,0003 | +0,0005 | +0,0003 | [−0,0002, +0,0011] | 6/16 | verworfen (1: Haupttour +0.0005, KI [-0.0002, +0.0011]; 2: Quartale besser 6/16; 3: itf signifikant schlechter (+0.0003); 4: +0.0005 liegt nicht über der Rauschgrenze 0.0005) | 1344 min |
| 22.12.2026 | #162 | b387fea | ATP | `marktfehler` | dev 2021–2024, quarter, Live-Lücken: Scores itf=1,challenger=0.37, Stats itf=1,challenger=0.37,main=0.14, Platz unbekannt; Hürde laut #162, keine Übernahme, Basis Markt (Pinnacle fair, Schlusskurs) | 10.278 | −0,0009 | −0,0009 | −0,0009 | [−0,0018, −0,0000] | 11/16 | angenommen, wenn live verfügbar (Punkt 5) | 7 min |
| 22.12.2026 | #162 | b387fea | ATP | `marktfehler` | dev 2021–2024, quarter, ohne Live-Lücken, Basis Markt (Pinnacle fair, Schlusskurs) | 10.278 | −0,0009 | −0,0009 | −0,0009 | [−0,0018, −0,0000] | 12/16 | Vergleich, keine Entscheidung | 8 min |
| 22.12.2026 | #162 | b387fea | WTA | `marktfehler` | dev 2021–2024, quarter, Live-Lücken: Scores itf=1,main=0.42, Stats itf=1,main=0.42, Platz unbekannt, Basis Markt (Pinnacle fair, Schlusskurs) | 9.519 | +0,0001 | +0,0001 | +0,0001 | [−0,0008, +0,0009] | 8/16 | Vergleich, keine Entscheidung (1: Haupttour +0.0001, KI [-0.0008, +0.0009]; 2: Quartale besser 8/16; 4: +0.0001 liegt nicht über der Rauschgrenze 0.0005) | 6 min |
| 22.12.2026 | #162 | b387fea | WTA | `marktfehler` | dev 2021–2024, quarter, ohne Live-Lücken, Basis Markt (Pinnacle fair, Schlusskurs) | 9.519 | +0,0000 | +0,0000 | +0,0000 | [−0,0009, +0,0009] | 8/16 | Vergleich, keine Entscheidung (1: Haupttour +0.0000, KI [-0.0009, +0.0009]; 2: Quartale besser 8/16; 4: +0.0000 liegt nicht über der Rauschgrenze 0.0005) | 4 min |
| 27.12.2026 | #42 | 27563a9 | ATP | `gbdt.known:gaps=nan` | dev 2021–2024, quarter, Lauf A, Kaggle (4 Kerne), Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | −0,0001 | −0,0001 | −0,0003 | [−0,0005, +0,0003] | 10/16 | verworfen (1: Haupttour -0.0001, KI [-0.0005, +0.0003]; 2: Quartale besser 10/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0007) | 801 min |
| 27.12.2026 | #42 | 27563a9 | ATP | `gbdt:gaps=typical` | dev 2021–2024, quarter, Lauf A, Kaggle (4 Kerne), Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | −0,0000 | −0,0001 | −0,0003 | [−0,0005, +0,0002] | 8/16 | verworfen (1: Haupttour -0.0001, KI [-0.0005, +0.0002]; 2: Quartale besser 8/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0007) | 801 min |
| 27.12.2026 | #42 | 27563a9 | ATP | `gbdt.known:gaps=nan` | dev 2021–2024, quarter, Lauf B, Kaggle (4 Kerne); Maske itf=1,challenger=quali, Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | +0,0003 | +0,0007 | +0,0007 | [+0,0000, +0,0014] | 9/16 | verworfen (1: Haupttour +0.0007, KI [+0.0000, +0.0014]; 2: Quartale besser 9/16; 4: +0.0007 liegt nicht über der Rauschgrenze 0.0007) | 801 min |
| 27.12.2026 | #42 | 27563a9 | ATP | `gbdt:gaps=typical` | dev 2021–2024, quarter, Lauf B, Kaggle (4 Kerne); Maske itf=1,challenger=quali, Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | −0,0006 | −0,0001 | +0,0001 | [−0,0006, +0,0004] | 10/16 | verworfen (1: Haupttour -0.0001, KI [-0.0006, +0.0004]; 2: Quartale besser 10/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0007) | 801 min |
| 27.12.2026 | #42 | 27563a9 | ATP | `gbdt.known:gaps=nan` | dev 2021–2024, quarter, Lauf C, Kaggle (4 Kerne); Maske itf=1,challenger=quali; Masken ab 2015, Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | +0,0002 | +0,0004 | +0,0007 | [−0,0001, +0,0010] | 8/16 | verworfen (1: Haupttour +0.0004, KI [-0.0001, +0.0010]; 2: Quartale besser 8/16; 3: itf signifikant schlechter (+0.0002); 4: +0.0004 liegt nicht über der Rauschgrenze 0.0007) | 720 min |
| 27.12.2026 | #42 | 27563a9 | ATP | `gbdt:gaps=typical` | dev 2021–2024, quarter, Lauf C, Kaggle (4 Kerne); Maske itf=1,challenger=quali; Masken ab 2015, Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | −0,0001 | −0,0003 | +0,0002 | [−0,0009, +0,0003] | 9/16 | verworfen (1: Haupttour -0.0003, KI [-0.0009, +0.0003]; 2: Quartale besser 9/16; 4: -0.0003 liegt nicht über der Rauschgrenze 0.0007) | 720 min |
| 27.12.2026 | #42 | 27563a9 | WTA | `gbdt.known:gaps=nan` | dev 2021–2024, quarter, Lauf A, Kaggle (4 Kerne), Basis gbdt + serve + elox + activity, Historie ab 2005 | 16.124 | +0,0001 | −0,0002 | −0,0004 | [−0,0007, +0,0004] | 10/16 | verworfen (1: Haupttour -0.0002, KI [-0.0007, +0.0004]; 2: Quartale besser 10/16; 4: -0.0002 liegt nicht über der Rauschgrenze 0.0007) | 857 min |
| 27.12.2026 | #42 | 27563a9 | WTA | `gbdt:gaps=typical` | dev 2021–2024, quarter, Lauf A, Kaggle (4 Kerne), Basis gbdt + serve + elox + activity, Historie ab 2005 | 16.124 | +0,0000 | −0,0000 | −0,0003 | [−0,0004, +0,0004] | 8/16 | verworfen (1: Haupttour -0.0000, KI [-0.0004, +0.0004]; 2: Quartale besser 8/16; 3: challenger signifikant schlechter (+0.0011); 4: -0.0000 liegt nicht über der Rauschgrenze 0.0007) | 857 min |
| 27.12.2026 | #42 | 27563a9 | WTA | `gbdt.known:gaps=nan` | dev 2021–2024, quarter, Lauf B, Kaggle (4 Kerne); Maske itf=1,challenger=quali,main=quali, Basis gbdt + serve + elox + activity, Historie ab 2005 | 16.124 | −0,0003 | +0,0004 | +0,0005 | [−0,0005, +0,0013] | 6/16 | verworfen (1: Haupttour +0.0004, KI [-0.0005, +0.0013]; 2: Quartale besser 6/16; 4: +0.0004 liegt nicht über der Rauschgrenze 0.0007) | 967 min |
| 27.12.2026 | #42 | 27563a9 | WTA | `gbdt:gaps=typical` | dev 2021–2024, quarter, Lauf B, Kaggle (4 Kerne); Maske itf=1,challenger=quali,main=quali, Basis gbdt + serve + elox + activity, Historie ab 2005 | 16.124 | +0,0020 | +0,0003 | +0,0005 | [−0,0004, +0,0010] | 8/16 | verworfen (1: Haupttour +0.0003, KI [-0.0004, +0.0010]; 2: Quartale besser 8/16; 3: itf signifikant schlechter (+0.0023); 4: +0.0003 liegt nicht über der Rauschgrenze 0.0007) | 967 min |
| 02.01.2027 | #42 | 27563a9 | WTA | `gbdt.known:gaps=nan` | dev 2021–2024, quarter, Lauf C, Kaggle (4 Kerne); Maske itf=1,challenger=quali,main=quali; Masken ab 2015, Basis gbdt + serve + elox + activity, Historie ab 2005 | 16.124 | −0,0000 | +0,0000 | −0,0003 | [−0,0006, +0,0007] | 8/16 | verworfen (1: Haupttour +0.0000, KI [-0.0006, +0.0007]; 2: Quartale besser 8/16; 4: +0.0000 liegt nicht über der Rauschgrenze 0.0007) | 911 min |
| 02.01.2027 | #42 | 27563a9 | WTA | `gbdt:gaps=typical` | dev 2021–2024, quarter, Lauf C, Kaggle (4 Kerne); Maske itf=1,challenger=quali,main=quali; Masken ab 2015, Basis gbdt + serve + elox + activity, Historie ab 2005 | 16.124 | +0,0000 | −0,0001 | −0,0006 | [−0,0007, +0,0006] | 9/16 | verworfen (1: Haupttour -0.0001, KI [-0.0007, +0.0006]; 2: Quartale besser 9/16; 4: -0.0001 liegt nicht über der Rauschgrenze 0.0007) | 911 min |
| 02.01.2027 | #42 | 27563a9 | ATP | `gbdt:gaps=typical` | dev 2021–2024, quarter, Schlusslauf Punkt 7, Kaggle (4 Kerne); Maske itf=1,challenger=quali; Stat-Maske itf=1,challenger=quali, Basis gbdt + activity + context + speed, Historie ab 2005 | 16.977 | −0,0006 | −0,0004 | −0,0003 | [−0,0009, +0,0001] | 11/16 | verworfen (1: Haupttour -0.0004, KI [-0.0009, +0.0001]; 4: -0.0004 liegt nicht über der Rauschgrenze 0.0007) | 496 min |
<!-- experiment-log:end -->
