# Roadmap (angelegt 15.11.2026, zuletzt geändert 02.01.2027)

Diese Datei sagt, wohin das Projekt will und in welcher Reihenfolge. Die Arbeit selbst steht in den GitHub-Issues,
je Milestone gibt es ein Übersichts-Issue. Wie gemessen wird, steht in [`EXPERIMENTS.md`](EXPERIMENTS.md), die
Arbeitsregeln für Agenten in [`../AGENTS.md`](../AGENTS.md).

## Wofür das Projekt steht

Eine ehrliche, reproduzierbare Prognose für Tennis-Matches (ATP und WTA, Haupttour, Challenger, ITF) mit dem Markt
als Messlatte, dazu ein Forward-Test auf Matches, die beim Vorhersagen noch nicht gespielt waren. Das Projekt bleibt
nicht-kommerzielle Forschung, die Lizenzen von Sackmann (CC BY-NC-SA) und TennisMyLife lassen nichts anderes zu.

Die Frage „schlägt ein Modell den Markt?" ist bisher mit Nein beantwortet. Sie bleibt als Forschungsspur mit festem
Protokoll offen (M4), ist aber nicht mehr das, woran die tägliche Arbeit gemessen wird.

## Kennzahlen

**North Star: Gap zum Markt** = Log Loss des Modells minus Log Loss des Markts, auf Haupttour-Matches mit scharfem
Preis (Pinnacle, sonst Betfair Exchange), im Walk-forward.

| Kennzahl | Stand | nach M1 | nach M2 |
|---|---|---|---|
| Gap ATP-Haupttour (2024–2026) | [`BASELINE.md`](BASELINE.md#atp-haupttour-mit-scharfem-preis) | höchstens 0,008 | höchstens 0,006 |
| Gap WTA-Haupttour (2024–2026) | [`BASELINE.md`](BASELINE.md#wta-haupttour-mit-scharfem-preis) | höchstens 0,009 | höchstens 0,007 |
| Log Loss ATP, alle Level (2024–2026) | [`BASELINE.md`](BASELINE.md#atp-alle-level) | | höchstens 0,568 |
| Forward-Ledger | zurückgestellt (Entscheidung vom 27.11.2026) | | erst nach einem GO im Backtest |

Die Zielwerte sind Hypothesen. Den Markt zu erreichen ist unwahrscheinlich. Der Stand steht nur in `BASELINE.md`
(beide Touren je Jahr 2020–2026, der Zeitraum 2024–2026 für beide im WTA-Abschnitt). Die Werte, auf denen die Ziele am
15.11.2026 aufsetzten, stehen dort unter „Diagnose vom 15.11.2026“.

## Was die Analyse vom 15.11.2026 ergeben hat

Gerechnet auf `data/eval/timing_predictions.parquet` (Walk-forward 2024–2026) und `data/matches.csv`. Die Zahlen zum
Gap stehen in [`BASELINE.md`](BASELINE.md#diagnose-vom-15112026).

| Befund | Zahl | Issue |
|---|---|---|
| Die Tabelle in der README war veraltet (PR #10, vor Challenger/ITF-Daten, Power-Marge, `refit_all` und TML) | erledigt, neue Baseline in `BASELINE.md` | #36 |
| Phantom-Spieler aus tennis-data-Kürzeln (`Wang Xin.`, `Osorio M.`) | fünf Namen tragen einen großen Teil des WTA-Gaps; Namensabgleich mit PR #72 umgesetzt, Wirkung in `BASELINE.md`; 42 übrige doppelte Markt-Zeilen am 24.12.2026 entfernt (`EXPERIMENTS.md`) | #40 |
| Quoten am falschen Match | Traf dieselbe Paarung binnen 16 Tagen erneut aufeinander, fehlte dem zweiten Match die Quote oder sie hing am falschen. Behoben am 24.12.2026, dazu 7 falsche Quoten aus der Quelle geleert ([Messung](EXPERIMENTS.md#quoten-am-falschen-match-83)) | #83 |
| Neue ITF-Namen und veränderte Abdeckung | Im [Audit vom 21.12.2026](EXPERIMENTS.md#markt-namen-und-itf-touren-41-28) finden sich vor der Korrektur für nur 67 von 2.013 neuen ATP-Namen plausible ältere Kandidaten. Abgerissene Spieler am 25.12.2026 über dasselbe Match bei zwei Quellen verknüpft ([Messung](EXPERIMENTS.md#markt-namen-über-dasselbe-match-41)). 2.052 der übrigen 2.152 neuen ATP-Namen stehen in keiner Spielerliste. Der Anstieg kommt aus der ITF-Qualifikation, die das Archiv nicht führte: Hauptfeld ATP 10.415 Matches gegen 10.138 im Vorjahr, dazu 8.515 aus der Qualifikation ([Messung](EXPERIMENTS.md#itf-abdeckung-nach-runden-160)). | #41, #160 |
| Scores fehlen seit dem Sackmann-Ende | ITF 0 %, ATP-Challenger 60 bis 65 %, WTA-Haupttour 55 bis 70 %. Ohne Score rechnet `features.py` mit 50 % Game-Anteil | #42, #44 |
| Ränge veralten | ITF: Rang für beide Spieler nur noch bei 38 bis 66 %. 227 Ränge aus späteren Matches nimmt der Build seit dem 26.12.2026 nicht mehr. TennisMyLife führt bei neun WTA-Turnieren seit Juni 2026 die Rangliste von nach dem Turnier, seit dem 27.12.2026 kommt der WTA-Rang aus tennis-data (Gap WTA 2026 +0,0082 → +0,0083, [Messung](EXPERIMENTS.md#wta-rang-von-nach-dem-turnier-179)) | #45, #170, #179 |
| Der Gap entsteht, wo Modell und Markt weit auseinanderliegen | 3 bis 5 % der Matches (Abstand über 15 Punkte) tragen über ein Drittel des Gaps | #39, #49 |
| Pausen | nach 14 bis 30 Tagen Pause ist der Gap deutlich größer | #48 |
| Frühe Runden und Grand Slams | R128 schlechter als der Schnitt | #51 |
| Kalibrierung ist kein Hebel | Platt-Steigung von gbdt 0,95 bis 1,02 auf allen Leveln, Mittel mit elo2 bringt nichts (Experiment-Log) | |
| gbdt nutzt keine Aufschlag- und Return-Werte | gemessen am 18.12.2026 (Experiment-Log): `elox` erfüllt auf beiden Touren Punkt 1 bis 4 der Annahmeregel, `serve` nur auf der WTA, `form` nirgends; `market` folgt mit #49. Punkt 5 im Maskenlauf vom 19.12.2026: WTA `serve` + `elox` besteht, ATP nicht; seit der Kombination M2 ATP `activity` + `context` + `speed`, WTA `serve` + `elox` + `activity`, beide mit Vorgeschichte ab 2005 (siehe „Entscheidungen“, 18. und 19.12.2026) | #47 |
| Paper-Trading v1 | 434 Modell-Wetten, CLV −4,9 %, erwarteter Edge +11 %, also NO-GO | #27 |
| Betrieb | Paper-Loop und Nightly standen seit dem Repo-Umzug am 15.11., Skripte repariert (PR #78), seit 27.11. bewusst aus, seit #94 aus `main` entfernt (Tag `betting-frozen`), #35 liegt seit dem 11.12. in M4 | #35 |

Die wichtigste Einsicht: Der größte gemessene Hebel liegt in den Daten seit Juni 2026, nicht im Modell. Deshalb
kommt M1 vor M2.

## Was aus dem ursprünglichen Plan noch gilt

Der erste Plan (`docs/ROI_PLAN.md`, Oktober 2026, bis #95 im Repo, in der Git-Historie unter
`git show betting-frozen:docs/ROI_PLAN.md`) ist abgearbeitet oder überholt. Diese Befunde gelten weiter:

- **Die tennis-data-Quoten sind Schlussquoten ohne Zeitstempel.** Ein Backtest dagegen überschätzt den erreichbaren
  Preis. Aussagen über einen Wett-Edge brauchen Preise mit Zeitstempel (Markt-Historie, Snapshots bis 27.11.2026).
- **Gegen den scharfen Schlusskurs gewinnt fast kein öffentliches Modell.** Der realistischere Hebel für Wetten ist
  „Markt als Wahrheit, Venues als Opfer“ (Sharp vs. Rest). Das eigene Modell zählt nur als Korrektiv im Blend mit dem
  Markt und nur, wenn es den Markt out-of-sample verbessert (Go/No-Go in `DETAILS.md`).
- **Eine Wettstrategie wird am CLV gemessen,** nicht am kurzfristigen Gewinn. Der CLV sagt nach rund 200 Wetten
  etwas, der Yield erst nach Tausenden. Schwellen und Segmente werden nur walk-forward gewählt, nie auf dem Testjahr.
- **Kriterium für echtes Geld** aus dem Plan, bis #27 ein Protokoll festlegt: mindestens 300 Papierwetten, CLV im
  Mittel über +2 %, untere Grenze der Yield-KI über 0 nach Steuer und Gebühren. Vorher rechtlich prüfen, ob Polymarket
  und Kalshi aus Deutschland nutzbar sind (Kalshi im Wesentlichen nur USA). Unabhängig vom Plan verlangt die Doku der
  Venues ([`DETAILS.md`](DETAILS.md#evaluation)), vor echtem Einsatz die RET-Regeln jedes Anbieters in den AGB zu prüfen.

## Milestones

Reihenfolge ist Priorität. Innerhalb eines Milestones gilt die Reihenfolge im Übersichts-Issue.

| Milestone | Ziel | Übersicht |
|---|---|---|
| **M0 Betrieb & Fundament** | Loops laufen, Baseline stimmt, Experimente sind mit einem Befehl messbar, der Ledger sammelt | #66 |
| **M1 Datenintegrität** | Identitäten, Scores, Ränge und Überwachung seit dem Sackmann-Ende | #67 |
| **M2 Modell** | Features und Ratings, jedes Issue ein Experiment | #68 |
| **M3 Produkt** | Dashboard (Heute, Track Record, Data Health), Modell-Versionen, Tageslauf, Aufräumen | #69 |
| **M4 Edge-Forschung** | festes Protokoll, Paper v2 auf reparierten Daten, genau ein neuer Timing-Backtest | #70 |

Seit dem 27.11.2026 läuft nichts dauerhaft (siehe „Entscheidungen“): Snapshots, Paper-Trading und Ledger ruhen.
M3 darf parallel zu M2 laufen, sobald der Ledger Daten hat.

## Entscheidungen

| Datum | Entscheidung | Grund |
|---|---|---|
| 15.11.2026 | North Star ist der Gap zum Markt, nicht der Wett-Yield | Der Gap ist auf Tausenden Matches messbar, ein Yield erst nach Tausenden Wetten |
| 15.11.2026 | Daten vor Modell (M1 vor M2) | Ein großer Teil des WTA-Gaps 2026 war ein Namensfehler (Diagnose in `BASELINE.md`), ITF läuft ohne Scores |
| 15.11.2026 | Transformer wird Legacy (#26, #55) | gbdt ist das Live-Modell, der Transformer wird im Walk-forward nicht neu trainiert, die Hebel liegen woanders |
| 15.11.2026 | Experimente nur nach Protokoll, Holdout 2025–2026 | Schutz vor Überanpassung an den Backtest, Anlass war das falsche Timing-GO vom 27.10. |
| 15.11.2026 | Wetten eingefroren: keine neuen Strategien oder Regeln vor M1 | Paper v1 ist NO-GO, und es lief auf den schlechtesten Daten |
| 15.11.2026 | Features mit Marktwissen (#49) sind für die Prognose erlaubt, werden aber getrennt ausgewiesen | Sie nutzen nur frühere Preise, verändern aber die Aussage „Modell gegen Markt" |
| 27.11.2026 | **Kein Dauerbetrieb.** Paper-Loop, Odds-API-Abfrage und Nightly sind als geplante Aufgaben deaktiviert. Gearbeitet wird mit einzelnen Benchmarks auf Abruf. Prediction-Ledger (#38), Tageslauf (#57) und die Dashboards „Heute“ und „Track Record“ (#58, #59) sind bis dahin zurückgestellt | Daniel: Das Projekt ist kein Produktivsystem zum Wetten, solange kein Modell den Markt schlägt. Preis dafür: Quoten-Snapshots und Orderbücher aus dieser Zeit fehlen später und lassen sich nicht nachholen. Wieder einschalten erst, wenn der Backtest ein GO liefert |
| 11.12.2026 | Transformer aus `main` entfernt (#91), torch fällt als Abhängigkeit weg. Der letzte Stand liegt auf dem Branch `transformer-legacy` (= `main` 3aeafa7) | Daniel: Legacy seit 15.11., kein Einfluss auf gbdt, Elo oder Features; ein Branch statt Tag, weil er den Transformer selbst geschrieben hat |
| 11.12.2026 | **Wett-Spur aufgeteilt (#94, Option 2).** Aus `main` gelöscht: Collector (`odds/collect.py`, `odds_api.py`, `softbooks.py`), die Live-Abfragen in `odds/polymarket.py` und `odds/kalshi.py`, `src/paper/`, die Dashboard-Seite Paper-Trading, `scripts/windows/` und Playwright in `requirements.txt`. Der Stand liegt auf dem Tag `betting-frozen` (= `main` 3aeafa7). In `main` bleibt, was #64 braucht: Historie laden und lesen (`odds/history.py`, `python -m src.odds.history`), `schema.py`, `matching.py`, `report.py` und `evaluation/timing.py` | Daniel: Die Spur ruht seit 27.11. bis zu einem GO, trotzdem musste jede Refaktorierung rund ein Drittel des Produktionscodes mitziehen. #64 rechnet den Timing-Backtest auf der Historie, nicht auf Snapshots; der Gap zum Markt nutzt die tennis-data-Quoten. Wiederbelebung erst nach GO, dann vom Tag aus |
| 11.12.2026 | **Vorschlag (#85), gilt mit dem Merge und vor dem nächsten gemessenen Experiment:** Konfidenzintervalle und p-Werte für den Gap zum Markt, `go_no_go`, die Segmente und die Annahmeregel (`compare_to_base`) werden mit Block-Bootstrap über Turnier × Woche gerechnet, der Diebold-Mariano-Test cluster-robust auf denselben Clustern. Spieler-Woche steht nur zum Vergleich bereit (`--cluster player_week`), der naive Bootstrap bleibt mit `--cluster none`. Die Schwellen der Annahmeregel und von Go/No-Go bleiben unverändert. Log-Einträge vor diesem Datum (#37, `gbdt:seed=1`) sind naiv gerechnet und bleiben so stehen | Matches einer Turnierwoche sind nicht unabhängig, das naive KI ist im Zweifel zu eng. Die Wahl des Clusters stand im Issue fest, bevor gemessen wurde, und fällt vor dem nächsten Experiment, damit sie nicht nach einem Ergebnis getroffen wird. Gemessen auf gespeicherten Vorhersagen ist die Block-KI nur 0 bis 13 % breiter (`BASELINE.md`, „Block-KI (#85)“), die Umstellung kostet also kaum Trennschärfe |
| 18.12.2026 | **Externer Benchmark 0,565 und Abbruchkriterium.** Ein internes Modell („Astra 6.3“) erreicht laut Daniel Log Loss 0,565 auf der Haupttour der letzten zwei Jahre, mit öffentlich zugänglichen Daten. Das gilt als Referenz, nicht als neue Annahmeregel. Zum Vergleich ([`BASELINE.md`](BASELINE.md#atp-haupttour-mit-scharfem-preis), ATP, Haupttour mit scharfem Preis): Markt 0,6036 (2025) und 0,5990 (2026), gbdt 0,6127 und 0,6061. 0,565 liegt also rund 0,035 unter dem Schlusskurs, gbdt rund 0,009 darüber. Verglichen wird mit 0,565 nur bei der Abnahme eines Milestones auf dem Holdout, entschieden wird weiter auf 2021–2024. Die Arbeit am Modell gilt erst als ausgeschöpft, wenn alle vier Punkte gelten: (1) alle Issues aus M1 mit Modellwirkung und alle aus M2 sind nach `EXPERIMENTS.md` gemessen und im Log; (2) eine Lernkurve (Training auf 50, 75 und 100 % der Jahre vor dem Fenster) ändert den Log Loss auf der Haupttour zwischen 75 und 100 % um weniger als die Rauschgrenze; (3) ein zweites, anders gebautes Modell auf denselben Daten liegt innerhalb der Rauschgrenze von gbdt oder schlechter; (4) die letzten drei Experimente bringen zusammen weniger als die Rauschgrenze. Kommt ein Lauf in die Nähe von 0,565 oder unter den Markt, folgt vor jeder Annahme eine Prüfung auf Leck | Daniel: Benchmark aus dem eigenen Haus. Ein Beweis, dass kein Modell besser werden kann, ist nicht möglich; diese vier Punkte sind der messbare Ersatz und stehen fest, bevor gemessen wird |
| 18.12.2026 | **Standardmodell nach #47:** (a) Das Standard-gbdt nutzt je Tour Feature-Gruppen (`feature_groups.DEFAULT_GROUPS`): ATP und WTA `serve` + `elox`. `gbdt` meint damit ab diesem Datum ein anderes Modell als in `BASELINE.md` und in den Log-Zeilen bis 18.12.2026; das alte heißt `gbdt.plain`, die Log-CSV hat dafür die Spalte `basis`. (b) Eine nach der Messung vorgeschlagene Zusatzregel („eine Kombination nur, wenn jede Gruppe darin einzeln besteht“, sie hätte ATP auf `elox` beschränkt) ist **abgelehnt**. Es gilt die geschriebene Annahmeregel: ATP `gbdt.serve.elox` erfüllt Punkt 1 bis 4 (Haupttour −0,0024, KI [−0,0039, −0,0011], 13/16, ITF −0,0035). (c) Punkt 5 (live verfügbar) ist noch nicht geprüft: `serve` braucht Aufschlag-Stats, `elox` Scores, beide fehlen live zum Teil (`DETAILS.md`, „Bekannte Lücken, Punkt 5“). Vor der endgültigen Übernahme eine Messung mit `--mask-scores`/`--mask-stats` ins Log; bestehen die Gruppen dort nicht, fällt das Standardmodell auf `gbdt.plain` zurück (`DEFAULT_GROUPS` leeren und Live-Modell neu trainieren) | Daniel, 18.12.2026: (b) abgelehnt, weil Regeln nicht nach dem Ergebnis geändert werden; die Annahmeregel prüft ITF (Punkt 3) bereits für die Kombination. (c) ist nach `EXPERIMENTS.md` Pflicht: ein Feature, das im Betrieb fehlt, zählt nicht |
| 19.12.2026 | **Punkt 5 für #47 (Maskenlauf):** Mit Scores und Stats maskiert wie live (`DETAILS.md`, „Bekannte Lücken“; ATP: ITF ganz, Challenger 37 %, Stats Haupttour 14 %; WTA: ITF ganz, Haupttour 42 %) besteht WTA `serve` + `elox` gegen `gbdt.plain` (Haupttour −0,0025, KI [−0,0046, −0,0006]). ATP besteht weder `serve` + `elox` (Haupttour −0,0012, KI [−0,0028, +0,0003]; ITF +0,0024, signifikant schlechter) noch `elox` allein (Haupttour +0,0005; ITF +0,0019). Nach (c) vom 18.12.2026 fällt ATP auf das Modell ohne Gruppen zurück: `DEFAULT_GROUPS['atp'] = ()`. Die ATP-Messungen von #48, #51 und #54 gegen `serve` + `elox` gelten damit nur noch als Hinweis; die Kombination M2 wird auf ATP gegen die neue Basis gemessen | Daniel, 19.12.2026: „mach einfach weiter“, Anwendung der geschriebenen Regel (c) |
| 19.12.2026 | **Standardmodell nach der Kombination M2 (#68):** ATP `activity` + `context` + `speed` mit Vorgeschichte ab 2005 (gegen das Modell ohne Gruppen, maskiert wie live: Haupttour −0,0032, KI [−0,0051, −0,0014], 13/16), WTA `serve` + `elox` + `activity` mit Vorgeschichte ab 2005 (gegen `serve` + `elox`: −0,0047, KI [−0,0066, −0,0028], 15/16; maskiert wie live: −0,0043, KI [−0,0059, −0,0026], 15/16). Die Teile allein bestehen auf ATP nicht, erst die Kombination mit der Historie; drei Kombinationen wurden gemessen, die beste übernommen (Auswahl-Effekt, der Holdout bei der Abnahme von M2 prüft ihn). `lefty`, `venue` und `matchup` statt `speed` verworfen. Neu: `DEFAULT_HISTORY` in `feature_groups.py`, Live-Pfad mit Vorgeschichte, W/O, Turnier und Runde | Annahmeregel Punkt 1 bis 5; Daniel, 19.12.2026: „Ja, mach weiter“ |
| 20.12.2026 | **Spielplan auf Abruf (Vorschlag für PR #125, gilt ab Merge).** CourtIQ liest beim Öffnen und manuellen Aktualisieren Spielplan und Ergebnisse aus der öffentlichen Kalshi-API. Kein periodischer Abruf, keine Speicherung von Marktpreisen, kein Neustart der Wett-Spur. | Die lokalen Ergebnisdateien enthalten keine anstehenden Begegnungen. So bleibt der Spielplan mit der Entscheidung gegen Dauerbetrieb vom 27.11. vereinbar. |
| 20.12.2026 | **Spielerprofile und Belastung (#127)** bleiben auf ATP und WTA außerhalb des Standards. Alle acht Intervalle der Haupttour schließen die Null ein. Am nächsten kam ATP `style.response` mit −0,000499 und 12/16 besseren Quartalen. Die Verbesserung unterschreitet die Rauschgrenze knapp, auf ITF verschlechtert sich die Prognose signifikant. | Annahmeregel unverändert angewandt, [Messung vom 20.12.2026](BASELINE.md#spielerprofile-und-belastung-127) und [Log](experiments/log.csv). |
| 20.12.2026 | **Aufschlag- und Returnvektoren (#143, #147)** bleiben außerhalb des Matchmodells. | In der [Punktdiagnose](EXPERIMENTS.md#punktprognosen-auf-der-haupttour-147) verschlechterte die Interaktion die Prognose auf beiden Touren gegenüber der reinen Stärke. Kein Markttest. |
| 21.12.2026 | **Persönliche Stilreaktion (#144)** nach der Simulation stoppen. | Gegen die gemeinsame Reaktion kein Gewinn bei kleinen eingebauten Effekten und 60 Matches pro Person. [Simulation](EXPERIMENTS.md#individuelle-reaktionen-in-der-simulation-144). |
| 22.12.2026 | **Der Holdout beginnt neu am 01.01.2027 (#86).** 2025–2026 gilt als verbraucht. Neuer Holdout sind alle Matches ab dem 01.01.2027. Bis zur Abnahme wertet niemand ein Modell darauf aus. Entschieden wird weiter nur auf 2021–2024, die Annahmeregel bleibt unverändert. 2025–2026 bleibt nutzbar für Baseline, Rauschgrenze, Datenkorrekturen und Diagnose, nicht für Entscheidungen, und ein Ergebnis dort ist kein Out-of-sample-Beleg. Die Abnahme von M2 (#68) und der einmalige ATP-Lauf aus #162 wechseln auf den neuen Holdout. Ende des Fensters und Mindestzahl der Matches werden hier eingetragen, bevor jemand hineinsieht. Offen: Der Benchmark 0,565 (18.12.2026) stammt aus den letzten zwei Jahren, also ungefähr 2025–2026. Ob der Vergleich dort bleibt, ist nicht entschieden | Daniel, 22.12.2026: „Start in 2027“. Auf 2025–2026 waren die Baseline je Jahr, die Wirkung von #40 und #76 und die Rauschgrenze schon gemessen und berichtet. Preis dafür: Die Abnahme wartet auf neue Matches, auf der ATP-Haupttour mit scharfem Preis rund 2.500 im Jahr (`BASELINE.md`) |
| 24.12.2026 | **Die Rauschgrenze steigt von 0,0005 auf 0,0007 (#84).** Punkt 4 der Annahmeregel verlangt damit auf der Haupttour mindestens 0,0007 (`NOISE_LL`), für alle Experimente ab diesem Datum. Frühere Entscheidungen bleiben stehen, das Standardmodell ändert sich nicht (als Kombination angenommen, ATP −0,0032, WTA −0,0047). Von den einzeln angenommenen Varianten läge nur ATP `gbdt.speed` (−0,0006) darunter, sie gilt seit dem 19.12.2026 ohnehin nur als Hinweis. Das Abbruchkriterium vom 18.12.2026 (Punkte 2 bis 4) benutzt dieselbe Grenze und wird dadurch etwas leichter erfüllt. Offen: Der einmalige ATP-Lauf aus #162 wurde ausdrücklich mit 0,0005 vorregistriert. Welche Grenze dort gilt, wird hier eingetragen, bevor jemand in den Holdout sieht | Daniel, 24.12.2026: „Auf 0,0007 anheben“. Zehn Seeds statt drei: Auf ATP liegen 95 % der Seed-Paare bis zu 0,00065 auseinander, auf WTA bis zu 0,00050 ([Messung](BASELINE.md#rauschgrenze)). Die Lesart (größere der beiden Touren, aufgerundet auf 0,0001) stand vor der Messung im Issue. Auf 2021–2024 mit Refit je Quartal ist das Rauschen vermutlich kleiner, die Grenze ist also eher vorsichtig |
| 25.12.2026 | **Aliase aus dem Rückblick sind für Spielernamen erlaubt (#41, PR #173).** Entscheidung von Daniel, vor dem Merge. Das weicht von der Notiz vom 21.12.2026 in #41 und vom Stand in #128 ab („ohne rückwirkende Aliase“). Eine Schreibweise kommt in `src/sources/aliases.csv`, wenn an mindestens drei Tagen dasselbe Match in zwei Quellen steht oder das Geburtsdatum passt, wenn höchstens ein Zehntel dieser Matches verschiedene Sieger nennt und wenn der Beleg in `note` steht. Neue Aliase gelten erst ab dem Jahr in `since` (hier 2025), das Dev-Fenster erreichen sie nicht. Die 48 Einträge und diese Regel sind zusammen entstanden, die Regel war also nicht vorab festgelegt. Ausnahmen sind „Faris Zakaria“, die zweite Schreibweise eines so belegten Spielers, und die zwei Einträge zu J. J. Wolf (nur Initialen). | Die Regel in `resolve_markets` wirkt nur nach vorn und erreicht Schreibweisen aus TML und ESPN nicht. Ein Alias legt fest, wer jemand ist, nicht wie ein Match ausging. Preis dafür: Die Daten ab 2025 sehen im Rückblick etwas vollständiger aus, als sie live gewesen wären. Das Dev-Fenster 2021–2024 ändert sich nicht ([Messung](EXPERIMENTS.md#markt-namen-über-dasselbe-match-41)). |
| 02.01.2027 | **Live-Quoten-Seite entfernt (#102).** `/scraper/tennis/` (Tipico und bwin über Playwright, Value Bets) ist samt Scraper, Value-Logik und Tests aus `main` gelöscht. Ein früherer Stand liegt auf dem Tag `betting-frozen` unter `betscraper/` | Daniel: „ja entferne sie“. Die Seite gehörte zur eingefrorenen Wett-Spur, #94 hatte sie nicht erfasst |
| 02.01.2027 | **Alte Jahre als Gegenprobe (#193, Vorschlag, gilt ab Merge).** 2015–2020 dient einmalig als Gegenprobe für #162, mit unveränderten Einstellungen. Aus diesem Fenster wird nichts übernommen. Entschieden wird weiter auf 2021–2024, die Annahmeregel bleibt unverändert | Der Holdout hat auf der ATP-Haupttour nur rund 2.500 Matches im Jahr, für einen Effekt um 0,0009 zu wenig. Einschränkung: L2 wurde in #162 auf 2017–2020 gewählt, das Fenster ist also nicht ganz unabhängig |
| 02.01.2027 | **Vortrainiertes Tabellenmodell als Experiment (#198, Vorschlag, gilt ab Merge).** Ein fertig vortrainiertes Modell darf einmal gegen gbdt gemessen werden. Kein eigenes Training eines neuronalen Netzes, kein Umbau des Live-Modells. torch bleibt außerhalb von `requirements.txt` | Daniel, 02.01.2027: „ändere architektur“. Das Experiment beantwortet zugleich Punkt 3 des Abbruchkriteriums vom 18.12.2026 |
| 02.01.2027 | **Eröffnungsquoten nur als Forschung (#196, Vorschlag, gilt ab Merge).** Gemessen wird auf 2021–2024, ob das Modell die Bewegung bis zum Schlusskurs vorhersagt. Das Ergebnis ist kein GO. M4 bleibt eingefroren, eine Strategie daraus braucht die Vorregistrierung nach #27 | Daniel, 02.01.2027: Modell ohne aktuellen Preis und Modell mit Preis, „mach beides“. Der Zeitpunkt der Eröffnungsquote ist unbekannt, ein Vorteil wäre deshalb noch nicht handelbar |
| 02.01.2027 | **Valuebetennis als Quelle bestätigt (#188).** Quoten und Scores dürfen benutzt werden, die Uhrzeiten nicht. Nur private Forschung mit Namensnennung, keine Weitergabe der Rohdaten. Der Einbau läuft über #194 | Daniel, 02.01.2027: „bin einverstanden“. Messung und Fallen in [DATENQUELLEN.md](DATENQUELLEN.md#valuebetennis-geprüft-188). Offen: ob der Anbieter alte Zeilen nachträglich ändert (zweiter Ladetag ab 09.01.2027) |
| 02.01.2027 | **Nachtlauf des Agents über Issues (auf Wunsch von Daniel, gilt ab Merge).** Ein Agent arbeitet nachts auf dem Raspberry Pi eine feste Liste von Issues ab. Messläufe rechnet Kaggle (`src/kaggle_run.py`), nie der Pi. „Kein Dauerbetrieb“ vom 27.11.2026 gilt für Collector, Paper-Trading und Nightly unverändert. | Die Arbeit soll nicht vom Laptop abhängen. Wiederholte Runden gibt es nur am Code, nicht am Messergebnis: Varianten nachzuschieben, bis eine besteht, findet Zufall auf dem Dev-Fenster |

- 21.12.2026 (#149, #151). Kein GBDT-Lauf und kein Videotraining für diese Schlagprofile. Auf beiden Touren
  lag die Korrektur im Mittel hinter dem scharfen Markt und der Kontrolle mit Markt
  ([Experiment-Log](EXPERIMENTS.md#historische-schlagprofile-149-151)). Für neue Fragen zu Schlagfolgen zuerst
  die vorhandene Punktnotation prüfen (#152). #150 bleibt zurückgestellt.

- 22.12.2026 (#162). Marktfehler direkt lernen: ATP besteht mit Live-Lücken die vorab festgelegte Regel denkbar knapp
  (−0,000937, KI [−0,001828, −0,000009], 11/16), WTA zeigt nichts (+0,000052). Der Befund ist ein **Kandidat, keine
  Übernahme**. Er stammt aus dem schon angesehenen Dev-Fenster und hält anderen Bootstrap-Seeds nur in 73 % der Fälle
  stand ([Experiment-Log](EXPERIMENTS.md#marktfehler-direkt-lernen-162)). Kein Nachstellen auf 2021–2024. Ein einziger
  Lauf mit denselben Einstellungen auf dem neuen Holdout ab 2027 (#86, vorher geplant auf 2025–2026) braucht die
  Freigabe von Daniel.

Neue Entscheidungen bitte hier anhängen, mit Datum und Grund.

## Bewusst nicht geplant

- Weiterentwicklung des Transformers oder ein Umbau auf Deep Learning (Ausnahme als Experiment: #198).
- Neue Wettstrategien, bevor das Protokoll (#27) steht und M1 erledigt ist.
- Öffentliches Hosting oder ein kommerzielles Angebot (Lizenzen).
- Live-Wetten (In-Play) und andere Märkte als der Matchsieger.

## Forschungsprogramm 2027

Reihenfolge, Abbruchregeln, nötige Matchzahlen und verworfene Ideen stehen in
[#187](https://github.com/DanielD0304/tennis-market-efficiency/issues/187). Zuerst #188 (freie Quoten bis ITF prüfen),
weil #194, #195 und #196 davon abhängen. #190 (Marktpreis als Lehrer) kann parallel laufen.

## So ist die Arbeit organisiert

- **Issues** sind die einzige Liste. Jedes Issue trägt Befund, Aufgabe, Akzeptanz und, wo sinnvoll, eine Erwartung.
- **Milestones** M0 bis M4, je ein Übersichts-Issue (Label `tracking`) mit Reihenfolge.
- **Labels:** `area:data|model|eval|product|ops|research`, `prio:P0|P1|P2`,
  `type:experiment|bug|feature|chore|spike`, `needs:human` (braucht Daniel: Rechner, Konto, Schlüssel, Entscheidung).
- **Was als Nächstes?** `gh issue list --milestone "M0 Betrieb & Fundament" --label prio:P0 --state open`, dann das
  oberste aus dem Übersichts-Issue.
- **Fertig heißt:** Akzeptanzkriterien erfüllt, Tests grün, Messung im Experiment-Log (auch negative), Doku
  angepasst, PR mit `Closes #N`.
