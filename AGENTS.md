# Arbeitsregeln für KI-Agenten in diesem Repo

Gilt für jeden Agenten (Claude Code, Codex und andere). `CLAUDE.md` verweist nur hierher.

## Worum es geht

Prognose von Tennis-Matches (ATP, WTA; Haupttour, Challenger, ITF) mit dem Markt als Messlatte. Kennzahl ist der
**Gap zum Markt** (Log Loss Modell minus Log Loss Markt, Haupttour, scharfer Preis, Walk-forward). Ziele, Befunde
und Reihenfolge stehen in `docs/ROADMAP.md`, das Messverfahren in `docs/EXPERIMENTS.md`.

## Was als Nächstes dran ist

Die Arbeit steht in den GitHub-Issues, geordnet nach Milestones M0 bis M4. Je Milestone gibt es ein
Übersichts-Issue mit der Reihenfolge (#66 bis #70).

```bash
gh issue list --milestone "M0 Betrieb & Fundament" --state open
gh issue view 66
```

Ohne andere Ansage von Daniel: frühester Milestone mit offenen Issues, darin das oberste offene Issue aus dem
Übersichts-Issue. Issues mit `needs:human` brauchen Daniel (Rechner, Konto, Schlüssel, Entscheidung): vorbereiten,
was geht, dann fragen.

### Forschungsarbeit über mehrere Sitzungen

Wenn Daniel die Modellforschung fortsetzen möchte, koordiniert Codex die Arbeit über
[#128](https://github.com/DanielD0304/tennis-market-efficiency/issues/128). Der dortige Abschnitt
„Aktiver Stand“ verknüpft die Einzel-Issues und laufenden Messungen mit den Milestones.

1. Zu Beginn `gh issue view 128 --comments`, die dort verlinkten aktiven Issues und PRs, `git worktree list`
   und den Stand auf `origin/main` prüfen. Der aktuelle Checkout kann älter als das zuletzt angenommene Modell sein.
2. Vor dem Start einer Messung die in #128 genannten Laufprotokolle, Prozesse und das Experiment-Log prüfen.
   Protokolle können in einem separaten Worktree liegen. Bei einem abgebrochenen Lauf zuerst klären, welche
   Touren bereits vollständig gemessen und eingetragen sind.
3. Am Sitzungsende den aktiven Stand in #128 aktualisieren. Issue, Branch, Commit, PR, Testergebnis und den
   nächsten möglichen Schritt nennen. Bei laufenden Messungen zusätzlich Worktree, lokale Protokollpfade,
   Datenstand und offene Auswertungen angeben. Keine lokalen Rohdaten veröffentlichen.

Ein erfolgreicher Test der Implementierung lässt die Modellentscheidung offen. Ergebnisse stehen im
Experiment-Log, Entscheidungen in der Roadmap. Die Abnahme des Holdouts und die Regeln für M4 bleiben unverändert.

## Ablauf je Issue

Der allgemeine Ablauf von der Vorprüfung bis zum Abschlussbericht steht in `.claude/skills/issue/SKILL.md` (in Claude Code:
`/issue 102`, mehrere nacheinander: `/issue serie`). Die Schritte hier ergänzen ihn und haben Vorrang.

1. Issue ganz lesen, die genannten Dateien ansehen. Stimmt der Befund noch? Die Zahlen stammen vom 15.11.2026.
2. Vorher prüfen, ob schon jemand daran arbeitet (`gh pr list`, `git branch -r`, Kommentare im Issue). Je Issue
   und je Dateibereich nur ein Agent. Branch `<agent>/<thema>` von `main`, also `claude/…` oder `codex/…`.
3. Umsetzen, Tests dazu. `python -m pytest` muss grün sein.
4. Ohne `data/` (Cloud, Raspberry Pi) auf Kaggle messen (siehe „Messen auf Kaggle“), sonst nur Issues ohne Messung
   bearbeiten. Messwerte nie schätzen oder erfinden; was nicht gemessen werden konnte, steht so im PR.
5. Bei allem, was den Log Loss ändern kann: messen nach `docs/EXPERIMENTS.md` und ins Log eintragen, auch bei
   negativem Ergebnis.
6. Doku nachziehen (`docs/DETAILS.md`, bei Kennzahlen `docs/BASELINE.md`, bei Entscheidungen `docs/ROADMAP.md`).
7. PR gegen `main` mit `Closes #N`, Messwerte in die Beschreibung. Daniel mergt.
8. Übersichts-Issue abhaken. Neue Funde als eigenes Issue mit Milestone und Labels anlegen, nicht nebenbei
   miterledigen.

Commit-Nachrichten wie bisher: `add:`, `fix:`, `perf:`, `test:`, `docs:` und ein deutscher Satz.

## Messen auf Kaggle

`src/kaggle_run.py` rechnet den Experiment-Runner auf Kaggle, mit dem committeten Code und den Daten aus dem privaten
Dataset `tennis-m2-data`. Der eigene Rechner kann danach aus sein. Einzelheiten in `docs/EXPERIMENTS.md`.

```bash
python -m src.kaggle_run stand                                                 # zuerst: Läuft schon etwas, ist etwas fertig?
python -m src.kaggle_run start --variants gbdt:seed=1 --issue 52 --tour atp    # je Tour ein Lauf
python -m src.kaggle_run holen <name>                                          # Protokoll zeigen
python -m src.kaggle_run eintragen <name>                                      # Zeilen ins Experiment-Log, auf dem Branch des Issues
```

- Nach dem Start nicht warten: Namen und Befehl in den Draft-PR schreiben, nächstes Issue nehmen. Wer später weitermacht,
  sieht mit `stand`, was fertig und noch nicht eingetragen ist.
- Nur CPU, privat, nur Dev-Fenster. Keinen Lauf starten, bevor Varianten und Erwartung im Issue stehen.
- Hängt das Ergebnis an geänderten Daten (neu gebaute `matches.csv`), zuerst Daniel fragen: Das Dataset wird nur vom Laptop
  aus aktualisiert.

## Nachtlauf und Verbesserungsrunden

Unbeaufsichtigt läuft der Agent nachts auf dem Raspberry Pi über eine feste Issue-Liste von Daniel. Zusätzlich zum Ablauf oben:

- Auf dem Pi (4 GB) keine Messläufe, kein Training und kein `update_data`, nur Code, Tests und Kaggle. Die Tests brauchen rund
  0,4 GB.
- Am Anfang `stand` ansehen und fertige Läufe zu Issues der Liste eintragen und auswerten, bevor neue starten.
- Braucht ein Issue eine Antwort von Daniel: Frage mit Empfehlung ins Issue schreiben, nächstes Issue nehmen.
- **Verbesserung am Code:** Nach jedem Issue prüft eine frische Sitzung den Diff gegen die Akzeptanz und behebt echte Fehler im
  selben PR. Höchstens zwei Runden, Schluss bei einer Runde ohne Fund.
- **Keine Verbesserungsrunden am Messergebnis:** Fällt eine Variante durch, wird sie eingetragen und verworfen. Weitere
  Varianten nachzuschieben, bis eine besteht, findet nur Zufall auf dem Dev-Fenster. Neue Ideen kommen als eigenes Issue.

## Feste Regeln

- **Kein Blick in die Zukunft.** Features, Elo und Fits sehen nur Matches vor dem vorhergesagten Match. Die
  Leakage-Asserts in `evaluation/backtest.py` und `evaluation/predictors.py` und die Tests in
  `tests/test_features.py` bleiben, neue Feature-Gruppen bekommen denselben Test.
- **Den Holdout (ab 01.01.2027) nicht ansehen und nicht darauf abstimmen.** Er dient nur der Abnahme eines Milestones,
  einmal. Entscheidungen fallen auf dem Dev-Fenster 2021–2024. 2025–2026 ist verbraucht (#86): nur für Berichte und
  Datenkorrekturen, nicht für Entscheidungen.
- **Regeln nicht nach dem Ergebnis ändern** (Annahmeregel, Go/No-Go, Schwellen). Wer eine Regel ändern will,
  schreibt das vorher in `docs/ROADMAP.md` unter „Entscheidungen".
- **Keine Daten ins Repo.** `data/` und `models/` sind ignoriert. Tests arbeiten mit erfundenen Zeilen
  (TennisMyLife erlaubt keine Weitergabe der Rohdaten, Sackmann ist CC BY-NC-SA).
- **Zahlen in README und Doku** kommen aus `docs/BASELINE.md` oder dem Experiment-Log, mit Datum und Befehl.
- **Ergebnisse ehrlich berichten.** Ein Feature, das nichts bringt, wird verworfen und eingetragen. Ein Yield ohne
  Konfidenzintervall oder auf wenigen hundert Wetten ist kein Beleg.
- **Wetten:** Die Spur ist eingefroren (M4). Keine neuen Strategien, Schwellen oder Segmente im Paper-Trading ohne
  Vorregistrierung nach #27. Collector, Odds API, Soft-Books, Paper-Trading (`src/paper/`) und die Startskripte
  (`scripts/windows/`) sind seit #94 aus `main` gelöscht und liegen auf dem Tag `betting-frozen`. Nicht in `main`
  zurückholen, solange der Backtest kein GO liefert.
- **Löschen und Überschreiben** (Branches, `data/`, Modelle) nur nach Rückfrage.
- **Kein Dauerbetrieb** (Entscheidung vom 27.11.2026). Die geplanten Aufgaben `TennisPaper`, `TennisOddsApi` und
  `TennisNightly` sind deaktiviert und bleiben es, bis der Backtest ein GO liefert; ihre Skripte gibt es nur noch auf
  dem Tag `betting-frozen`. Daten bei Bedarf einmal mit `python -m src.update_data` aktualisieren, die
  Polymarket-/Kalshi-Historie für #64 einmal mit `python -m src.odds.history`. Keine Loops, Collector oder neuen
  geplanten Aufgaben starten. Ausgenommen ist der Nachtlauf des Agents über Issues (02.01.2027, siehe oben).

## Befehle

```bash
python -m pytest                                    # alle Tests
python -m src.update_data                           # Daten aktualisieren (--full: alles neu)
python -m src.evaluation.backtest --start 2021 --end 2024 --tour atp --models market,rank,elo,elo2,gbdt,stack
python -m src.evaluation.backtest --level all ...   # alle Level auswerten (Standard: Haupttour)
python -m src.evaluation.diagnose --model gbdt         # wo der Gap zum Markt sitzt (data/eval/diagnose.md)
python -m src.evaluation.experiment --variants gbdt.serve --issue 47   # Experiment nach docs/EXPERIMENTS.md
python -m src.kaggle_run stand                      # Messläufe auf Kaggle: start, stand, holen, eintragen
python -m src.models.gbdt --tour atp                # Live-Modell trainieren (auch --tour wta)
python -m src.odds.history                          # Polymarket-/Kalshi-Historie nachladen (einmalig, für #64)
python -m src.evaluation.timing                     # Timing-Backtest (nur nach #64)
cd dashboard && python manage.py runserver          # Dashboard
```

Ein Walk-forward über mehrere Jahre mit gbdt dauert lange. Im Hintergrund starten, `--no-refresh` setzen, wenn
die Daten gerade aktuell sind, und für einen Vorlauf `--gbdt-refit year` nehmen.

## Wo was liegt

| Bereich | Dateien |
|---|---|
| Quellen und Zusammenführung | `src/sources/` (`build.py`: Namen, Duplikate, Level), `src/names.py`, `src/update_data.py` |
| Ratings und Features | `src/elo.py`, `src/features.py`, `src/score.py`, `src/chronology.py` |
| Modelle | `src/models/gbdt.py`, `stack.py`, `calibration.py` |
| Messung | `src/evaluation/` (`backtest.py`, `diagnose.py`, `experiment.py`, `predictors.py`, `metrics.py`, `betting.py`, `venues.py`, `timing.py`, `sharp.py`, `noise.py`) |
| Kaggle | `src/kaggle_run.py` (Messläufe starten, verfolgen, eintragen) |
| Quoten | `src/odds/` (Historie, Matching, Schema, Report); Collector und Paper-Trading auf Tag `betting-frozen` (#94) |
| Live | `src/predict.py` |
| Dashboard | `dashboard/` (Django) |
| Legacy | Der Transformer ist entfernt (#91), der letzte Stand liegt auf dem Branch `transformer-legacy` |

Die Standardgruppen und die Vorgeschichte je Tour stehen seit #126 in `src/feature_groups.py`.
Die Varianten laufen über `src/evaluation/experiment.py` und `metrics.compare_to_base` (#37).
Für historische Marktpreise bleibt die tatsächliche Verfügbarkeit zu prüfen (#49).

## Umgebung

Windows 11, Python 3.13, Git Bash oder PowerShell. `data/matches.csv` hat rund 670.000 Zeilen und 150 MB, also
`pd.read_csv(..., low_memory=False)` und nur die nötigen Spalten laden. Doku und Issues sind auf Deutsch, die
README auf Englisch.
