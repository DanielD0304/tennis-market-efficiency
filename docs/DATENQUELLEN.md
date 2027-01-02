# Datenquellen für die Modellforschung

Stand 21.12.2026, #154. Bestandsaufnahme für ATP und WTA, Haupttour einschließlich Qualifikation,
Challenger und ITF. Ziel sind Daten, die **vor** einer Prognose verfügbar sind. Hier wurde die
Abdeckung gemessen. Keine der folgenden Zahlen belegt eine Verbesserung des Log Loss.

## Empfehlung

1. **Zuerst #46 und #41.** Rangpunkte und die Art der Turnierteilnahme gehen beim Import verloren.
   `src/context.py` hat schon eine Gruppe `entry` dafür. Vor einem Modelllauf IDs, Turnierstart und
   übereinstimmende Angaben aus mehreren Quellen prüfen. Setzung und Qualifikationsstatus erst
   verwenden, wenn sie feststanden. Größe nur mit historisch gültigem Stand.
2. **Dann #45 und #51.** Die Wochenlisten erlauben einen Vergleich mit den bisherigen fortgeschriebenen
   Rängen und eine Messung des Alters jedes Rangs. Zuerst eine einmalige Abdeckungsprüfung und ein
   Vergleich der widersprüchlichen Zuordnungen. Erst danach ein vorab angemeldeter Test gegen das
   Standardmodell und den scharfen Markt. Rangpunkte sind öffentlich und stark mit Rang korreliert.
   Der Nutzen könnte auf Spieler mit veraltetem Rang beschränkt sein.
3. **Für die körperliche Belastung #156.** Vorhandene Punktdaten enthalten Messungen der Laufwege und
   des Aufschlagtempos. Die nächste Runde desselben Turniers scheidet mit diesem Archiv aus.
   Für taktische Schlagfolgen zuerst #152 prüfen. Beide Wege kosten weniger als Videoannotation.
4. **Kein Abo auf Verdacht.** Die größte Lücke im laufenden Betrieb sind aktuelle Unterklassenergebnisse
   mit Datum, Score und Aufgabe (#44). Für einen Anbieter erst einen anonymisierten Abdeckungsbericht
   oder eine zulässige Stichprobe auf schon bekannten Turnieren verlangen. Keine neue Quelle angebunden.

## Direkt geprüfte Daten

Messstand `4f37227`, Ranglistenabgleich mit Vorjahresliste ab `a0b7e2f`. Im Worktree von #154
mit den Rohdateien des Hauptverzeichnisses ausgeführt.

```powershell
python -m src.evaluation.source_coverage --raw ../../../data/raw --archive
```

Im Hauptverzeichnis mit lokalen Rohdateien reicht `python -m src.evaluation.source_coverage --archive`.
Ohne `--archive` bleibt der Lauf offline. Die Option liest einmalig zehn Punktdateien und zwei
Ranglisten aus dem [festen Mirror von Jeff Sackmanns Daten](https://github.com/Aneeshers/tennis-sackmann-archive/tree/83733587353df8a41f2fd4f516147d5aa83f5a8d)
([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). Nur nichtkommerzielle Forschung.
Die Abfrage schreibt keine Rohdateien. Für die Matchzahlen zählen alle Zeilen der Jahresdateien
2021–2024 vor Bereinigung, Zusammenführung und Preisfilter, einschließlich Qualifikation gemäß
`sackmann.level_of`. Sie sind keine Anzahl spielbarer Prognosen.

| Tour | Level | Zeilen | Rangpunkte beidseitig > 0 (`rank_points_both`) | Größe beidseitig > 0 | Mind. eine Setzung | Mind. ein Entry-Code |
|---|---|---:|---:|---:|---:|---:|
| ATP | Haupttour | 16.982 | 16.754 (98,7 %) | 16.729 | 10.812 | 5.473 |
| ATP | Challenger | 34.096 | 32.982 | 31.773 | 23.490 | 16.780 |
| ATP | ITF | 64.188 | 51.069 | 37.258 | 40.288 | 34.407 |
| WTA | Haupttour | 16.132 | 15.781 (97,8 %) | 8.928 | 10.516 | 4.948 |
| WTA | Challenger | 4.059 | 3.900 | 963 | 2.682 | 1.458 |
| WTA | ITF | 120.396 | 60.647 | 2.655 | 82.640 | 42.232 |

Alle sechs Gruppen enthalten positive Spieler-IDs auf beiden Seiten und positive Feldgrößen in allen
gezählten Zeilen. Das garantiert keine korrekte Identität. Fehlende Entry-Codes oder Setzungen können
reguläre Teilnahme bzw. ungesetzte Spieler bedeuten. `src/sources/common.py` verwirft diese Felder.
Die Haupttour hat in 98,7 % der ATP- und 97,8 % der WTA-Zeilen beidseitig positive Rangpunkte.

**Unabhängige Prüfung der Verknüpfbarkeit innerhalb derselben Datenquelle.** In den Dateien
`{tour}_rankings_20s.csv` sind für Dev 179 verschiedene ATP- und 205 WTA-Listendaten enthalten.
Pro Seite wurde über die Spieler-ID der letzte eindeutige Eintrag mit positivem Rang und Punkten
gesucht, strikt vor Turnierbeginn und höchstens 14 Tage alt. Die Verknüpfung berücksichtigt für
den Jahreswechsel auch Dezember 2020. Nur die beiden jährlichen Hauptdateien
je Saison ohne zusätzliche Qualifikationsdateien. Beide Seiten gefunden bei ATP 11.565 von 11.712
und WTA 10.547 von 10.690. Das ist eine Diagnose für #45. Ein alter Eintrag kann zwischenzeitlich
verfallen sein. Das Datum der Liste beweist keine genaue Uhrzeit der Veröffentlichung. Der Mirror ist
eingefroren und liefert keine laufende Aktualisierung.

### Grand-Slam-Punkte

Zehn Einzeldateien für 2021–2024. Wimbledon und US Open in allen vier Jahren, Australian Open und
Roland Garros nur 2021. Nach Ausschluss von Zeilen ohne gültigen Aufschläger und Punktsieger bleiben
**462.626 Punktzeilen aus 2.526 Match-IDs**. Die folgenden Zahlen beschreiben den Inhalt der benannten
Spalten. Fehlende oder anders codierte Werte bleiben unberücksichtigt.

| Merkmal | Punktzeilen | Interpretation |
|---|---:|---|
| `Speed_KMH > 0` | 341.340 | Mindestens ein Messwert in 1.997 Matches. Wimbledon 2024 nur 132 von 252 Matches. |
| Beide `DistanceRun` positiv | 358.325 | Mindestens ein Treffer in 2.008 Matches. Nullen können auch echte Nullwege sein. |
| `ReturnDepth` gleich D oder ND | 305.796 | Kategorie, keine metergenaue Landeposition. Nicht jeder Aufschlag hat einen Return. |
| `RallyCount > 0` | 354.531 | Definition und Verfügbarkeit je Austragung prüfen. |
| `ServeWidth` befüllt | 356.829 | Feld vorhanden, Codes nicht semantisch validiert. |

Die [Beschreibung der Originalquelle](https://github.com/Aneeshers/tennis-sackmann-archive/blob/83733587353df8a41f2fd4f516147d5aa83f5a8d/slam_pointbypoint/UPSTREAM_README.md)
datiert die Datensammlung auf die Zeit nach dem jeweiligen Turnier. Der Mirror selbst stammt von
2026. Wer Belastung aus der vorherigen Runde testen will, braucht einen nachweislich rechtzeitig
verfügbaren Feed. Als spätere Profilmerkmale wären Laufdistanz pro vergleichbar langem Punkt und
Tempoentwicklung getrennt nach erstem und zweitem Aufschlag denkbar. Beides hängt unter anderem von
Taktik, Belag, Gegner und Messgerät ab. Übertragbarkeit von Grand Slams auf die Tour ist offen.

### Weitere vorhandene Quellen

| Quelle | Sichtung und Entscheidung |
|---|---|
| [TennisMyLife](https://stats.tennismylife.org/tennis-match-database) | Jahresdateien und laufende Turniere. Im [Dateiverzeichnis](https://stats.tennismylife.org/api/data-files) für 2024 ATP, ATP-Qualifikation, Challenger und WTA gefunden. Kein vollständiger ITF- oder WTA-125-Ersatz. Persönliche, Ausbildungs- und nichtkommerzielle Forschungsnutzung, keine Weitergabe der Rohdateien. |
| [tennis-data.co.uk](https://tennis-data.co.uk/data.php) | Die beiden lokal geprüften Excel-Kopfzeilen 2024 enthalten WPts und LPts. `tuk.py` nutzt WRank und LRank, seit #179 auch die Punkte. Nach dem Sackmann-Ende ist das die Quelle für den WTA-Rang, weil TennisMyLife dort teils die Rangliste von nach dem Turnier führt. Historische Matchtage und Marktpreise bleiben wichtig. Nachträgliche Veröffentlichung und kein garantierter Quotezeitstempel. Zugriff kann Registrierung erfordern. |
| ESPN | Der lokale Adapter in `src/sources/espn.py` liest abgeschlossene Hauptfeld-Einzel aus dem undokumentierten Scoreboard. Das Archiv aus #137 hat keine verifizierten Endzeiten. Ein angesetzter Beginn ist kein Messwert für das Spielende. Eine stabile historische Wochenliste für beide Touren konnte ich nicht belegen. |
| [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) | CC BY-NC-SA 4.0. #149 und #151 haben den ersten Markttest abgeschlossen. Die Punktnotation ist teils vollständiger als die Tabellen (#152). Keine nachträgliche Verwendung neuer Versionen und kein Videotraining. |
| GeoNames | In #135 und #137 für Ortsabgleich und Distanzen eingesetzt. Austragungsort und Luftlinie verraten weder tatsächliche Reiseroute noch Ankunftszeit. |
| [Polymarket](https://docs.polymarket.com/) und [Kalshi](https://docs.kalshi.com/) | Der bestehende Adapter nutzt Abrechnungen als lückenhaften Ergebnisersatz für Marktpartien. Ohne belastbare Scores, Aufgaben und vollständigen Spielplan. #28, #41, #75 und #83 vor weiterer Nutzung beachten. M4 bleibt eingefroren. |

TennisMyLife separat am 21.12.2026 stichprobenartig im Speicher gelesen. Die vier Dateien aus
`src.sources.tml.FILES` mit `year=2024` über `BASE_URL` abrufen, CSV mit pandas und
`low_memory=False` lesen und positive Werte beider rank_points-Spalten zählen. ATP Hauptdatei
3.027/3.076 (SHA-256-Präfix 3cb618c71061), ATP Qualifikation 1.317/1.342 (ffb9ad0b9b4b), Challenger
5.887/5.936 (998266479597), WTA 2.641/2.658 (08c1b8ef7c52). ATP-Spieler-IDs sind alphanumerisch.
Niemals ID-Gleichheit zwischen Anbietern voraussetzen. Die WTA-Größen sind auch hier lückenhaft.

## Externe Alternativen

Stand der öffentlichen Dokumentation am 21.12.2026. Anbieterangaben sind keine gemessene Vollständigkeit.
Weder Bestellungen noch Konten, API-Schlüssel, externe Nachrichten oder automatisierte Abfragen
geschützter Portale. Preisangaben in USD laut Anbieter, ohne Steuern und ohne Zusage zu Speicher-
oder Trainingsrechten. Individuelle Nutzungsbedingungen sind vor einem Import zu klären.

### Ergebnisse, Ranglisten und Punktverläufe

| Kandidat | Zugang und Abdeckung | Urteil |
|---|---|---|
| [Live Tennis API](https://livetennisapi.com/pricing) | ATP, WTA, Challenger, ITF und Doppel. Gratis-Schlüssel mit 20 berechtigten Historienabfragen im Monat. Pro 29,99/Monat für umfangreichere Historie und Ranglisten, Ultra 99,99/Monat u. a. für Schlagdaten. | Erster Kandidat für einen kleinen Abgleich zu #44, #45. Die [Bedingungen](https://livetennisapi.com/terms) schränken Speicherung ein. Vor einem Massenimport die gewünschte Aufbewahrung und Modellnutzung klären. |
| [Live Tennis API Research](https://github.com/livetennisapi/livetennisapi-data) | Nichtkommerzielle akademische Forschung und Lehre auf Antrag. Daten ab 2023, frühe Punktverläufe rekonstruiert. Beobachtete UTC-Punktstände erst ab Oktober 2025. | Kein Nachweis historischer Matchenden im Dev-Fenster. Private Projektarbeit erfüllt nicht automatisch die akademischen Voraussetzungen. Die MIT-Lizenz betrifft den Code. |
| [Tennis API von SportsAPI365](https://docs.tennis-api.com/results) | Dokumentiert Ergebnisse beider Touren bis ITF mit Matchdatum ab 2016, Statistiken bei Verfügbarkeit und Kennung für Doppel. [Tarife](https://tennis-api.com/api-pricing/) und Endpunktrechte vorab prüfen. | Zweiter Kandidat für #44 und #73. Spieler 1 ist bei Ergebnissen der Sieger. Vor dem Modell in neutrale Reihenfolge bringen. Matchdatum genügt nicht für Stundenabstände. |
| [API Tennis](https://api-tennis.com/) | Weiterer Anbieter, laut [Leistungsbeschreibung](https://api-tennis.com/blog/tennis-api-data-coverage-explained) Spielpläne, Scores, Statistik und Live-Punkte. 14 Tage Probe, Tarife ab 40/Monat. | Keine verifizierte historische Vollständigkeit nach Runde und Level. Erst mit konkretem Muster prüfen. |
| [Sportradar](https://developer.sportradar.com/tennis/reference/overview) | Ergebnisse, Ranglisten, Zeitverlauf je nach Wettbewerb und Vertrag. [Änderung der Abdeckung](https://developer.sportradar.com/sportradar-updates/changelog/tennis-api-coverage-updates) für die ITF World Tennis Tour ab 2025. | Kein durchgehender ITF-Ersatz für #44. Für ATP-Zeitstempel Vertragsumfang und tatsächliche Ereigniszeiten anfordern. |
| [ITF und Infront](https://www.itftennis.com/media/13885/wtt-data-streaming.pdf) | Offizieller Datenpartner der ITF World Tennis Tour ab 2025. Vertragsweg. | Für ITF relevant, keine verifizierte öffentlich zugängliche historische Vollversorgung mit Qualifikation und Aufgaben. |
| [WTA](https://www.wtatennis.com/rankings-explained) und [Stats Perform](https://www.statsperform.com/products/official-wta-data-streaming/) | Offizielle Rankings bzw. kommerzielle Live- und Schlagdaten. | WTA 125, Qualifikation, Historientiefe, Verzögerung, Kosten und Rechte je Produkt getrennt bestätigen lassen. |
| [ATP Tour](https://www.atptour.com/en/terms-and-conditions-app) und [Tennis Data Innovations](https://www.tennisdata.com/tennis-data-platform) | Rankings, Challenger und ATP-Tourdaten. Für systematische Übernahme von der ATP-Seite ist eine vorherige schriftliche Erlaubnis erforderlich. | Keine automatisierte Übernahme. Vertragliche Datenlieferung gesondert klären. |
| [TennisExplorer](https://www.tennisexplorer.com/), [Flashscore](https://www.flashscore.com/faq/information/), [Sofascore](https://www.sofascore.com/terms-and-conditions) | Ergebnisportale für manuelle Stichproben. Kein verifizierter, für dieses Projekt freigegebener historischer Massenexport. | Keine Importempfehlung. Datenvollständigkeit, Nutzungsrechte, Wiederholbarkeit und Lieferverzug ungeklärt. |
| [UTR](https://www.utrsports.net/pages/engage-api) | Alternatives Rating. Beim Drittanbieter Live Tennis API beginnt die [dokumentierte UTR-Historie](https://docs.livetennisapi.com/changelog) erst im Juli 2026. | Keine belegte lückenlose As-of-Reihe für Dev. Heutige Ratings an historischen Spielen wären ein Datenleck. |

Für **alle ungetesteten Feeds** sind die Abdeckung Juni bis November 2026, der genaue Zeitverzug
nach Matchende, Aufgabekennzeichnung und Vollständigkeit je Qualifikationsrunde offen. #44 bleibt
offen. Vor einer Entscheidung je Quelle auf derselben Referenzliste prüfen, welche abgeschlossenen
Matches, Scores, Aufgaben und W/O fehlen. Hauptfeld und Qualifikation separat messen. Nur Anbieter
mit geklärten Rechten, nachvollziehbarer Zeitsemantik und erfüllter 90-%-Scorevorgabe aus #44
kommen für eine Anbindung infrage. Daniel entscheidet über die Quelle. Keine Holdout-Modellmessung.

### Informationen jenseits der Ergebnisliste

| Gesuchte Information | Zugang und wichtigste Grenze |
|---|---|
| Medizinische Auszeiten und Trainerbesuche | [Live Tennis API, Stoppages](https://docs.livetennisapi.com/players-and-tournaments.html) im Pro-Tarif erst ab **12.09.2026**. Kein Dev-Test möglich. Nur einer Person eindeutig zugeordnete Beobachtungen wären als vor dem Folgematch bekannte Ereignisse nützlich. Eine Unterbrechung ist keine medizinische Diagnose. |
| Vorhand-, Rückhand-, Aufschlag- und Returnqualität | [TennisViz](https://tennisviz.com/about-tennisviz-insights/) und [TDI](https://www.tennisdata.com/insights-one) beschreiben Trackinggrößen. Eine frei nutzbare historische Zeitreihe für unser Vorhaben ist nicht belegt. Die [Rally-API](https://docs.livetennisapi.com/shot-level-rally-data.html) umfasst selektiv annotierte Spiele. Vor Zahlung Überschneidung mit MCP und die damalige Verfügbarkeit prüfen. |
| Ballflug und Positionen | [CourtVision-Archiv](https://github.com/ryurko/hawkeye) mit älteren Australian Open und Roland Garros. Begrenzte Turniere, ungeklärte Weiterverwendungsrechte. Keine breite fortlaufende Datenbasis. Für Video gilt die separate Rechteprüfung aus #150. |
| Wetter und Spielort | [Open-Meteo](https://open-meteo.com/en/docs/historical-forecast-api) hat historische Vorhersagen. [Einzelne Modellläufe](https://open-meteo.com/en/docs/single-runs-api) für ECMWF IFS erst ab März 2024. [Zugangsbedingungen](https://open-meteo.com/en/pricing) beachten. Für frühere Belastung wären gemessene heiße Stunden interessant, für das Ziel nur damals publizierte Prognosen. #73, verlässliche Uhrzeiten und Dachstatus zuerst. |
| Platzgeschwindigkeit | [Tennis Abstract](https://www.tennisabstract.com/cgi-bin/surface-speed.cgi?year=2024) verwendet gegnerbereinigte Assraten. Ähnliche Information ist im ATP-Modell über `speed` enthalten. Keine fertigen Turnierwerte für frühere Runden einsetzen. |
| Zeitlich definierter Markt | [The Odds API](https://the-odds-api.com/sports/tennis-odds.html) bietet kostenpflichtige historische Momentaufnahmen ab 2020 für einzelne Grand Slams, andere Turniere teils erst ab 2024. [Betfair Historical Data](https://historicdata.betfair.com/) bietet verschiedene Datenpakete. Beide könnten die Referenz verbessern. Weder ein zusätzlicher Leistungssensor noch eine Freigabe für Timing-Tests. #83, #64 und die M4-Sperre beachten. |

### Nachtrag vom 02.01.2027: freie Quoten und Zeitstempel

Recherche zu #187. Alle Angaben stammen von den Anbietern. Geprüft ist bisher nur Valuebetennis, siehe den nächsten Abschnitt.

| Quelle | Angebot laut Anbieter | Grenze | Issue |
|---|---|---|---|
| [Valuebetennis](https://www.valuebetennis.com/en/donnees.htm) | 517.969 Matches 2021 bis 2026, ATP und WTA bis ITF, mit Score, Startzeit, Eröffnungsquote und ab März 2022 letzter Quote vor dem Match. CC BY 4.0 mit Namensnennung | Gemessen, siehe [unten](#valuebetennis-geprüft-188). Sieben Tage Verzug, Herkunftsrechte der Quoten offen. Datei 2027 nicht laden (Holdout) | #188, #194 |
| [OddsPapi](https://oddspapi.io/pricing) | 250 freie Abrufe im Monat, historische Pinnacle-Stände mit Zeitstempel | Abdeckung unbekannt, Konto nötig, nur für Stichproben | #200 |
| [Betfair Historical Data, BASIC](https://betfair-datascientists.github.io/data/usingHistoricDataSite) | kostenlos, letzter gehandelter Preis je Minute | Betfair-Konto nötig, Zugang aus Deutschland ungeklärt | noch keins |
| [TennisSharp](https://github.com/TennisSharp/tennis-stats-odds-sample) | vollständiger Datensatz mit Schlussquoten für Januar 2027 angekündigt | noch nicht erschienen, keine Weitergabe erlaubt | noch keins |

### Valuebetennis geprüft (#188)

Stand 02.01.2027. Messung mit `src/evaluation/vbt_audit.py` gegen `data/matches.csv` vom 27.11.2026
(SHA-256-Präfix `ec05a37a3d94`). Die Schwellen standen vorher im Issue. Keine Modellwirkung, nichts ist eingebaut.

```powershell
python -m src.evaluation.vbt_audit --download     # etwa 80 MB nach data/raw/vbt/<Ladetag>/, prüft SHA-256 und Kopfzeile
python -m src.evaluation.vbt_audit                # alle Tabellen, --tour atp|wta für eine Tour (je rund 2 Minuten)
python -m src.evaluation.vbt_audit --stability    # ältesten gegen neuesten Ladetag vergleichen
```

Der Uhrzeitvergleich braucht das ESPN-Archiv aus #137 unter `data/raw/match_times/`. Die Datei 2027 ist Holdout und
wird vom Skript nicht geladen.

| Teil | Schwelle für „gut“ | Gemessen | Urteil |
|---|---|---|---|
| Zuordnung Haupttour | ≥ 90 % gefunden, ≤ 0,5 % anderer Sieger | ATP 94,4 %, WTA 93,2 %, anderer Sieger höchstens 0,03 % je Jahr | **benutzen**, Lücken 2024 beachten |
| Schlusskurs | Median ≤ 1 Punkt, 95 % unter 3, Log Loss −0,002 bis +0,003 | Median ATP 0,32, WTA 0,25, 95. Perzentil 2,28 und 2,45, Log Loss −0,0003 und −0,0001 | **benutzen**, März bis September 2022 mit Filter |
| Preise Challenger und ITF | ≥ 20.000 Matches von 03/2022 bis 12/2024 | 76.322 gespielte Matches mit Eröffnung und Schluss | **benutzen** (#195) |
| Scores ITF seit 06/2026 | ≥ 90 % | ATP 96,3 %, WTA 96,6 % unserer ITF-Matches | **benutzen** (#44) |
| Uhrzeiten | ≥ 80 % der Haupttour bekannt | 93 bis 97 % je Jahr | Schwelle erfüllt, aber nur **angesetzte** Zeiten. **Daniel entscheidet**, Empfehlung: nicht als Startzeit benutzen |
| Stabilität | keine Schwelle | offen, zweiter Ladetag frühestens 09.01.2027 | offen |

**Zuordnung** (Anteil unserer Matches, zu denen der Anbieter eine Zeile hat, in Prozent):

| Tour | Level | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---:|---:|---:|---:|---:|---:|
| ATP | Haupttour | 98,8 | 98,1 | 98,2 | 79,2 | 96,6 | 96,8 |
| ATP | Challenger | 99,6 | 99,7 | 99,2 | 85,7 | 99,5 | 98,5 |
| ATP | ITF | 98,1 | 98,6 | 98,4 | 85,9 | 98,4 | 96,8 |
| WTA | Haupttour | 97,6 | 93,6 | 92,9 | 80,0 | 97,8 | 98,1 |
| WTA | Challenger | 98,0 | 93,6 | 95,9 | 86,5 | 97,1 | 97,6 |
| WTA | ITF | 90,7 | 93,1 | 93,5 | 76,5 | 96,7 | 96,7 |

Alle gefundenen Zeilen haben einen Score. Anderer Sieger höchstens 0,2 % in jeder Zelle.

**Schlusskurs je Level** (Anteil der Zeilen des Anbieters in Prozent, 2021 gibt es keinen):

| Tour | Level | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---:|---:|---:|---:|---:|
| ATP | Haupttour | 68,6 | 92,2 | 88,5 | 91,9 | 91,5 |
| ATP | Challenger | 52,4 | 79,8 | 82,7 | 87,6 | 87,8 |
| ATP | ITF | 31,5 | 29,8 | 13,9 | 28,1 | 36,2 |
| WTA | Haupttour | 72,0 | 92,1 | 92,0 | 92,3 | 90,0 |
| WTA | Challenger | 87,5 | 85,2 | 92,8 | 91,3 | 89,7 |
| WTA | ITF | 39,4 | 36,6 | 23,7 | 33,5 | 43,5 |

**Gegen Pinnacle aus tennis-data**, Haupttour, beide ohne Marge (`power_fair`). Abstand in Prozentpunkten von 03/2022 bis
01/2026, Log Loss nur bis 12/2024 mit Block-Bootstrap über Turnier und Woche. Negativ: Valuebetennis besser.

| Tour | Preis | Matches | Median | 95. Perzentil | über 3 Punkte | Log Loss (Matches) | Differenz | 95-%-KI |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ATP | Eröffnung | 8.953 | 2,22 | 7,58 | 37,9 % | 0,5826 (6.535) | +0,0025 | [+0,0004, +0,0045] |
| ATP | Schluss | 8.815 | 0,32 | 2,28 | 2,1 % | 0,5785 (6.399) | −0,0003 | [−0,0012, +0,0005] |
| WTA | Eröffnung | 8.244 | 2,24 | 7,69 | 38,0 % | 0,5877 (5.948) | +0,0043 | [+0,0025, +0,0060] |
| WTA | Schluss | 8.182 | 0,25 | 2,45 | 3,0 % | 0,5829 (5.890) | −0,0001 | [−0,0011, +0,0008] |

Der Schlusskurs verhält sich wie Pinnacle, 27 % (ATP) und 35 % (WTA) der Paare sind auf zwei Stellen gleich.

**Fallen für alle, die die Daten benutzen:**

1. **Zwei Löcher in 2024.** Vom 24.01. bis 09.03. und vom 12. bis 22.10.2024 fehlen fast alle Matches auf allen Leveln.
   Auch Januar 2021 ist lückenhaft. Merkmale aus der Historie dürfen dort nicht „keine Matches“ lesen.
2. **Einzelne Preise aus dem laufenden Match.** Zwischen März und September 2022 steht bei zehn Haupttour-Matches der
   Schlusskurs mehr als 10 Punkte näher am späteren Sieger als Pinnacle, bei zweien weiter weg. Das Extrem ist Martin gegen
   Kokkinakis in Atlanta 2022 (Pinnacle 5,88, Valuebetennis rund 1,0 auf den Sieger). Seit Oktober 2022 ist das Verhältnis
   unauffällig. Für Challenger und ITF fehlt der Vergleich mit Pinnacle. Auf ITF-Level sind Sprünge über 15 Punkte zum
   späteren Sieger von April bis Dezember 2022 fast doppelt so häufig wie von ihm weg (89 zu 48). Für #195 deshalb vorab
   festlegen, ob 2022 weggelassen wird.
3. **Die Spielerreihenfolge verrät den Sieger.** Ohne Schlusskurs gewinnt Spieler 1 in 63 bis 75 % der Zeilen, mit
   Schlusskurs in rund 51 %. Nie `joueur1` als Seite A übernehmen.
4. **Fehlende Quoten sind nicht zufällig.** Bei ITF hat nur ein Siebtel bis gut zwei Fünftel der Zeilen einen Schlusskurs.
5. **Level anders benannt.** W25 bis W100 heißen beim Anbieter „Challenger“, bei uns ITF. `vbt_audit.levels` rechnet um.

**Uhrzeit.** Der Anbieter nennt das Feld selbst „Scheduled match date and time, UTC“. 95 % (ATP) und 96 % (WTA) der Zeiten
liegen auf einer vollen oder halben Stunde, bei ESPN 29 % und 19 %. Der Anbieter liegt im Median 120 und 115 Minuten vor ESPN,
nur 36 % und 33 % weichen höchstens eine Stunde ab. Auch ESPN ist kein verifizierter Beginn. Auf der Haupttour stimmt der Tag
nur bei 67 % (ATP) und 68 % (WTA) mit unserem Matchdatum überein, bei einem Viertel liegt er einen Tag davor. Das passt zu einem
Ansetzungstag je Runde, der nicht nachgeführt wird, ist aber nicht bewiesen. Bei Challenger und ITF stimmen 96 bis 98 %,
geprüft aber fast nur an Matches aus 2026. Für #73 taugt der Tag unterhalb der Haupttour als Kandidat, für Erholung in
Stunden (#137) taugt die Uhrzeit nicht.

**Grenzen der Messung.** Die ITF-Scores seit Juni 2026 sind an unseren Zeilen gemessen, also an Matches mit einem
Prediction Market. Vollständigkeit für alle ITF-Matches belegt das nicht, für 2021 bis 2023 fand sich aber auch von Sackmanns
ITF-Liste 91 bis 99 %. Ob alte Zeilen später geändert werden, zeigt erst der zweite Ladetag.

**Prüfsummen** (SHA-256-Präfix, identisch mit der Angabe auf der Anbieterseite): 2021 `3d7ed43f92a4`, 2022 `759d63db398f`,
2023 `776e46f61f3a`, 2024 `586211e9b18a`, 2025 `4731e63083ec`, 2026 `87dfb4b89927`. 517.969 Zeilen, keine doppelte `match_id`.

**Rechte**, gelesen am 02.01.2027. Die freien CSV-Dateien stehen laut Anbieter unter
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), auch kommerziell, mit dieser Namensnennung: *Valuebetennis, Tennis
results and odds since 2021, https://www.valuebetennis.com/en/donnees.htm*. Offen bleibt, ob er alles davon lizenzieren darf:
Seine [Methodik](https://www.valuebetennis.com/en/methodologie.htm) nennt Pinnacle als Referenz für die Quoten und Jeff
Sackmann (CC BY-NC-SA 4.0) als Quelle. Deshalb nur private, nichtkommerzielle Forschung und keine Weitergabe der Rohdaten.

## Was offen bleibt

Ein höherer Datenumfang garantiert keinen Informationsvorsprung gegenüber dem Markt. Erst
Quellenausfälle und Identitätsfehler quantifizieren, danach ein eng begrenztes Experiment zu #46
mit den bestehenden Annahmeregeln. Für eine teure Quelle vor dem Kauf einen eindeutigen Mehrwert
gegenüber den oben gemessenen Beständen und eine historische Verfügbarkeit zum Prognosezeitpunkt
verlangen. Die Recherche erfasst die Projektquellen und die hier aufgeführten Alternativen.
Nichtöffentliche Verträge und Inhalte hinter Logins wurden nicht geprüft.
