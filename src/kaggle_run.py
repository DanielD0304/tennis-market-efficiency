"""
Experimente auf Kaggle rechnen statt auf dem eigenen Rechner: starten, Stand zeigen, Ergebnis holen und eintragen.

    python -m src.kaggle_run start --variants gbdt:seed=1 --issue 52 --tour atp
    python -m src.kaggle_run stand
    python -m src.kaggle_run holen tennis-52-atp-1a2b3c4d
    python -m src.kaggle_run eintragen tennis-52-atp-1a2b3c4d

Läuft auf jedem System mit git und der Kaggle-CLI (`pip install kaggle`, steht nicht in requirements.txt), auch ohne data/.
Anmeldung: ~/.kaggle/access_token oder KAGGLE_API_TOKEN. Die Daten liegen im privaten Kaggle-Dataset
<konto>/tennis-m2-data (matches.csv, matches_from2005.csv).

start schickt den committeten Code von HEAD mit, nicht den Arbeitsstand. Der Name des Laufs enthält einen Hash über Code
(src/), Einstellungen und Datenstand: Derselbe Lauf bekommt überall denselben Namen und wird nicht zweimal gestartet. Der
Name steht in der Notiz der Log-Zeile, daran erkennt stand, was schon eingetragen ist.

KAGGLE_RUN_LIMIT=<n> erlaubt höchstens n Starts in 20 Stunden (für unbeaufsichtigte Nachtläufe), 0 verbietet sie.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone

from .evaluation import experiment

REPO_ROOT = experiment.REPO_ROOT
DATASET = 'tennis-m2-data'
OUT_DIR = os.path.join(REPO_ROOT, 'data', 'kaggle')
# Mehr braucht ein Lauf nicht; so landet auch nichts Unnötiges bei Kaggle
CODE_PATHS = ('src', 'docs/experiments', 'docs/EXPERIMENTS.md')
SLUG = re.compile(r'tennis-\d+-(atp|wta)-[0-9a-f]{8}')
LIMIT_HOURS = 20
# Setzt dieses Modul selbst, oder auf Kaggle ohne Sinn
FORBIDDEN = ('--window', '--confirm', '--refresh', '--no-log', '--log-path', '--doc-path', '--no-cache', '--save')

# Läuft bei Kaggle: Code auspacken, Daten verlinken, Experiment-Runner aufrufen, neue Log-Zeilen und Protokoll ablegen
KERNEL = '''
import base64, glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
repo, out = "/tmp/repo", "/kaggle/working"
os.makedirs(repo + "/data", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(repo)
for name in ("matches.csv", "matches_from2005.csv"):
    hit = glob.glob("/kaggle/input/**/" + name, recursive=True)[0]
    print(name, hashlib.sha256(open(hit, "rb").read()).hexdigest()[:12], flush=True)
    os.symlink(hit, repo + "/data/" + name)
shutil.copy(repo + "/docs/experiments/log.csv", "/tmp/log.csv")
shutil.copy(repo + "/docs/EXPERIMENTS.md", "/tmp/EXPERIMENTS.md")
n_before = len(open("/tmp/log.csv", encoding="utf-8").read().splitlines())
cmd = [sys.executable, "-u", "-m", "src.evaluation.experiment"] + ARGS + [
    "--log-path", "/tmp/log.csv", "--doc-path", "/tmp/EXPERIMENTS.md", "--no-cache"]
t0 = time.time()
p = subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     env=dict(os.environ, PYTHONIOENCODING="utf-8"), encoding="utf-8")
with open(out + "/run.log", "w", encoding="utf-8") as f:
    for line in p.stdout:
        print(line, end="", flush=True)
        f.write(line)
rc = p.wait()
lines = open("/tmp/log.csv", encoding="utf-8").read().splitlines()
with open(out + "/log_new.csv", "w", encoding="utf-8") as f:
    f.write("\\n".join([lines[0]] + lines[n_before:]) + "\\n")
import lightgbm, numpy, pandas
META.update(returncode=rc, seconds=round(time.time() - t0), python=sys.version, cpus=os.cpu_count(),
            lightgbm=lightgbm.__version__, pandas=pandas.__version__, numpy=numpy.__version__)
with open(out + "/meta.json", "w") as f:
    json.dump(META, f, indent=1)
sys.exit(rc)
'''


class KaggleError(RuntimeError):
    pass


def git(*args, binary=False):
    p = subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True)
    if p.returncode:
        raise KaggleError(f"git {args[0]}: {p.stderr.decode('utf-8', 'replace').strip()}")
    return p.stdout if binary else p.stdout.decode('utf-8', 'replace').strip()


def kaggle(*args):
    """Ausgabe der Kaggle-CLI. Der Hinweis auf eine neuere Version steht mit in der Ausgabe und wird entfernt."""
    # Die CLI darf in einer eigenen Umgebung liegen, dann zählt der Befehl im PATH
    command = [shutil.which('kaggle')] if shutil.which('kaggle') else [sys.executable, '-m', 'kaggle']
    p = subprocess.run([*command, *args], capture_output=True, encoding='utf-8', errors='replace',
                       env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    text = '\n'.join(x for x in p.stdout.splitlines() if not x.startswith('Warning: Looks like'))
    if p.returncode:
        detail = (p.stderr.strip() or text.strip())[-800:]
        if 'No module named' in detail:
            detail = 'Die Kaggle-CLI fehlt: pip install kaggle'
        raise KaggleError(f"kaggle {' '.join(args[:2])}: {detail}")
    return text


def account():
    hit = re.search(r'username:\s*(\S+)', kaggle('config', 'view'))
    if not hit or hit.group(1) == 'None':
        raise KaggleError("Nicht bei Kaggle angemeldet (~/.kaggle/access_token oder KAGGLE_API_TOKEN)")
    return hit.group(1)


def table(text):
    """CSV-Ausgabe der CLI als Liste von Dicts; Hinweiszeilen davor fallen weg."""
    lines = text.splitlines()
    start = next((i for i, x in enumerate(lines) if x.startswith(('ref,', 'name,'))), None)
    return [] if start is None else list(csv.DictReader(lines[start:]))


def runs(owner):
    """Eigene Läufe dieses Moduls, neueste zuerst: [(Name, Startzeit in UTC)]."""
    found = []
    for r in table(kaggle('kernels', 'list', '--mine', '--sort-by', 'dateRun', '--page-size', '100', '--csv')):
        slug = r['ref'].split('/')[-1]
        if r['ref'] == f'{owner}/{slug}' and SLUG.fullmatch(slug):
            # Ohne Startzeit wartet der Lauf noch: als eben gestartet zählen, sonst umginge er KAGGLE_RUN_LIMIT
            when = (datetime.fromisoformat(r['lastRunTime']).replace(tzinfo=timezone.utc) if r['lastRunTime']
                    else datetime.now(timezone.utc))
            found.append((slug, when))
    return found


def status(owner, slug):
    """'queued', 'running', 'complete', 'error', ... wie Kaggle es meldet, klein geschrieben."""
    text = kaggle('kernels', 'status', f'{owner}/{slug}')
    hit = re.search(r'has status "(?:KernelWorkerStatus\.)?(\w+)"', text)
    if not hit:
        raise KaggleError(f"Stand von {slug} nicht lesbar: {text.strip()[:200]}")
    return hit.group(1).lower()


def check_args(args):
    """Argumente des Experiment-Runners prüfen -> (Issue, Tour)."""
    # Auch Abkürzungen, die argparse annimmt (--conf)
    flags = [a.split('=')[0] for a in args if a.startswith('--')]
    bad = [f for f in flags if any(x.startswith(f) for x in FORBIDDEN)]
    if bad:
        raise KaggleError(f"{', '.join(bad)} geht hier nicht. Gerechnet wird nur auf dem Dev-Fenster, Log und Ausgabe "
                          "setzt dieses Modul.")
    parsed = experiment.parse_args(args)
    if parsed.window != 'dev':
        raise KaggleError("Nur das Dev-Fenster: Der Holdout dient der Abnahme eines Milestones und ist Daniels Entscheidung")
    if parsed.tour not in experiment.TOURS:
        raise KaggleError("--tour atp oder --tour wta angeben: je Tour ein eigener Lauf")
    return parsed.issue, parsed.tour


def run_slug(issue, tour, args, code, data):
    key = json.dumps([list(args), code, data], ensure_ascii=False)
    return f'tennis-{issue}-{tour}-{hashlib.sha256(key.encode()).hexdigest()[:8]}'


def with_note(args, slug):
    """Name des Laufs an --note anhängen, damit er in der Log-Zeile steht."""
    args, mark = list(args), f'Kaggle {slug}'
    for i, a in enumerate(args):
        if a == '--note':
            return args[:i + 1] + [f'{args[i + 1]}; {mark}'] + args[i + 2:]
        if a.startswith('--note='):
            return args[:i] + [f'{a}; {mark}'] + args[i + 1:]
    return args + ['--note', mark]


def kernel_script(code, args, meta):
    return (f'CODE = "{base64.b64encode(code).decode()}"\nARGS = {json.dumps(args)}\nMETA = {json.dumps(meta)}\n'
            + KERNEL)


def kernel_metadata(owner, slug):
    return {'id': f'{owner}/{slug}', 'title': slug, 'code_file': f'{slug}.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'false', 'enable_internet': 'false',
            'dataset_sources': [f'{owner}/{DATASET}'], 'competition_sources': [], 'kernel_sources': []}


def start(args, dry_run=False, log=print):
    """Lauf bei Kaggle starten -> Name. Gibt es ihn schon, wird nichts gestartet."""
    issue, tour = check_args(args)
    if git('status', '--porcelain', '--', *CODE_PATHS):
        raise KaggleError("Ungesicherte Änderungen in src/ oder im Log: erst committen, gerechnet wird HEAD")
    owner = account()
    files = table(kaggle('datasets', 'files', f'{owner}/{DATASET}', '--csv'))
    data = sorted((f['name'], f['size'], f['creationDate']) for f in files)
    if not {'matches.csv', 'matches_from2005.csv'} <= {f[0] for f in data}:
        raise KaggleError(f"Im Dataset {DATASET} fehlen matches.csv oder matches_from2005.csv")
    slug = run_slug(issue, tour, args, git('rev-parse', 'HEAD:src'), data)
    known = runs(owner)
    if slug in dict(known):
        log(f"{slug} gibt es schon ({status(owner, slug)}), nichts gestartet.")
        return slug
    limit = os.environ.get('KAGGLE_RUN_LIMIT')
    if limit:
        since = datetime.now(timezone.utc) - timedelta(hours=LIMIT_HOURS)
        recent = [s for s, when in known if when > since]
        if len(recent) >= int(limit):
            raise KaggleError(f"Grenze erreicht: {len(recent)} Starts in {LIMIT_HOURS} Stunden (KAGGLE_RUN_LIMIT={limit})")
    commit = git('rev-parse', '--short', 'HEAD')
    code = git('archive', '--format=tar.gz', 'HEAD', *CODE_PATHS, binary=True)
    meta = {'slug': slug, 'commit': commit, 'issue': issue, 'tour': tour, 'args': list(args)}
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, f'{slug}.py'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(kernel_script(code, with_note(args, slug), meta))
        with open(os.path.join(folder, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(kernel_metadata(owner, slug), f, indent=1)
        if dry_run:
            log(f"{slug}: nur geprüft, nichts gestartet.")
            return slug
        answer = kaggle('kernels', 'push', '-p', folder)
    # Die CLI meldet manche Fehler nur im Text, mit Rückgabewert 0
    if 'successfully pushed' not in answer:
        raise KaggleError(f"Start fehlgeschlagen: {answer.strip()[-500:]}")
    log(f"Gestartet: {slug} (Commit {commit})")
    return slug


def logged(slug):
    """Steht der Lauf im Experiment-Log, hier oder auf einem Branch von GitHub (Stand des letzten git fetch)?"""
    with open(experiment.LOG_PATH, encoding='utf-8') as f:
        if slug in f.read():
            return 'eingetragen'
    for ref in git('for-each-ref', '--format=%(refname)', 'refs/remotes/origin').splitlines():
        if ref.endswith('/HEAD'):
            continue
        p = subprocess.run(['git', 'grep', '-q', '-F', slug, ref, '--', 'docs/experiments/log.csv'], cwd=REPO_ROOT,
                           capture_output=True)
        if p.returncode == 0:
            return f"eingetragen auf {ref.removeprefix('refs/remotes/')}"
    return ''


def overview(log=print):
    owner = account()
    rows = [(s, when, status(owner, s), logged(s)) for s, when in runs(owner)]
    for slug, when, state, entry in rows:
        todo = entry or {'complete': 'FERTIG, noch nicht eingetragen', 'error': 'FEHLER, Protokoll ansehen'}.get(state, '')
        log(f"{slug}  {state:<9} gestartet {when:%d.%m.%Y %H:%M} UTC  {todo}".rstrip())
    if not rows:
        log("Keine Läufe.")
    return rows


def check_slug(slug):
    if not SLUG.fullmatch(slug):
        raise KaggleError(f"{slug} ist kein Lauf dieses Moduls (tennis-<issue>-<tour>-<hash>)")


def fetch(slug, log=print):
    """Ausgabe nach data/kaggle/<name>/ holen -> Meta-Angaben des Laufs."""
    check_slug(slug)
    owner = account()
    state = status(owner, slug)
    if state not in ('complete', 'error'):
        raise KaggleError(f"{slug} ist noch nicht fertig ({state})")
    folder = os.path.join(OUT_DIR, slug)
    os.makedirs(folder, exist_ok=True)
    kaggle('kernels', 'output', f'{owner}/{slug}', '-p', folder, '--force')
    try:
        with open(os.path.join(folder, 'run.log'), encoding='utf-8') as f:
            log(f.read().rstrip())
        with open(os.path.join(folder, 'meta.json'), encoding='utf-8') as f:
            meta = json.load(f)
    except FileNotFoundError as e:
        raise KaggleError(f"{slug} ist abgebrochen, {os.path.basename(e.filename)} fehlt. Protokoll in {folder}") from e
    log(f"\nAusgabe: {folder}")
    if meta['returncode']:
        raise KaggleError(f"Der Experiment-Runner endete mit Fehler {meta['returncode']}")
    return meta


def enter(slug, log=print):
    """Log-Zeilen eines geholten Laufs ins Experiment-Log eintragen, mit dem Commit, den Kaggle nicht kennt."""
    check_slug(slug)
    if entry := logged(slug):
        log(f"{slug}: schon {entry}.")
        return 0
    folder = os.path.join(OUT_DIR, slug)
    if not os.path.exists(os.path.join(folder, 'meta.json')):
        fetch(slug, log=lambda _: None)
    with open(os.path.join(folder, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    with open(os.path.join(folder, 'log_new.csv'), encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if meta['returncode'] or not rows or any(slug not in r['notiz'] for r in rows):
        raise KaggleError(f"{slug}: kein vollständiges Ergebnis, nichts eingetragen")
    for r in rows:
        r['commit'] = meta['commit']
    experiment.append_log(rows, experiment.LOG_PATH)
    experiment.update_doc(experiment.LOG_PATH, experiment.DOC_PATH)
    log(f"{len(rows)} Zeilen eingetragen: docs/experiments/log.csv, docs/EXPERIMENTS.md")
    return len(rows)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(description="Experimente auf Kaggle starten, verfolgen und eintragen")
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('start', allow_abbrev=False,
                       help="Lauf starten; alle weiteren Argumente wie bei src.evaluation.experiment")
    p.add_argument('--dry-run', action='store_true', help="Nur prüfen und den Namen zeigen")
    sub.add_parser('stand', help="Alle Läufe mit Stand, und ob sie eingetragen sind")
    sub.add_parser('holen', help="Ausgabe nach data/kaggle/ holen und Protokoll zeigen").add_argument('slug')
    sub.add_parser('eintragen', help="Ergebnis ins Experiment-Log eintragen").add_argument('slug')
    args, rest = ap.parse_known_args(argv)
    if rest and args.command != 'start':
        ap.error(f"unbekannte Argumente: {' '.join(rest)}")
    try:
        if args.command == 'start':
            start(rest, args.dry_run)
        elif args.command == 'stand':
            overview()
        elif args.command == 'holen':
            fetch(args.slug)
        else:
            enter(args.slug)
    except KaggleError as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
