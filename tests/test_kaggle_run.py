"""Kaggle-Läufe (src/kaggle_run.py) ohne Netz: Die Kaggle-CLI ist durch eine Attrappe ersetzt."""
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from src import kaggle_run as kr
from src.evaluation import experiment

ARGS = ['--variants', 'gbdt:seed=1', '--issue', '37', '--tour', 'atp']
FILES = "Hinweis\nname,size,creationDate\nmatches.csv,10,2026-12-27\nmatches_from2005.csv,20,2026-12-27\n"


class FakeKaggle:
    def __init__(self):
        self.kernels, self.pushed, self.state, self.answer = {}, [], 'COMPLETE', 'Kernel version 1 successfully pushed.'
        self.files, self.output = FILES, {}

    def __call__(self, *args):
        head = args[:2]
        if head == ('config', 'view'):
            return "- username: jemand\n- auth_method: ACCESS_TOKEN"
        if head == ('datasets', 'files'):
            return self.files
        if head == ('kernels', 'list'):
            rows = [f"jemand/{s},{s},JEMAND,{f'{t:%Y-%m-%d %H:%M:%S.%f}' if t else ''},0" for s, t in self.kernels.items()]
            return '\n'.join(['ref,title,author,lastRunTime,totalVotes', *rows])
        if head == ('kernels', 'status'):
            return f'{args[2]} has status "KernelWorkerStatus.{self.state}"'
        if head == ('kernels', 'push'):
            with open(os.path.join(args[3], 'kernel-metadata.json'), encoding='utf-8') as f:
                meta = json.load(f)
            with open(os.path.join(args[3], meta['code_file']), encoding='utf-8') as f:
                self.pushed.append((meta, f.read()))
            self.kernels[meta['title']] = datetime.now(timezone.utc)
            return self.answer
        if head == ('kernels', 'output'):
            for name, text in self.output.items():
                with open(os.path.join(args[4], name), 'w', encoding='utf-8') as f:
                    f.write(text)
            return ''
        raise AssertionError(args)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    fake = FakeKaggle()
    fake.dirty, fake.tree = '', 'baum1'

    def git(*args, binary=False):
        if args[0] == 'status':
            return fake.dirty
        if args[0] == 'rev-parse':
            return fake.tree if args[1] == 'HEAD:src' else 'abc1234'
        return b'code' if binary else ''

    monkeypatch.setattr(kr, 'kaggle', fake)
    monkeypatch.setattr(kr, 'git', git)
    monkeypatch.setattr(kr, 'OUT_DIR', str(tmp_path / 'kaggle'))
    log, doc = tmp_path / 'log.csv', tmp_path / 'EXPERIMENTS.md'
    log.write_text(','.join(experiment.LOG_COLUMNS) + '\n', encoding='utf-8')
    doc.write_text('\n'.join(['vor', *experiment.LOG_MARKERS, 'nach']), encoding='utf-8')
    monkeypatch.setattr(experiment, 'LOG_PATH', str(log))
    monkeypatch.setattr(experiment, 'DOC_PATH', str(doc))
    monkeypatch.delenv('KAGGLE_RUN_LIMIT', raising=False)
    return fake


def test_start_pushes_a_private_kernel_without_internet(fake):
    slug = kr.start(ARGS)
    (meta, script), = fake.pushed
    assert kr.SLUG.fullmatch(slug) and slug.startswith('tennis-37-atp-')
    assert meta['is_private'] == 'true' and meta['enable_internet'] == 'false'
    assert meta['dataset_sources'] == ['jemand/tennis-m2-data']
    compile(script, slug, 'exec')
    assert f'Kaggle {slug}' in script and '"abc1234"' in script


def test_same_run_is_not_started_twice(fake):
    first = kr.start(ARGS)
    assert kr.start(ARGS) == first
    assert len(fake.pushed) == 1


def test_other_code_data_or_settings_are_another_run(fake):
    slugs = {kr.start(ARGS)}
    fake.tree = 'baum2'
    slugs.add(kr.start(ARGS))
    fake.files = FILES.replace('matches.csv,10', 'matches.csv,11')
    slugs.add(kr.start(ARGS))
    slugs.add(kr.start(ARGS + ['--gbdt-refit', 'year']))
    assert len(slugs) == len(fake.pushed) == 4


@pytest.mark.parametrize('extra', [['--window', 'holdout', '--confirm'], ['--conf'], ['--window=holdout'], ['--no-log'],
                                   ['--log-path', 'x'], ['--tour', 'all']])
def test_holdout_and_reserved_arguments_are_refused(fake, extra):
    with pytest.raises(kr.KaggleError):
        kr.start(ARGS + extra)
    assert not fake.pushed


def test_uncommitted_code_is_refused(fake):
    fake.dirty = ' M src/elo.py'
    with pytest.raises(kr.KaggleError, match='committen'):
        kr.start(ARGS)


def test_limit_counts_recent_starts_only(fake, monkeypatch):
    monkeypatch.setenv('KAGGLE_RUN_LIMIT', '1')
    fake.kernels['tennis-1-atp-00000000'] = datetime.now(timezone.utc) - timedelta(hours=30)
    kr.start(ARGS)
    with pytest.raises(kr.KaggleError, match='Grenze'):
        kr.start(ARGS + ['--gbdt-refit', 'year'])
    assert len(fake.pushed) == 1


def test_limit_counts_queued_runs_without_start_time(fake, monkeypatch):
    monkeypatch.setenv('KAGGLE_RUN_LIMIT', '1')
    fake.kernels['tennis-1-atp-00000000'] = None
    with pytest.raises(kr.KaggleError, match='Grenze'):
        kr.start(ARGS)


def test_limit_zero_forbids_starts(fake, monkeypatch):
    monkeypatch.setenv('KAGGLE_RUN_LIMIT', '0')
    with pytest.raises(kr.KaggleError, match='Grenze'):
        kr.start(ARGS)


def test_error_text_with_return_code_zero_is_an_error(fake):
    fake.answer = 'Kernel push error: Maximum batch CPU session count of 5 reached.'
    with pytest.raises(kr.KaggleError, match='Maximum batch'):
        kr.start(ARGS)


def test_dry_run_starts_nothing(fake):
    kr.start(ARGS, dry_run=True)
    assert not fake.pushed


def test_note_keeps_the_text_of_the_caller():
    assert kr.with_note(['--note', 'Vorlauf'], 'x') == ['--note', 'Vorlauf; Kaggle x']
    assert kr.with_note(['--note=Vorlauf'], 'x') == ['--note=Vorlauf; Kaggle x']
    assert kr.with_note(['--issue', '1'], 'x') == ['--issue', '1', '--note', 'Kaggle x']


def _result(slug, returncode=0):
    row = {**dict.fromkeys(experiment.LOG_COLUMNS, ''), 'datum': '2027-01-02', 'issue': '37', 'tour': 'atp',
           'variante': 'gbdt:seed=1', 'notiz': f'Kaggle {slug}', 'refit': 'quarter', 'fenster': 'dev 2021–2024'}
    for c in ('n', 'n_main', 'n_scharf', 'cpu_s', 'uhr_s'):
        row[c] = '100'
    for c in ('dll_alle', 'dll_main', 'dll_main_scharf', 'ki_low', 'ki_high'):
        row[c] = '0.001'
    head = ','.join(experiment.LOG_COLUMNS)
    return {'run.log': 'Protokoll', 'log_new.csv': head + '\n' + ','.join(row[c] for c in experiment.LOG_COLUMNS) + '\n',
            'meta.json': json.dumps({'returncode': returncode, 'commit': 'abc1234'})}


def test_enter_adds_the_rows_once_with_commit(fake):
    slug = kr.start(ARGS)
    fake.output = _result(slug)
    assert kr.enter(slug) == 1
    assert kr.enter(slug) == 0
    with open(experiment.LOG_PATH, encoding='utf-8', newline='') as f:
        row, = csv.DictReader(f)
    assert row['commit'] == 'abc1234' and slug in row['notiz']
    with open(experiment.DOC_PATH, encoding='utf-8') as f:
        assert slug in f.read()
    assert kr.overview(log=lambda _: None)[0][3] == 'eingetragen'


def test_failed_or_running_runs_are_not_entered(fake):
    slug = kr.start(ARGS)
    fake.state = 'RUNNING'
    with pytest.raises(kr.KaggleError, match='noch nicht fertig'):
        kr.enter(slug)
    fake.state, fake.output = 'ERROR', _result(slug, returncode=1)
    with pytest.raises(kr.KaggleError):
        kr.enter(slug)
    with pytest.raises(kr.KaggleError):
        kr.enter(slug)  # jetzt liegt die Ausgabe schon da
    with open(experiment.LOG_PATH, encoding='utf-8') as f:
        assert len(f.read().splitlines()) == 1


def test_other_names_are_refused(fake):
    for slug in ('../x', 'tennis-42-atp-a'):
        with pytest.raises(kr.KaggleError):
            kr.fetch(slug)


def test_kernel_has_everything_it_imports(tmp_path):
    """Das Archiv aus CODE_PATHS reicht, um den Experiment-Runner zu starten."""
    import io
    import tarfile
    code = subprocess.run(['git', 'archive', '--format=tar.gz', 'HEAD', *kr.CODE_PATHS], cwd=kr.REPO_ROOT,
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(code), mode='r:gz') as tar:
        tar.extractall(tmp_path, filter='data')
    p = subprocess.run([sys.executable, '-m', 'src.evaluation.experiment', '--help'], cwd=tmp_path, capture_output=True)
    assert p.returncode == 0, p.stderr.decode('utf-8', 'replace')
