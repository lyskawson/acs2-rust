import copy
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import admit_wave_two as release
import grid_run as grid
from reach_registration import HERE
from verify_grid import check_bits


def allocation(raw, charge, *, job=None, state='COMPLETED', exit_code='0:0'):
    return dict(JobID=str(raw) if job is None else job, JobIDRaw=str(raw), State=state, ExitCode=exit_code,
                CPUTimeRAW=str(charge), AllocCPUS='1', Partition=grid.PARTITION, End='2026-11-29T22:08:30')


class Accounting(unittest.TestCase):
    def test_counts_stopped_charge_once_across_duplicate_snapshots(self):
        pilot = allocation(11, 57)
        failed = allocation(12, 13, job='31_0', state='FAILED', exit_code='1:0')
        cancelled = [allocation(31, 0, job=f'31_{index}', state='CANCELLED') for index in (1, 2)]
        recovered = allocation(13, 28, job='32_0')
        self.assertEqual(grid.settled_charge([pilot], [failed, *cancelled], [recovered], [failed, recovered]), 98)
        with self.assertRaisesRegex(ValueError, 'conflicting settled allocation 12'):
            grid.settled_charge([failed], [dict(failed, CPUTimeRAW='14')])


class Identity(unittest.TestCase):
    def test_one_binary64_bit_in_one_checkpoint_and_a_missing_pair(self):
        from math import nextafter
        rows = [dict(nominal_step=point, evaluation_blocks={'test': {
            'success': score, 'starts': [{'first_action_value': score}, {'first_action_value': score / 2}]}},
            test_caps={'extended': {'starts': [{'first_action_value': 1.0}], 'cumulative_cpu_seconds': 0.1}})
            for point, score in ((1000, 0.25), (3000, 0.5))]
        self.assertEqual(check_bits(copy.deepcopy(rows), rows, 'run'), 6)
        changed = copy.deepcopy(rows)
        changed[1]['evaluation_blocks']['test']['starts'][1]['first_action_value'] = nextafter(0.25, 1.0)
        with self.assertRaisesRegex(ValueError, r'run checkpoint 3000.*evaluation_blocks'):
            check_bits(changed, rows, 'run')
        missing = copy.deepcopy(rows)
        missing[0]['test_caps']['extended']['starts'].pop()
        with self.assertRaisesRegex(ValueError, r'run checkpoint 1000.*missing per-pair record in extended'):
            check_bits(missing, rows, 'run')


class Submission(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.study = Path(self.temp)
        self.root = self.study / 'grid-restart'
        self.plan, self.batches = grid.schedule()
        self.calls = []
        self.last_id = 2000
        self.enterContext(patch.object(grid, 'pinned'))
        self.enterContext(patch.object(grid, 'pilot_records', return_value=[allocation(100, 10114)]))
        self.enterContext(patch.object(grid, 'stopped_records', return_value=[allocation(110, 338, state='FAILED')]))
        self.enterContext(patch.object(grid, 'execute', side_effect=self.scheduler))

    def scheduler(self, command):
        self.calls.append(command)
        if command[0] == 'sshare':
            return '36397799\n'
        if command[:4] == ['sacctmgr', '-nP', 'show', 'qos']:
            return 'grant|cpu=1200000\n'
        if command[:4] == ['sacctmgr', '-nP', 'show', 'assoc']:
            return 'bem2|hpc-alelys2099-1784823245|alelys2099|500\n'
        if command[0] == 'squeue':
            return ''.join(f'{index}|shared|PD|0:10:00|1\n' for index in range(getattr(self, 'queued', 7)))
        if command[:2] == ['sbatch', '--test-only']:
            if getattr(self, 'reject', False):
                raise subprocess.CalledProcessError(1, command, output='quota')
            return 'test-only accepted'
        if command[0] == 'sbatch':
            self.last_id += 1
            return str(self.last_id)
        raise AssertionError(command)

    def first_wave(self):
        grid.main(['--runs', self.temp, 'submit', '1'])
        self.assertEqual(len([cmd for cmd in self.calls if cmd[0] == 'sbatch']), 26)
        self.calls.clear()

    def prepare_release(self, state='COMPLETED', exit_code='0:0'):
        self.first_wave()
        records = []
        for number, runs in enumerate(self.batches[:13], 1):
            for slot, _ in enumerate(runs):
                records.append(allocation(3000 + len(records), 191 + (len(records) < 314), job=f'{2000+number}_{slot}'))
        records[-1].update(State=state, ExitCode=exit_code)
        raw_file = io.StringIO()
        writer = csv.DictWriter(raw_file, fieldnames=records[0], delimiter='|', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
        raw = raw_file.getvalue()
        (self.root / 'wave-one-accounting.psv').write_text(raw)
        manifest = self.root / 'wave-one-sha256.txt'
        manifest.write_text('fixture\n')
        for name, value in dict(pinned=lambda study, repo: None, pilot_records=grid.pilot_records,
                                stopped_records=grid.stopped_records, execute=self.scheduler,
                                WAVE_ONE_SHA=sha256(raw.encode()).hexdigest(),
                                VERIFIED_WAVE_ONE_SHA=grid.digest(manifest)).items():
            self.enterContext(patch.object(release, name, value))
        self.enterContext(patch.object(release, 'record_accounting', return_value=(raw, records)))

    def assert_no_release(self):
        self.assertFalse(any(cmd[0] == 'sbatch' for cmd in self.calls))
        self.assertFalse((self.root / 'wave-two-release.json').exists())

    def test_wave_two_rejects_timed_out_predecessor(self):
        self.prepare_release(state='TIMEOUT')
        with self.assertRaisesRegex(ValueError, 'first-wave task has not completed successfully'):
            release.main(['--runs', self.temp])
        self.assert_no_release()

    def test_wave_two_rejects_completed_predecessor_with_nonzero_exit(self):
        self.prepare_release(state='COMPLETED', exit_code='1:0')
        with self.assertRaisesRegex(ValueError, 'first-wave task has not completed successfully'):
            release.main(['--runs', self.temp])
        self.assert_no_release()

    def test_wave_two_rejects_account_above_limit(self):
        self.prepare_release()
        self.queued = 66
        with self.assertRaisesRegex(ValueError, '66 queued plus 435 new exceeds 500'):
            release.main(['--runs', self.temp])
        self.assert_no_release()

    def test_wave_two_rejects_spent_plus_reservations_above_limit(self):
        self.prepare_release()
        with patch.object(release, 'pilot_records', return_value=[allocation(100, 348009)]):
            with self.assertRaisesRegex(ValueError, 'phase budget would be exceeded'):
                release.main(['--runs', self.temp])
        self.assert_no_release()

    def test_wave_two_records_predecessors_and_chains_all_remaining_arrays(self):
        self.prepare_release()
        self.queued = 65
        release.main(['--runs', self.temp])
        data = grid.read(self.root / 'wave-two-release.json')
        with (self.root / data['predecessor_file']).open() as stream:
            reader = csv.DictReader(stream, delimiter='|')
            self.assertEqual(reader.fieldnames, ['JobIDRaw', 'State', 'ExitCode', 'End'])
            self.assertEqual(len(list(reader)), 420)
        self.assertEqual(data['cumulative_commitment_cpu_seconds'], 202106)
        self.assertEqual(data['previous_array_id'], 2013)
        submitted = [cmd for cmd in self.calls if cmd[0] == 'sbatch' and '--test-only' not in cmd]
        tested = [cmd for cmd in self.calls if cmd[0] == 'sbatch' and '--test-only' in cmd]
        self.assertEqual(len(submitted), 12)
        self.assertEqual(tested, [cmd[:1] + ['--test-only'] + cmd[1:] for cmd in submitted])
        self.assertFalse(any(arg.startswith('--dependency=') for arg in submitted[0]))
        for previous, command in enumerate(submitted[1:], 2014):
            self.assertIn(f'--dependency=afterok:{previous}', command)

    def test_grid_test_only_failure_records_stop_and_prevents_submission(self):
        self.reject = True
        with self.assertRaises(subprocess.CalledProcessError):
            grid.main(['--runs', self.temp, 'submit', '1'])
        self.assertEqual(grid.read(self.root / 'STOP.json')['kind'], 'submission')
        self.assertEqual(grid.read(self.root / 'submissions/01.json')['error_output'], 'quota')
        self.assertEqual(len([cmd for cmd in self.calls if cmd[0] == 'sbatch']), 1)

    def test_status_timeout_records_stop(self):
        self.first_wave()
        entry = allocation(2005, 720, job='2001_0', state='TIMEOUT', exit_code='0:0')
        with patch.object(grid, 'record_accounting', return_value=('fixture accounting', [entry])):
            grid.main(['--runs', self.temp, 'status'])
        stop = grid.read(self.root / 'STOP.json')
        self.assertEqual((stop['kind'], stop['job'], stop['row']['State']), ('accounting', '2001_0', 'TIMEOUT'))
        self.assertEqual((self.root / 'accounting.psv').read_text(), 'fixture accounting')


class Receipt(unittest.TestCase):
    def test_driver_round_trips_plain_and_gzip_and_reports_corruption(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = {'accounting.psv': b'JobIDRaw|End\n', 'attempts/rows.jsonl': b'{"step":1000}\n' * 9000}
            (root / 'cluster-sha256.txt').write_text(''.join(f'{sha256(data).hexdigest()}  ./{name}\n'
                                                             for name, data in files.items()))
            payload = io.BytesIO()
            with tarfile.open(fileobj=payload, mode='w:gz') as archive:
                for name, data in files.items():
                    record = tarfile.TarInfo(name)
                    record.size = len(data)
                    archive.addfile(record, io.BytesIO(data))
            command = [sys.executable, '-B', str(HERE / 'receive_grid.py'), '--grid', temp]
            self.assertEqual(subprocess.check_output([*command, 'list']), b'./accounting.psv\0./attempts/rows.jsonl\0')
            subprocess.run([*command, 'receive'], input=payload.getvalue(), check=True, capture_output=True)
            self.assertEqual((root / 'accounting.psv').read_bytes(), files['accounting.psv'])
            self.assertEqual(gzip.decompress((root / 'attempts/rows.jsonl.gz').read_bytes()), files['attempts/rows.jsonl'])
            self.assertEqual(subprocess.check_output([*command, 'list']), b'')
            self.assertIn(b'2 files verified', subprocess.check_output([*command, 'verify']))
            (root / 'accounting.psv').write_bytes(b'changed\n')
            result = subprocess.run([*command, 'verify'], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b'Incorrect cluster copy: accounting.psv', result.stderr)


if __name__ == '__main__':
    unittest.main()
