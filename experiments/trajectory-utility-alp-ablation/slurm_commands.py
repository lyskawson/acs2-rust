import re
import subprocess
import time
from uuid import uuid4

from study import atomic_json

QUERY_ATTEMPTS = 3
QUERY_DELAY = 60
JOB_ID = re.compile(r'\d+(?:_(?:\d+|\[[0-9,%:\-]+\]))?')
REMAINING_TIME = re.compile(r'(?:\d+-)?\d+(?::\d+){1,2}')
DIAGNOSTIC = re.compile(r'\berror:|\btimed out\b|\bconnection refused\b', re.IGNORECASE)


def action_error(args, output, stderr):
    for line in (stderr + '\n' + output).splitlines():
        if DIAGNOSTIC.search(line):
            return line
    return None


def query_error(args, output, stderr):
    if stderr.strip():
        return f'Slurm diagnostics on stderr: {stderr.strip()}'
    diagnostics = action_error(args, output, stderr)
    if diagnostics:
        return diagnostics
    lines = output.splitlines()
    kind = args[0]
    if kind == 'squeue':
        fields = args[args.index('-o') + 1].split('|')
        for line in lines:
            values = line.split('|')
            if len(values) != len(fields) or not JOB_ID.fullmatch(values[0]):
                return f'unexpected squeue row: {line}'
            if '%L' in fields and not REMAINING_TIME.fullmatch(values[fields.index('%L')]):
                return f'invalid remaining time in squeue row: {line}'
            if '%C' in fields and not values[fields.index('%C')].isdecimal():
                return f'invalid CPU count in squeue row: {line}'
    elif kind == 'sacct':
        fields = args[args.index('-o') + 1].split(',')
        for line in lines:
            values = line.split('|')
            if len(values) != len(fields) or not values[0] or not values[1] or not values[2].strip():
                return f'unexpected sacct row: {line}'
            cpu_time = values[fields.index('CPUTimeRAW')]
            if cpu_time and not cpu_time.isdecimal():
                return f'invalid CPUTimeRAW in sacct row: {line}'
    elif kind == 'sshare' and not output.strip().isdecimal():
        return 'expected one RawUsage integer from sshare'
    elif kind == 'sacctmgr' and not re.fullmatch(r'[^|\n]+\|[^|\n]*\bcpu=\d+(?:,[^|\n]+)?', output.strip()):
        return 'expected one QoS row with a CPU grant from sacctmgr'
    elif kind == 'scontrol':
        fields = {part.split('=', 1)[0] for part in output.split() if '=' in part}
        if len(lines) != 1 or not {'JobId', 'JobState', 'Priority'} <= fields:
            return 'expected one Slurm job from scontrol show'
    return None


def command_failed(record):
    return record['exit_code'] != 0 or bool(record.get('response_error'))


class SlurmFailure(RuntimeError):
    def __init__(self, records):
        self.records = list(records)
        last = self.records[-1]
        detail = last.get('response_error') or '\n'.join(filter(None, (last['stderr'].strip(), last['output'].strip())))
        super().__init__(f"{' '.join(last['command'])} exited {last['exit_code']}: {detail}")


class Slurm:
    def __init__(self, receipts, run=None, wait=None):
        self.receipts = receipts
        self.run = subprocess.run if run is None else run
        self.wait = time.sleep if wait is None else wait
        self.records = []

    def record(self, args, check):
        started = time.time()
        try:
            result = self.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, errors='replace', check=False)
            code, output, stderr = result.returncode, result.stdout or '', result.stderr or ''
        except OSError as error:
            code, output, stderr = None, '', str(error)
        ident = uuid4().hex
        record = dict(id=ident, command=list(args), exit_code=code, output=output, stderr=stderr,
                      started_unix=started, ended_unix=time.time())
        if code == 0 and (error := check(args, output, stderr)):
            record['response_error'] = error
        self.receipts.mkdir(parents=True, exist_ok=True)
        atomic_json(self.receipts / f'{ident}.json', record)
        self.records.append(record)
        return record

    def query(self, args):
        if not (args[0] in ('squeue', 'sacct', 'sshare', 'sacctmgr') or args[:2] == ['scontrol', 'show']):
            raise ValueError(f'not a read-only Slurm query: {args}')
        start = len(self.records)
        for attempt in range(QUERY_ATTEMPTS):
            record = self.record(args, query_error)
            if not command_failed(record):
                return record['output']
            if attempt < QUERY_ATTEMPTS - 1:
                self.wait(QUERY_DELAY)
        raise SlurmFailure(self.records[start:])

    def action(self, args):
        if not (args[0] in ('sbatch', 'scancel') or args[:2] in (['scontrol', 'release'], ['scontrol', 'update'])):
            raise ValueError(f'not a Slurm action: {args}')
        return self.record(args, action_error)
