import subprocess
import time
from uuid import uuid4

from study import atomic_json

QUERY_ATTEMPTS = 3
QUERY_DELAY = 60


class SlurmFailure(RuntimeError):
    def __init__(self, records):
        self.records = list(records)
        last = self.records[-1]
        super().__init__(f"{' '.join(last['command'])} exited {last['exit_code']}: {last['output'].strip()}")


class Slurm:
    def __init__(self, receipts, run=None, wait=None):
        self.receipts = receipts
        self.run = subprocess.run if run is None else run
        self.wait = time.sleep if wait is None else wait
        self.records = []

    def record(self, args):
        started = time.time()
        try:
            result = self.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors='replace', check=False)
            code, output = result.returncode, result.stdout
        except OSError as error:
            code, output = None, str(error)
        ident = uuid4().hex
        record = dict(id=ident, command=list(args), exit_code=code, output=output,
                      started_unix=started, ended_unix=time.time())
        self.receipts.mkdir(parents=True, exist_ok=True)
        atomic_json(self.receipts / f'{ident}.json', record)
        self.records.append(record)
        return record

    def query(self, args):
        if not (args[0] in ('squeue', 'sacct', 'sshare', 'sacctmgr') or args[:2] == ['scontrol', 'show']):
            raise ValueError(f'not a read-only Slurm query: {args}')
        start = len(self.records)
        for attempt in range(QUERY_ATTEMPTS):
            record = self.record(args)
            if record['exit_code'] == 0:
                return record['output']
            if attempt < QUERY_ATTEMPTS - 1:
                self.wait(QUERY_DELAY)
        raise SlurmFailure(self.records[start:])

    def action(self, args):
        if not (args[0] in ('sbatch', 'scancel') or args[:2] in (['scontrol', 'release'], ['scontrol', 'update'])):
            raise ValueError(f'not a Slurm action: {args}')
        return self.record(args)
