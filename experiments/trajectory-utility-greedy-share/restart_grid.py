import argparse
from collections import Counter, defaultdict
import re

import grid_driver as grid
import pilot
from grid_protocol import load_plan, require_budget, stop_phase
from slurm_commands import command_failed
from study import atomic_json, digest, read, run_key
from waves import GATE_LIMIT, admit


def wave_number(path):
    match = re.search(r'(?:^w|wave-|(?:restart|wait)-(?:entry|gate)-)(\d{2})(?:-|\.json$)', path.name)
    return int(match[1]) if match else None


def completed_prefix(waves, configs, measurement, state):
    terminal = {row['JobID'] for row in state['records']
                if row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0'}
    proofs = {path.parent.name: path for path in (grid.GRID / 'attempts').glob('*/completion.json')}
    runs_by_wave = {wave['wave']: grid.assignments(wave, configs) for wave in waves}
    jobs = {}
    attempts = {}
    coverage = Counter()
    array_ids = defaultdict(dict)
    for path in sorted((grid.GRID / 'submissions').glob('*.json')):
        receipt = read(path)
        manifest = receipt['manifest']
        wave, index, job = manifest['wave'], manifest['index'], receipt['job']
        assignment = grid.GRID / 'assignments' / path.name
        gate = index in ('entry', 'gate')
        if (type(job) is not int or job in jobs or wave not in runs_by_wave
                or path.name != f'w{wave:02}-{index}.json' or manifest['stage'] != 'grid'
                or manifest['measurement'] != measurement
                or manifest['final_plan_sha256'] != digest(grid.FINAL)
                or manifest['approval_sha256'] != digest(grid.AUTHORIZATION)
                or manifest != read(assignment) or receipt['command'][-1] != digest(assignment)
                or command_failed(receipt['test'])):
            raise ValueError(f'accepted receipt differs from the registration: {path.name}')
        registered = dict(limit=GATE_LIMIT, slots=1, runs=[]) if gate else runs_by_wave[wave][index]
        if any(manifest[key] != value for key, value in registered.items()):
            raise ValueError(f'accepted cells differ from wave {wave}: {path.name}')
        jobs[job] = wave
        if not gate:
            array_ids[wave][index] = job
        for task, run in enumerate(manifest['runs']):
            name = run_key(run)
            if name in attempts:
                raise ValueError(f'duplicate accepted grid cell: {name}')
            attempts[name] = wave
            finished = f'{job}_{task}' in terminal
            proof = proofs.pop(name, None)
            if finished != (proof is not None):
                raise ValueError(f'SLURM state and completion proof differ: {name}')
            if proof is not None:
                stored = read(proof)
                launch = read(proof.parent / 'run.json')
                if (launch['run'] != run or launch['manifest'] != manifest
                        or stored['checkpoints'] != run['targets']
                        or digest(proof.parent / 'rows.jsonl') != stored['rows_sha256']):
                    raise ValueError(f'completed output differs from its manifest or hash: {name}')
                coverage[wave] += 1
    if proofs:
        raise ValueError(f'unregistered completion proof: {next(iter(proofs))}')
    first = next((wave['wave'] for wave in waves if coverage[wave['wave']] != wave['tasks']), None)
    if first in (None, 1) or any(wave >= first for wave in coverage):
        raise ValueError('recovery requires a complete prefix and no successful cells in the unfinished waves')
    for wave in range(1, first):
        receipt = read(grid.GRID / f'wave-{wave:02}.json')
        if receipt['arrays'] != [array_ids[wave][index] for index in range(len(runs_by_wave[wave]))]:
            raise ValueError(f'wave {wave} is missing accepted arrays in its receipt')
        if any(str(job) not in terminal for job, number in jobs.items()
               if number == wave and job not in receipt['arrays']):
            raise ValueError(f'wave {wave} has an unsuccessful gate')
    return first, jobs, attempts, sum(coverage.values())


def archive_suffix(backup, first, jobs, attempts, state, approval, stop_hash):
    moved_jobs = {job for job, wave in jobs.items() if wave >= first}
    moved_labels = set(map(str, moved_jobs))
    records = [row for row in state['records'] if int(row['JobID'].split('_', 1)[0]) in moved_jobs]
    discarded = dict(records=records, pending=[], reserved_seconds=0,
                     spent_seconds=sum(int(row['CPUTimeRAW'] or 0) for row in records))
    paths = [path for folder in ('assignments', 'submissions') for path in (grid.GRID / folder).glob('*.json')
             if (number := wave_number(path)) is not None and number >= first]
    paths.extend(path for path in grid.GRID.glob('*.json') if (number := wave_number(path)) is not None and number >= first)
    for path in (grid.GRID / 'attempts').iterdir():
        if path.name not in attempts:
            raise ValueError(f'unknown attempt directory: {path.name}')
        if attempts[path.name] >= first:
            paths.append(path)
    paths.extend(path for path in (grid.GRID / 'logs').iterdir()
                 if path.name.split('_', 1)[0] in moved_labels)
    backup.mkdir(parents=True, exist_ok=False)
    atomic_json(backup / 'approval.json', approval)
    atomic_json(backup / 'accounting-before-restart.json', state)
    atomic_json(backup / 'accounting.json', discarded)
    atomic_json(backup / 'moved-paths.json', sorted(str(path.relative_to(grid.GRID)) for path in paths))
    for path in sorted(paths):
        target = backup / path.relative_to(grid.GRID)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
    old_status = grid.GRID / 'accounting.json'
    if old_status.is_file():
        old_status.rename(backup / 'previous-status.json')
    marker = grid.GRID / f'restart-entry-{first:02}.json'
    atomic_json(marker, dict(stop_sha256=stop_hash))
    return discarded['spent_seconds']


def restart(commit, stop_hash):
    pilot.pin(commit)
    stop_path = grid.ROOT / 'STOP.json'
    load_plan(stop_path, stop_hash)
    plan, approval, waves, _, configs, _ = grid.registered_grid()
    committed_pilot = plan['pilot']['charged_cpu_seconds']
    queue = grid.Queue(approval['cpu_hour_limit'], committed_pilot, commit, plan['measurement']['commit'],
                       grid.archived_grid_seconds())
    try:
        state = pilot.account(grid.GRID / 'submissions', queue.scheduler)
        if state['pending'] or state['reserved_seconds'] or not state['failed']:
            raise ValueError('the stopped grid must have terminal accounting before recovery')
        live = queue.scheduler.query(['squeue', '-a', '--array', '-u', grid.USER, '-h', '-o', '%i|%j'])
        if any(re.match(r'tu-greedy-w\d+-', row.split('|')[1]) for row in live.splitlines()):
            raise ValueError('the stopped grid still has live jobs')
        first, jobs, attempts, completed = completed_prefix(waves, configs, queue.measurement, state)
        earlier_pilot = pilot.account(scheduler=queue.scheduler)
        if (earlier_pilot['pending'] or earlier_pilot['failed'] or earlier_pilot['reserved_seconds']
                or earlier_pilot['spent_seconds'] + pilot.earlier_charge() != committed_pilot):
            raise ValueError('pilot accounting differs from the final plan')
        remaining = waves[first - 1:]
        reservation = sum(wave['reserved_cpu_seconds'] for wave in remaining) + len(remaining) * GATE_LIMIT
        bound = require_budget(committed_pilot + queue.prior_grid_seconds, state, reservation, queue.budget)
        grant = pilot.grant(reservation, 0, queue.scheduler)
        if digest(stop_path) != stop_hash:
            raise ValueError('the active STOP changed during recovery')
        backup = grid.GRID / 'restarts' / stop_hash
        proof = dict(commit=commit, stop_sha256=stop_hash, first_wave=first, completed=completed,
                     remaining=sum(wave['tasks'] for wave in remaining), committed_cpu_seconds=bound, grant=grant)
        queue.prior_grid_seconds += archive_suffix(backup, first, jobs, attempts, state, proof, stop_hash)
        stop_path.rename(backup / 'STOP.json')
        print(f"Preserved {completed} completed runs; restarting wave {first} with {proof['remaining']} registered runs remaining. "
              f'Committed CPU including pilot and all attempts: {bound} seconds.', flush=True)
        gate = grid.wait_for_capacity(queue, f'entry-{first:02}', None,
                                      lambda count: grid.entry_gate(queue, count, first))
        atomic_json(grid.GRID / f'restart-gate-{first:02}.json', dict(gate=gate, stop_sha256=stop_hash))
        for wave in remaining:
            number = wave['wave']
            arrays = grid.assignments(wave, configs)
            receipt = grid.wait_for_capacity(
                queue, f'wave-{number:02}', gate,
                lambda count: admit(queue, number, arrays, gate, number == len(waves), count),
            )
            atomic_json(grid.GRID / f'wave-{number:02}.json', receipt)
            print(number, receipt, flush=True)
            gate = receipt['gate']
    except BaseException as error:
        stop_phase(stop_path, dict(error=str(error), operation='restart terminal grid'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('commit')
    parser.add_argument('stop_sha256')
    args = parser.parse_args()
    restart(args.commit, args.stop_sha256)
