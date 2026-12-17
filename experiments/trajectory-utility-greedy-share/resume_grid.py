import argparse
from pathlib import Path
import re

import grid_driver as grid
import pilot
from grid_protocol import load_plan, require_budget, stop_phase
from slurm_commands import SlurmFailure, command_failed
from study import atomic_json, digest, read
from waves import GATE_LIMIT, admit


def manifest(queue, index, array):
    return dict(array, stage='grid', wave=1, index=index, operations=queue.commit,
                measurement=queue.measurement, final_plan_sha256=digest(grid.FINAL),
                approval_sha256=digest(grid.AUTHORIZATION))


def checked_assignment(path, expected, command):
    if read(path) != expected or command[-2:] != [str(path), digest(path)]:
        raise ValueError(f'assignment does not match the registered wave: {path.name}')
    return next(arg.split('=', 1)[1] for arg in command if arg.startswith('--job-name='))


def failed_preflight(stop, records):
    matching = [record for record in records if record['command'][:2] == ['sbatch', '--test-only']
                and command_failed(record) and str(SlurmFailure([record])) == stop['error']]
    if stop['operation'] != 'submit grid' or len(matching) != 1:
        raise ValueError('recovery requires a recorded failed submission preflight')
    test = matching[0]['command']
    if any(record['command'] == test[:1] + test[2:] for record in records):
        raise ValueError('an actual submission was attempted after the failed preflight')
    return test


def reconcile(queue, arrays, stop):
    assignments = grid.GRID / 'assignments'
    submissions = grid.GRID / 'submissions'
    if list(grid.GRID.glob('wave-*.json')) or any((grid.GRID / 'attempts').iterdir()):
        raise ValueError('recovery requires the unreleased first wave')
    gate = read(grid.GRID / 'entry.json')['gate']
    if not queue.held(gate):
        raise ValueError('the original entry gate is no longer held')
    test = failed_preflight(stop, [read(path) for path in queue.scheduler.receipts.glob('*.json')])
    orphan = Path(test[-2])
    match = re.fullmatch(r'w01-(\d+)\.json', orphan.name)
    if orphan.parent != assignments or match is None or int(match[1]) >= len(arrays):
        raise ValueError('failed preflight is outside the first-wave arrays')
    prefix = int(match[1])
    failed_label = checked_assignment(orphan, manifest(queue, prefix, arrays[prefix]), test)
    expected_names = {'w01-entry.json', *(f'w01-{index}.json' for index in range(prefix))}
    if ({path.name for path in submissions.glob('*.json')} != expected_names
            or {path.name for path in assignments.glob('*.json')} != expected_names | {orphan.name}):
        raise ValueError('first-wave assignments and receipts do not form the expected prefix')
    live = {}
    reused = {}
    reserved = 0
    for index, array in [('entry', dict(limit=GATE_LIMIT, slots=1, runs=[])), *enumerate(arrays[:prefix])]:
        name = f'w01-{index}.json'
        receipt = read(submissions / name)
        expected = manifest(queue, index, array)
        label = checked_assignment(assignments / name, expected, receipt['command'])
        job = receipt['job']
        if (receipt['manifest'] != expected or type(job) is not int or job <= 0
                or command_failed(receipt['test'])):
            raise ValueError(f'invalid accepted receipt: {name}')
        if index == 'entry':
            if job != gate or '--hold' not in receipt['command']:
                raise ValueError('accepted entry receipt differs from the held gate')
            live[str(job)] = (label, 'PD', 'JobHeldUser')
        else:
            if f'--dependency=afterok:{gate}' not in receipt['command'] or job == gate:
                raise ValueError(f'accepted array differs from the held chain: {name}')
            reused[index] = job
            live.update({f'{job}_{task}': (label, 'PD', 'Dependency') for task in range(len(array['runs']))})
        reserved += pilot.reservation(array)
    rows = queue.scheduler.query(['squeue', '--array', '-u', grid.USER, '-h', '-o', '%i|%j|%t|%r'])
    observed = {}
    for row in rows.splitlines():
        job, label, state, reason = row.split('|')
        if re.match(r'tu-greedy-w\d+-', label):
            observed[job] = (label, state, reason)
    if observed != live or failed_label in {value[0] for value in observed.values()}:
        raise ValueError('live grid allocations differ from the accepted first-wave prefix')
    state = pilot.account(submissions, queue.scheduler)
    if (state['failed'] or state['spent_seconds'] or state['reserved_seconds'] != reserved
            or set(state['pending']) != live.keys()):
        raise ValueError('first-wave CPU accounting differs from the held allocations')
    return gate, reused, orphan, state


class ResumeQueue(grid.Queue):
    def launch(self, wave, index, array, dependencies):
        if wave == 1 and index in self.reused:
            return self.reused[index]
        return super().launch(wave, index, array, dependencies)


def submit_waves(queue, waves, configs, gate, reused_count):
    for index, wave in enumerate(waves, 1):
        arrays = grid.assignments(wave, configs)
        already_admitted = reused_count if index == 1 else 0
        receipt = grid.wait_for_capacity(
            queue, f'wave-{index:02}', gate,
            lambda count: admit(queue, index, arrays, gate, index == len(waves), count - already_admitted),
        )
        atomic_json(grid.GRID / f'wave-{index:02}.json', receipt)
        print(index, receipt, flush=True)
        gate = receipt['gate']


def resume(worker_commit, recovery_commit, stop_hash):
    pilot.pin(worker_commit)
    stop_path = grid.ROOT / 'STOP.json'
    stop = load_plan(stop_path, stop_hash)
    plan, approval, waves, _, configs, _ = grid.registered_grid()
    queue = ResumeQueue(approval['cpu_hour_limit'], plan['pilot']['charged_cpu_seconds'],
                        worker_commit, plan['measurement']['commit'])
    try:
        arrays = grid.assignments(waves[0], configs)
        gate, queue.reused, orphan, state = reconcile(queue, arrays, stop)
        pilot_cost = pilot.account(scheduler=queue.scheduler)
        if (pilot_cost['pending'] or pilot_cost['failed'] or pilot_cost['reserved_seconds']
                or pilot_cost['spent_seconds'] + pilot.earlier_charge() != queue.committed_pilot_seconds):
            raise ValueError('pilot accounting differs from the final plan')
        new_seconds = sum(wave['reserved_cpu_seconds'] for wave in waves) + GATE_LIMIT * len(waves) - state['reserved_seconds']
        bound = require_budget(queue.committed_pilot_seconds, state, new_seconds, queue.budget)
        grant = pilot.grant(new_seconds, 0, queue.scheduler)
        reused_count = sum(len(arrays[index]['runs']) for index in queue.reused)
        recovery = grid.GRID / 'resumes' / stop_hash
        recovery.mkdir(parents=True, exist_ok=False)
        atomic_json(recovery / 'approval.json', dict(worker_commit=worker_commit, recovery_commit=recovery_commit,
                    stopped_sha256=stop_hash, accepted_jobs=queue.reused, reused_tasks=reused_count, grant=grant,
                    committed_cpu_seconds=bound, accounting=state))
        atomic_json(recovery / 'disk-wave-01-before-stop.json', read(grid.GRID / 'disk-wave-01.json'))
        if digest(stop_path) != stop_hash or not queue.held(gate):
            raise ValueError('the STOP record or held gate changed before recovery')
        orphan.rename(recovery / orphan.name)
        stop_path.rename(recovery / stop_path.name)
        print(f'Recovered {reused_count} accepted tasks behind gate {gate}', flush=True)
        submit_waves(queue, waves, configs, gate, reused_count)
    except BaseException as error:
        stop_phase(stop_path, dict(error=str(error), operation='resume grid'))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('worker_commit')
    parser.add_argument('recovery_commit')
    parser.add_argument('stop_sha256')
    args = parser.parse_args()
    resume(args.worker_commit, args.recovery_commit, args.stop_sha256)
