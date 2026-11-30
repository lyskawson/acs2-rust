import argparse
import csv
import hashlib

from pathlib import Path
import subprocess

from grid_run import (
    BINARY_SHA, MEASUREMENT, PARTITION, PLAN_SHA,
    array_command, atomic_json, digest, execute, grant, operations_identity, pilot_records,
    pinned, read, record_accounting, require_budget, schedule, settled_charge, stop_phase, stopped_records,
)

PREDECESSOR_FIELDS = ('JobIDRaw', 'State', 'ExitCode', 'End')
WAVE_ONE_SHA = '45ed61eeedbedc420b3771f118f946763c17dc0b1eadf8b7e66e1ad573cd6b49'
VERIFIED_WAVE_ONE_SHA = '30b5ce7c644dd7b30f8cc7ddca5a20b39bd206e8bc215d0cb578a72694c56cd0'


def predecessors(root, batches):
    if (root / 'STOP.json').exists():
        raise ValueError('a STOP requires a separate approval')
    registered = list(range(1, 14))
    submissions = sorted(path.name for path in (root / 'submissions').glob('*.json'))
    if submissions != [f'{number:02}.json' for number in registered]:
        raise ValueError('expected only the 13 settled first-wave arrays')
    ids, expected = [], {}
    for number, runs in zip(registered, batches[:13]):
        name = f'{number:02}.json'
        launch = read(root / 'submissions' / name)
        assignment = read(root / 'assignments' / name)
        jid = launch['array_id']
        if (type(jid) is not int or jid in ids or launch['wave'] != 1
                or launch['dependency'] != (ids[-1] if ids else None)
                or launch['plan_sha256'] != PLAN_SHA or assignment['runs'] != runs):
            raise ValueError('first-wave assignment or dependency differs')
        ids.append(jid)
        expected.update({f'{jid}_{slot}': run['limit_seconds'] for slot, run in enumerate(runs)})
    raw, records = record_accounting(ids)
    sealed = root / 'wave-one-accounting.psv'
    if (digest(sealed) != WAVE_ONE_SHA or hashlib.sha256(raw.encode()).hexdigest() != WAVE_ONE_SHA
            or len(records) != 420 or {row['JobID'] for row in records} != expected.keys()
            or len({row['JobIDRaw'] for row in records}) != 420):
        raise ValueError('fresh sacct evidence differs from the verified first wave')
    if any((row['State'], row['ExitCode'], row['AllocCPUS'], row['Partition'])
           != ('COMPLETED', '0:0', '1', PARTITION)
           or not 0 < int(row['CPUTimeRAW']) <= expected[row['JobID']]
           or not row['End'].startswith('2026-11-29T') for row in records):
        raise ValueError('first-wave task has not completed successfully within its limit')
    if digest(root / 'wave-one-sha256.txt') != VERIFIED_WAVE_ONE_SHA:
        raise ValueError('sealed wave-one manifest changed')
    return ids, records


def submit(study, measurement_repo):
    root = study / 'grid-restart'
    plan, batches = schedule()
    pinned(study, measurement_repo)
    authority = read(root / 'authorization.json')
    operations = operations_identity()
    if (authority['plan_sha256'] != PLAN_SHA or authority['operations_sha256'] != operations
            or authority['measurement_commit'] != MEASUREMENT or authority['binary_sha256'] != BINARY_SHA):
        raise ValueError('pinned measurement or schedule identity differs')
    ids, records = predecessors(root, batches)
    spent = settled_charge(pilot_records(study, plan), stopped_records(study), records)
    second = batches[13:]
    reservations = sum(run['limit_seconds'] for batch in second for run in batch)
    task_count = sum(map(len, second))
    budget = plan['scheduler']['cumulative_limit_cpu_seconds']
    bound = require_budget(spent, dict(spent_seconds=0, reserved_seconds=0), reservations, budget / 3600)
    if (len(second), task_count, spent, reservations, budget) != (12, 435, 90986, 111120, 540000):
        raise ValueError('approved wave-two scope or accounting differs')
    now_grant = grant(reservations, task_count)
    if now_grant['submitted_jobs_limit'] != 500:
        raise ValueError('account job limit changed')
    source = root / 'wave-two-predecessors.psv'
    with source.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDECESSOR_FIELDS, delimiter='|', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    release_path = root / 'wave-two-release.json'
    if release_path.exists():
        raise ValueError('second wave has an existing release record')
    atomic_json(release_path, dict(
        authorization='User authorized release based on sacct in place of the expired afterok dependency',
        first_wave_two_batch=14, scheduler_dependency_for_first_batch=None,
        previous_array_id=ids[-1], wave_one_array_ids=ids,
        reason='The scheduler purged the completed predecessor after MinJobAge=300 s. Automatic SSH approval became unavailable before the last first-wave array ended.',
        completed_tasks=420, state='COMPLETED', exit_code='0:0', timeouts=0,
        last_completed=max(row['End'] for row in records),
        predecessor_fields=PREDECESSOR_FIELDS, predecessor_file=source.name, predecessor_sha256=digest(source),
        accounting_file='wave-one-accounting.psv', accounting_sha256=WAVE_ONE_SHA,
        control_runs_compared=190, archive_rows_compared=1520, archive_binary64_differences=0,
        spent_cpu_seconds=spent, reserved_cpu_seconds=reservations, cumulative_commitment_cpu_seconds=bound,
        cumulative_limit_cpu_seconds=budget, grant=now_grant, operation_sha256=digest(Path(__file__)),
    ))
    print(f"preflight: sshare_used={now_grant['used_cpu_seconds']} queued={now_grant['queued_jobs']} "
          f"new={task_count} submit_limit={now_grant['submitted_jobs_limit']} spent={spent} "
          f"reserved={reservations} cumulative={bound} cpu_limit={budget}", flush=True)
    previous = None
    try:
        for number, runs in enumerate(second, 14):
            _, current = schedule()
            if current[number-1] != runs or operations_identity() != operations or (root / 'STOP.json').exists():
                raise ValueError('schedule changed or a STOP was recorded during admission')
            wall = runs[0]['limit_seconds']
            assignment = root / 'assignments' / f'{number:02}.json'
            atomic_json(assignment, dict(batch=number, plan_sha256=PLAN_SHA, operations_sha256=operations, runs=runs))
            cmd = array_command(study, measurement_repo, assignment, number, runs, previous)
            metadata = dict(command=cmd, plan_sha256=PLAN_SHA, limit_seconds=wall, runs=len(runs),
                            dependency=previous, array_id=None, wave=2, grant=grant(reservations, len(runs)),
                            commitment_cpu_seconds=bound)
            if number == 14:
                metadata.update(verified_predecessor=ids[-1], predecessor_release_sha256=digest(release_path))
            record = root / 'submissions' / assignment.name
            atomic_json(record, metadata)
            try:
                metadata['test_only'] = execute(cmd[:1] + ['--test-only'] + cmd[1:])
                atomic_json(record, metadata)
                if (root / 'STOP.json').exists():
                    raise ValueError('a STOP was recorded before sbatch')
                response = execute(cmd).strip()
            except subprocess.CalledProcessError as error:
                atomic_json(record, dict(metadata, error_output=error.output, return_code=error.returncode))
                raise
            previous = int(response.split(';')[0])
            atomic_json(record, dict(metadata, array_id=previous, response=response))
            reservations -= wall * len(runs)
            print(number, previous, len(runs), wall, flush=True)
    except BaseException as error:
        stop_phase(root / 'STOP.json', dict(kind='submission', wave=2, error=str(error),
                                            output=getattr(error, 'output', None)))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--measurement-repo', type=Path, default=Path.home() / 'acs2-tu')
    args = parser.parse_args(argv)
    submit(args.runs.resolve(), args.measurement_repo.resolve())


if __name__ == '__main__':
    main()
