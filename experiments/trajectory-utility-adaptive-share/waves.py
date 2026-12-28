from math import ceil

ACCOUNT_LIMIT = 500
RUNNING_LIMIT = 40


def plan_waves(cells, other_jobs):
    allowance = (ACCOUNT_LIMIT - other_jobs - 2) // 2
    if allowance < 1:
        raise ValueError('account has insufficient slots for overlapping waves and gates')
    count = ceil(len(cells) / min(allowance, 240))
    ordered = sorted(cells, key=lambda cell: (-cell['limit_seconds'], cell['task'], cell['arm'], cell['seed']))
    return [ordered[index::count] for index in range(count)]


def admit_wave(queue, arrays, last_gate, final):
    new_jobs = sum(len(array) for array in arrays) + (0 if final else 1)
    if queue.account_jobs() + new_jobs > ACCOUNT_LIMIT:
        return None
    if last_gate is not None and not queue.known(last_gate):
        raise ValueError('SLURM lost the dependency gate before its successor was queued')
    predecessor = last_gate
    for array in arrays:
        queue.test_array(array, afterok=predecessor, concurrency=RUNNING_LIMIT)
        predecessor = queue.submit_array(array, afterok=predecessor, concurrency=RUNNING_LIMIT)
    gate = None
    if not final:
        queue.test_held_gate(afterok=predecessor)
        gate = queue.submit_held_gate(afterok=predecessor)
    if last_gate is not None:
        queue.release(last_gate)
    return dict(last_array=predecessor, gate=gate)


def admit_parallel_wave(queue, arrays, last_gate, final):
    if not arrays or any(not 1 <= array['slots'] <= len(array['runs']) for array in arrays):
        raise ValueError('wave contains an invalid array throttle')
    if sum(array['slots'] for array in arrays) > RUNNING_LIMIT:
        raise ValueError('wave exceeds the concurrent-job limit')
    count = sum(len(array['runs']) for array in arrays) + (0 if final else 1)
    if queue.account_jobs() + count > ACCOUNT_LIMIT:
        return None
    if last_gate is not None and not queue.held(last_gate):
        raise ValueError('previous wave gate is no longer held in SLURM')
    dependencies = [last_gate] if last_gate is not None else []
    jobs = [queue.launch(array, dependencies, hold=False) for array in arrays]
    gate = None if final else queue.launch_gate(jobs)
    if last_gate is not None:
        queue.release(last_gate)
    return dict(arrays=jobs, gate=gate, predecessor=last_gate)
