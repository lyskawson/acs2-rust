from math import ceil

ACCOUNT_LIMIT = 500
MPX_RESERVE = 16
ADMISSION_LIMIT = ACCOUNT_LIMIT - MPX_RESERVE
RUNNING_LIMIT = 40
GATE_LIMIT = 60


def plan_waves(cells, other_jobs):
    if not cells or not 0 <= other_jobs < ACCOUNT_LIMIT:
        raise ValueError('invalid remaining grid or account job count')
    width = min((ADMISSION_LIMIT - other_jobs - 2) // 2, 240)
    if width < 1:
        raise ValueError('no slots for overlapping waves and gates')
    order = sorted(cells, key=lambda cell: (-cell['limit_seconds'], cell['task'], cell['arm'], cell['seed']))
    count = ceil(len(order) / width)
    return [order[index::count] for index in range(count)]


def admit(queue, wave, arrays, last_gate, final, account_jobs=None):
    queue.guard()
    size = sum(len(array['runs']) for array in arrays)
    if not size or any(not 1 <= array['slots'] <= len(array['runs']) for array in arrays):
        raise ValueError('invalid wave allocation')
    if sum(array['slots'] for array in arrays) > RUNNING_LIMIT:
        raise ValueError('wave exceeds 40 running jobs')
    count = queue.account_jobs() if account_jobs is None else account_jobs
    if count + size + int(not final) > ADMISSION_LIMIT:
        return None
    if last_gate is not None and not queue.held(last_gate):
        raise ValueError('previous afterok gate is missing or released')
    queue.disk(wave)
    predecessor = [] if last_gate is None else [last_gate]
    jobs = []
    for index, array in enumerate(arrays):
        queue.guard()
        jobs.append(queue.launch(wave, index, array, predecessor))
    gate = None if final else queue.launch_gate(wave, jobs)
    if last_gate is not None:
        queue.guard()
        queue.release(last_gate)
    return dict(arrays=jobs, gate=gate, predecessor=last_gate)
