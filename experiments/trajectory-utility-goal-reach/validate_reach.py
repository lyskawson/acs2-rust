from copy import deepcopy

from reach_registration import ARMS, BINS, MATCHED, RANDOM, ROUTES, S1, label, registered
from grid_identity import compare
from validate import nat, ratio, validate_row as validate_measures
from validate_proportions import validate_test_caps


def counters_by_key(data, keys):
    if set(data) != set(keys) or not all(map(nat, data.values())):
        raise ValueError('invalid count fields')
    return data


def arm_for(arm_label):
    for agent, reach, share, source in ARMS:
        if label(agent, share) == arm_label:
            return agent, reach, 0.75 if share == '3/4' else 0.0, source
    raise ValueError('unregistered goal-reach arm')


def validate_row(row, config, agent, seed, commit, target):
    configured_agent, reach, share, _ = arm_for(config['row_arm'])
    expected_utility = dict(tu_share=share, candidates=8, refresh_steps=2000)
    q = None
    if configured_agent == MATCHED:
        q = registered()[0]['dose_control']['mazes'][config['task']]['q_m']
        expected_utility['dose_fallback_probability'] = q
    if (agent, seed in range(42, 62), config['trajectory_utility'],
            config.get('per_start_diagnostics'), config.get('second_test_cap'), row.get('task')) != (
            configured_agent, True, expected_utility, True, 100, config['task']):
        raise ValueError('invalid goal-reach run parameters')
    if row.get('agent') != (agent if share else S1):
        raise ValueError('wrong realized learner for goal-reach arm')
    validate_test_caps(row, config)
    counters = row['goal_reach']
    draws = counters_by_key(counters['realized_draws'], ROUTES)
    if 'reward_updates' in counters:
        raise ValueError('obsolete goal-reach reward count name')
    reward = counters_by_key(counters['reward_carrying_updates'], ROUTES)
    replay = row['replay_diagnostics']
    tu = draws['trajectory_utility']
    fallback = counters['tu_fallbacks']
    forced = counters['forced_tu_fallbacks']
    if (counters['reach_filter'], counters['tu_share'], counters['requested_tu_share'],
            counters['realized_tu_share']) != (reach, share, share * (2 / 3), ratio(tu, sum(draws.values()))):
        raise ValueError('requested or realized TU share differs')
    if (sum(draws.values()) != row['replay_updates'] or draws['original'] != replay['original']
            or draws['hindsight'] != replay['strategies']['future'] or not nat(fallback)
            or not nat(forced) or forced > fallback or (not q and forced)):
        raise ValueError('realized replay routes do not reconcile')
    vector = counters['value_updates_per_goal']
    goals = {item['goal'] for item in vector}
    if len(vector) != len(goals) or len(goals) != config['registration']['walkable_cells']:
        raise ValueError('the full goal vector is required')
    recorded_goals = {pair['goal'] for block in row['evaluation_blocks'].values() for pair in block['starts']}
    if not recorded_goals <= goals:
        raise ValueError('goal vector and pair records disagree')
    writes = {route: 0 for route in ROUTES}
    for entry in vector:
        entry_counts = counters_by_key(entry['updates'], ROUTES)
        for route in ROUTES:
            writes[route] += entry_counts[route]
    for route in ROUTES:
        if reward[route] > writes[route] or (not draws[route] and writes[route]):
            raise ValueError('reward or value writes are impossible')
    if replay['per_goal_rewards']['reward_updates'] != {
        'original': writes['original'], 'relabeled': writes['hindsight'] + writes['trajectory_utility']
    }:
        raise ValueError('per-goal and learner value writes disagree')
    for route in ROUTES[1:]:
        histogram = counters_by_key(counters['copy_first_reach'][route], BINS)
        if sum(histogram.values()) != draws[route]:
            raise ValueError('copy lookahead does not reconcile with realized draws')
    hist = counters['copy_first_reach']['trajectory_utility']
    hindsight_hist = counters['copy_first_reach']['hindsight']
    if (hindsight_hist['unreached'] or (reach == 'reached' and hist['unreached'])
            or (reach == 'unreached' and (hist['unreached'] != tu or reward['trajectory_utility']))):
        raise ValueError('copy reach or reward violates the assigned filter')
    adapted = deepcopy(row)
    del adapted['test_caps']
    adapted.pop('goal_reach')
    if share:
        stats = row['trajectory_utility']['diagnostics']
        parameters = adapted['agent_parameters']['trajectory_utility']
        if q is not None:
            if (parameters.pop('dose_fallback_probability'), parameters.pop('dose_fallback_stream')) != (q, 14):
                raise ValueError('dose fallback configuration differs')
        expected_filter = None if reach == 'none' else reach
        if (parameters.pop('reach_filter', None), parameters.pop('tu_share'), parameters['route_probabilities']) != (
            expected_filter, share, dict(original=1 / 3, hindsight=(1 - share) * (2 / 3),
                                         trajectory_utility=share * (2 / 3))
        ):
            raise ValueError('measure, reach filter or route law differs')
        if (stats['tu_fallbacks'], stats['reward_updates'], replay['strategies']['trajectory_utility']) != (
                fallback, writes, tu):
            raise ValueError('legacy TU diagnostics and reach counters disagree')
        if ((reach == 'reached' and stats['assignments'] != stats['assignments_reached_in_trajectory'])
                or (reach == 'unreached' and stats['assignments_reached_in_trajectory'])):
            raise ValueError('a TU assignment falls outside its reach filter')
        parameters['route_probabilities'] = {route: 1 / 3 for route in ROUTES}
        adapted['agent'] = RANDOM
        validate_measures(adapted, config, RANDOM, seed, commit, target)
    else:
        if tu or fallback:
            raise ValueError('zero TU share has a TU request')
        validate_measures(adapted, config, S1, seed, commit, target)


def cumulative(rows):
    previous = None
    for row in rows:
        counts = deepcopy(row['goal_reach'])
        del counts['realized_tu_share']
        if previous is not None:
            check_cumulative(counts, previous)
        previous = counts


def check_cumulative(current, previous):
    if isinstance(previous, dict):
        if set(current) != set(previous):
            raise ValueError('counter keys change between checkpoints')
        for key, value in previous.items():
            check_cumulative(current[key], value)
    elif isinstance(previous, list):
        if len(current) != len(previous):
            raise ValueError('goal universe changes between checkpoints')
        for new, old in zip(current, previous):
            check_cumulative(new, old)
    elif ((type(previous) is int and current < previous)
          or (type(previous) is not int and current != previous)):
        raise ValueError('a counter decreased or the goal universe changed')


def compare_archive(rows, original, seed, targets, blocks, previous_pilot=False):
    def normalized(data, extended):
        for row in data:
            copy = deepcopy(row)
            if previous_pilot:
                stats = copy['goal_reach']
                if 'reward_updates' in stats:
                    stats['reward_carrying_updates'] = stats.pop('reward_updates')
                    stats['forced_tu_fallbacks'] = 0
            else:
                copy.pop('goal_reach', None)
            if not extended:
                copy.pop('test_caps', None)
            if 'test_caps' in copy:
                del copy['test_caps']['extended']['cumulative_cpu_seconds']
            if 'trajectory_utility' in copy:
                cost = copy['trajectory_utility']['cost']
                for key in tuple(cost):
                    if key.endswith('cpu_seconds'):
                        del cost[key]
            yield copy
    extended = 'test_caps' in original[0]
    return compare(normalized(rows, extended), normalized(original, extended), [seed], targets, blocks)
