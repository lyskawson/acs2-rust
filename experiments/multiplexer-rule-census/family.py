from collections import defaultdict
import csv

OPS = ('cover', 'expected', 'unexpected', 'genetic')


def genealogy(events, end):
    births, reliable, dead = {}, {}, {}
    children, edits, receipts = defaultdict(set), defaultdict(list), defaultdict(list)
    inserted = set()
    for row in csv.reader(events):
        if row[0] == 'event':
            continue
        op, t, i, p, q, before, mutation, after = map(int, row)
        if op < 4:
            parents = tuple(dict.fromkeys(x for x in (p, q) if x))
            births[i] = dict(id=i, born=t, operator=OPS[op], p1=p, p2=q, before=before,
                             mutation=mutation, after=after, parents=parents)
            for x in parents:
                children[x].add(i)
        elif op in (4, 5, 10):
            receipts[p].append((t, i, {4:'subsumer', 5:'identical', 10:'duplicate'}[op]))
        elif op in (6, 7):
            dead[i] = (t, 'quality' if op == 6 else 'deletion', p)
        elif op == 11:
            edits[i].append((t, p, q))
        elif op == 12:
            reliable[i] = (t, p)
        elif op == 13:
            inserted.add(i)
    if len(reliable) != 50:
        raise ValueError('incomplete set of first crossings')
    nodes = set()
    edges, roots = [], []
    depth = {}
    for rank, (i, (t, state)) in enumerate(reliable.items(), 1):
        tree, layer = {i}, {i}
        while layer:
            layer = {p for x in layer for p in births[x]['parents']} - tree
            tree.update(layer)
        for x in sorted(tree):
            depth[x] = 1 + max((depth[p] for p in births[x]['parents']), default=-1)
            edges.append(dict(root=i, member=x))
        nodes.update(tree)
        roots.append(dict(rank=rank, id=i, trial=t, address=state, generations=depth[i], ancestors=len(tree)-1))
    records, changes, incoming = [], [], []
    for i in sorted(nodes):
        b = births[i].copy()
        parents = b.pop('parents')
        if i not in inserted:
            raise ValueError('parent without insertion')
        siblings = set().union(*(children[x] for x in parents)) - {i}
        siblings &= inserted
        stop, cause, apps = dead.get(i, (end, 'censored', None))
        records.append(dict(b, depth=depth[i], stop=stop, lifetime=stop-b['born'], cause=cause,
                            applications=apps, siblings=len(siblings), siblings_dead=len(siblings & dead.keys()),
                            absorbed=len(receipts[i])))
        history = [(b['born'], b['operator'], b['before'], b['after'])]
        if b['operator'] == 'genetic':
            history = [(b['born'], 'mutation', b['before'], b['mutation']),
                       (b['born'], 'crossover', b['mutation'], b['after'])]
        history.extend((t, 'parent_generalization', p, q) for t, p, q in edits[i])
        for t, op, old, new in history:
            for bit in range(8):
                if ((old ^ new) | ((old ^ new) >> 8)) & (1 << bit):
                    start = (old >> (bit+8)) & 1 if old & (1 << bit) else None
                    finish = (new >> (bit+8)) & 1 if new & (1 << bit) else None
                    changes.append(dict(id=i, trial=t, operator=op, bit=bit, before=start, after=finish))
        for t, child, kind in receipts[i]:
            incoming.append(dict(recipient=i, trial=t, child=child, route=kind))
    return dict(roots=roots, ancestors=records, memberships=edges, edits=changes, receipts=incoming)
