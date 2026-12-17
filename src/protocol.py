"""Read VCI-50's public data and construct paired, nested support episodes."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def read_csv(path):
    with Path(path).open(newline='') as file:
        return list(csv.DictReader(file))

def nested_order(labels, seed):
    """Same randomized round-robin algorithm as the Stage 1 CNN baseline."""
    rng    = np.random.default_rng(seed)
    groups = {c: list(rng.permutation(np.flatnonzero(labels == c))) for c in np.unique(labels)}
    order  = []
   
    while any(groups.values()):
        for c in rng.permutation(list(groups)):
            if groups[c]:
                order.append(groups[c].pop())
    return order

def load_tasks(root, budgets):
    """Read only learner-facing files; validate all tasks before any fit."""
    root  = Path(root)
    tasks = json.loads((root / 'tasks.json').read_text())
    
    if len(tasks) != 50 or len({t['task_id'] for t in tasks}) != 50:
        raise ValueError('VCI-50 requires exactly 50 unique tasks.')
    
    digest = hashlib.sha256((root / 'tasks.json').read_bytes())
    for task in tasks:
        tid, classes = task['task_id'], task['classes']
        folder       = root / 'tasks' / tid
        support      = read_csv(folder / 'support.csv')
        
        if not budgets or any(not 3 <= n <= 100 for n in budgets):
            raise ValueError('Evaluation budgets must be between 3 and 100.')

        if not 2 <= len(classes) <= 10 or len(set(classes)) != len(classes):
            raise ValueError(f'{tid}: invalid class vocabulary.')
        
        if len(support) != task['n_support'] or not 3 <= len(support) <= 100:
            raise ValueError(f'{tid}: invalid support pool.')
        
        labels = np.array([classes.index(r['label']) for r in support], dtype=np.int64)
        if set(labels) != set(range(len(classes))):
            raise ValueError(f'{tid}: missing support classes.')
        
        paths = [folder / r['image'] for r in support]
        if len(set(paths)) != len(paths) or any(p.parent != folder / 'support' for p in paths):
            raise ValueError(f'{tid}: invalid or duplicate support paths.')
        
        query = sorted((folder / 'query').glob('*.png'))
        if len(query) != 10 or task['n_query'] != 10:
            raise ValueError(f'{tid}: expected exactly ten query images.')
        
        digest.update((folder / 'support.csv').read_bytes())
        for path in paths + query:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
        task.update(folder=folder, support_paths=paths, labels=labels, query_paths=query)
    return tasks, digest.hexdigest()

def episodes(tasks, budgets, runs, seed):
    for task in tasks:
        for run in range(runs):
            episode_seed = seed + 1000 * int(task['task_id'][1:]) + run
            order        = nested_order(task['labels'], episode_seed)

            for budget in budgets:
                
                # Skip infeasible task-budget combinations.
                if not len(task['classes']) <= budget <= len(order):
                    continue

                indices = order[:budget]
                labels  = task['labels'][indices]

                if len(set(labels)) != len(task['classes']):
                    raise RuntimeError('Support subset does not cover every class.')

                yield dict(task_id=task['task_id'], run=run, budget=budget, seed=episode_seed,
                           classes=task['classes'], labels=labels, folder=task['folder'],
                           support=[task['support_paths'][i] for i in indices], query=task['query_paths'])