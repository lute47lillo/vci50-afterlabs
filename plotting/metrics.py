"""Score complete, paired VCI-50 runs without exposing labels to learners."""
import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from src.protocol import load_tasks, episodes, read_csv

SCORES           = ('accuracy', 'normalized_accuracy', 'adaptation_s', 'inference_s', 'total_s')
DEFAULT_LEARNERS = ('cnn', 'features', 'finetune', 'retrieval', 'meta_icl', 'cue_average')

# =================
# I/O
# =================
def require(condition, message):
    if not condition: raise ValueError(message)

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        
def read_json(path):
    return json.loads(path.read_text())

def load_metadata(data, tasks):
    """Use private metadata only at scoring time, never in the learner runner."""
    task_map = {t['task_id']: t for t in tasks}
    design   = read_json(data / 'design' / 'tasks.json')
    families = {t['task_id']: t['family'] for t in design}
    
    require(len(design) == 50 and set(families) == set(task_map), 'Design manifest does not match public tasks.')
    require(len(set(families.values())) == 10 and all(list(families.values()).count(f) == 5 for f in set(families.values())), 'Expected ten families with five tasks each.')
    
    labels   = read_csv(data / 'scoring' / 'labels.csv')
    truth    = {(r['task_id'], r['image']): r['label'] for r in labels}
    expected = {(t['task_id'], p.relative_to(t['folder']).as_posix()) for t in tasks for p in t['query_paths']}
    
    require(len(labels) == len(truth) == 500 and set(truth) == expected, 'Expected exactly 500 unique matching test labels.')
    for t in tasks:
        counts = [sum(truth[t['task_id'], p.relative_to(t['folder']).as_posix()] == c for p in t['query_paths']) for c in t['classes']]
        require(sum(counts) == 10 and min(counts) > 0 and max(counts)-min(counts) <= 1, f"{t['task_id']}: invalid or unbalanced query labels.")
    return families, truth

def load_configs(results, learners):
    missing = [name for name in learners if not (results / name / 'config.json').is_file()]
    require(not missing, f"Missing results for {', '.join(missing)} in {results}. "
            "Run those learners or use --learners to select the available results.")
    configs = {name: read_json(results / name / 'config.json') for name in learners}
    first   = configs[learners[0]]
    fields  = ('dataset_sha256', 'budgets', 'runs', 'seed', 'task_count', 'query_count')
    
    for name, cfg in configs.items():
        require(cfg['learner'] == name and not cfg.get('fixture_only'), f'{name}: invalid production configuration.')
        require(all(cfg[k] == first[k] for k in fields), f'{name}: evaluation protocol differs from other learners.')
    
    budgets, runs = first['budgets'], first['runs']
    require(budgets and budgets == sorted(set(budgets)) and
        all(3 <= n <= 100 for n in budgets) and runs >= 1,
        'Invalid budget or run configuration.')
    
    require(first['task_count'] == 50 and first['query_count'] == 10, 'Expected 50 tasks and 10 queries each.')
    return configs, budgets, runs, first['seed']

# =================
# Compute Scores
# =================
def score_episode(record, ep, truth, family, learner):
    """Verify the recorded support/query split against the shared protocol."""
    classes = ep['classes']
    folder  = ep['folder']
    support = [p.relative_to(folder).as_posix() for p in ep['support']]
    query   = [p.relative_to(folder).as_posix() for p in ep['query']]
    keys    = {k: ep[k] for k in ('task_id', 'run', 'budget', 'seed')}
    
    expected = dict(**keys, classes=classes, n_classes=len(classes), support_images=support, 
                    support_labels=[classes[int(y)] for y in ep['labels']], query_images=query)
    require(all(record.get(k) == v for k, v in expected.items()), f'{learner}: episode mismatch {keys}.')
    
    predictions = record['predictions']
    require(len(predictions) == 10 and all(p is None or p in classes for p in predictions), f'{learner}: invalid prediction record {keys}.')
    
    times = {k: float(record[k]) for k in ('adaptation_s', 'inference_s', 'total_s')}
    require(all(np.isfinite(v) and v >= 0 for v in times.values()) and 
            np.isclose(times['total_s'], times['adaptation_s']+times['inference_s'], rtol=1e-8, atol=1e-9),
            f'{learner}: invalid timing record {keys}.')
    
    base   = dict(learner=learner, **keys, family=family, n_classes=len(classes))
    scored = []
    for path, pred in zip(query, predictions):
        target = truth[ep['task_id'], path]
        scored.append(dict(**base, image=path, prediction=pred, target=target, correct=int(pred == target), invalid_prediction=int(pred is None)))
    
    acc    = sum(r['correct'] for r in scored)/10
    chance = 1/len(classes)
    row    = dict(**base, accuracy=acc, chance=chance, normalized_accuracy=(acc-chance)/(1-chance), 
                  invalid_predictions=sum(r['invalid_prediction'] for r in scored), **times)
    return row, scored

def score_all(results, learners, tasks, budgets, runs, seed, families, truth):
    scores, predictions = [], []
    expected            = list(episodes(tasks, budgets, runs, seed))
    names               = [f"{ep['task_id']}_r{ep['run']:02d}_n{ep['budget']:03d}.json" for ep in expected]
    
    for learner in learners:
        folder = results / learner / 'raw'
        actual = {p.name for p in folder.glob('*.json')}
        require(actual == set(names), f'{learner}: missing {len(set(names)-actual)} or unexpected {len(actual-set(names))} episodes; finish the run first.')
        
        for ep, name in zip(expected, names):
            row, scored = score_episode(read_json(folder / name), ep, truth, families[ep['task_id']], learner)
            scores.append(row)
            predictions.extend(scored)
    return scores, predictions

def aulc(budgets, accuracy):
    """Normalized trapezoidal area on the actual (possibly unequal) budget spacing."""
    if len(budgets) < 2:
        raise ValueError('AULC requires at least two distinct budgets.')
    x, y = np.asarray(budgets), np.asarray(accuracy)
    return float(np.sum(np.diff(x)*(y[:-1]+y[1:])/2)/(x[-1]-x[0]))

def interval(values, draws):
    values    = np.asarray(values, dtype=float)
    low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return float(low), float(high)

def summarize(values, draws, keys):
    row = {}
    for key in keys:
        array = np.array([v[key] for v in values])
        low, high = interval(array, draws)
        row.update({key: float(array.mean()), f'{key}_ci_low': low, f'{key}_ci_high': high})
    return row

def aggregate(scores, learners, task_ids, budgets, runs, bootstrap, seed):
    """Average runs within tasks, then aggregate eligible tasks."""
    lookup = {(r['learner'], r['task_id'], r['budget'], r['run']): r for r in scores}
    rng    = np.random.default_rng(seed)

    # Determine the available budgets for each task.
    available = {(r['task_id'], r['budget']) for r in scores}
    task_budgets = {tid: [n for n in budgets if (tid, n) in available] for tid in task_ids}

    require(all(task_budgets.values()), 'Every task must have at least one evaluated budget.')

    eligible = {n: [tid for tid in task_ids if n in task_budgets[tid]] for n in budgets}
    area_ids = [tid for tid in task_ids if len(task_budgets[tid]) > 1]

    # Shared bootstrap draws ensure paired comparisons across learners.
    budget_draws = {n: rng.integers(len(ids), size=(bootstrap, len(ids)))
                    for n, ids in eligible.items() if ids}

    area_draws = rng.integers(len(area_ids), size=(bootstrap, len(area_ids))) if area_ids else None

    per_task, curves, families, task_areas, overall, paired = [], [], [], [], [], []

    for learner in learners:
        task_rows = {}

        # Task-level metrics and learning-curve areas.
        for tid in task_ids:
            valid_budgets = task_budgets[tid]

            for budget in valid_budgets:
                rows = [lookup[learner, tid, budget, run] for run in range(runs)]
                row  = dict(learner=learner, task_id=tid, family=rows[0]['family'], budget=budget,
                            n_classes=rows[0]['n_classes'], runs=runs, chance=rows[0]['chance'])

                row.update({k: float(np.mean([r[k] for r in rows])) for k in SCORES})
                row['invalid_rate'] = sum(r['invalid_predictions'] for r in rows)/(10*runs)

                task_rows[tid, budget] = row
                per_task.append(row)

            if len(valid_budgets) > 1:
                rows = [task_rows[tid, n] for n in valid_budgets]

                area = dict(learner=learner, task_id=tid, family=rows[0]['family'],
                            min_budget=min(valid_budgets), max_budget=max(valid_budgets),
                            n_budgets=len(valid_budgets),
                            aulc=aulc(valid_budgets, [r['accuracy'] for r in rows]),
                            normalized_aulc=aulc(valid_budgets, [r['normalized_accuracy'] for r in rows]))

                area.update({k: float(np.mean([r[k] for r in rows]))
                             for k in ('adaptation_s', 'inference_s', 'total_s')})
                task_areas.append(area)

        # Budget-specific learning curves and family performance.
        for budget in budgets:
            ids = eligible[budget]
            if not ids:
                continue

            rows = [task_rows[tid, budget] for tid in ids]
            curves.append(dict(learner=learner, budget=budget, n_tasks=len(rows), runs=runs,
                               chance=float(np.mean([r['chance'] for r in rows])),
                               **summarize(rows, budget_draws[budget], SCORES + ('invalid_rate',))))

            for family in dict.fromkeys(r['family'] for r in rows):
                group = [r for r in rows if r['family'] == family]

                families.append(dict(learner=learner, budget=budget, family=family, n_tasks=len(group),
                                     **{k: float(np.mean([r[k] for r in group]))
                                        for k in SCORES + ('chance', 'invalid_rate')}))

        # Overall sample efficiency across tasks with defined AULC.
        if area_ids:
            rows = [r for r in task_areas if r['learner'] == learner]

            overall.append(dict(learner=learner, n_tasks=len(rows), runs=runs,
                                min_budget=min(r['min_budget'] for r in rows),
                                max_budget=max(r['max_budget'] for r in rows),
                                **summarize(rows, area_draws,
                                            ('aulc', 'normalized_aulc', 'adaptation_s',
                                             'inference_s', 'total_s'))))

    # Paired AULC comparisons on identical tasks.
    if area_ids:
        areas = {(r['learner'], r['task_id']): r for r in task_areas}

        for a, b in combinations(learners, 2):
            differences = [areas[a, tid]['aulc'] - areas[b, tid]['aulc'] for tid in area_ids]
            low, high   = interval(differences, area_draws)

            paired.append(dict(learner_a=a, learner_b=b, n_tasks=len(area_ids),
                               aulc_difference=float(np.mean(differences)),
                               ci_low=low, ci_high=high))

    return dict(per_task=per_task, learning_curve=curves, per_family=families, task_aulc=task_areas, learner_summary=overall, paired_aulc=paired)
    
def analyze(data, results, out, learners, bootstrap=2000, bootstrap_seed=2026):
    require(bootstrap >= 100, 'Use at least 100 bootstrap resamples.')
    require(len(set(learners)) == len(learners) and learners, 'Provide unique learner names.')
    
    configs, budgets, runs, seed = load_configs(results, learners)
    tasks, fingerprint           = load_tasks(data, budgets)
    require(fingerprint == configs[learners[0]]['dataset_sha256'], 'Public dataset differs from the evaluated dataset.')
    
    families, truth     = load_metadata(data, tasks)
    scores, predictions = score_all(results, learners, tasks, budgets, runs, seed, families, truth)
    tables              = aggregate(scores, learners, [t['task_id'] for t in tasks], budgets, runs, bootstrap, bootstrap_seed)
    require(not out.exists() or not any(out.iterdir()), f'{out} is not empty; choose a fresh analysis directory.')
    
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in dict(scored_predictions=predictions, per_episode=scores, **tables).items(): write_csv(out / f'{name}.csv', rows)
    
    config = dict(learners=learners, budgets=budgets, runs=runs, seed=seed, n_tasks=50, n_query=10,
                  bootstrap=bootstrap, bootstrap_seed=bootstrap_seed, dataset_sha256=fingerprint,
                  scoring_sha256=hashlib.sha256((data/'scoring'/'labels.csv').read_bytes()).hexdigest(),
                  design_sha256=hashlib.sha256((data/'design'/'tasks.json').read_bytes()).hexdigest(),
                  learner_configs=configs, aulc_available=bool(tables['task_aulc']),
                  aulc_n_tasks=len({r['task_id'] for r in tables['task_aulc']}),
                  tasks_per_budget={str(n): len({r['task_id'] for r in scores if r['budget'] == n}) for n in budgets})
    
    (out/'analysis_config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(f'Scored {len(scores)} episodes and {len(predictions)} predictions.')
    print('All 50 tasks included across feasible sample budgets.')

    for budget, count in config['tasks_per_budget'].items():
        print(f'Budget {budget:>3}: {count}/50 tasks')

    print(f"AULC computed over {config['aulc_n_tasks']}/50 tasks.")

    if not config['aulc_available']:
        print('No tasks with multiple evaluated budgets; AULC is undefined.')
    
    if len(budgets) == 1:
        print('Single-budget pilot: AULC and paired AULC comparisons are not defined.')
    
    return tables

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--results', type=Path, default=Path('stage2_results'))
    parser.add_argument('--out', type=Path, default=Path('stage2_analysis'))
    parser.add_argument('--learners', nargs='+', default=list(DEFAULT_LEARNERS), help='Learners to score. Default: ' + ', '.join(DEFAULT_LEARNERS))
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--bootstrap-seed', type=int, default=2026)
    args = parser.parse_args()
    analyze(args.data, args.results, args.out, args.learners, args.bootstrap, args.bootstrap_seed)

if __name__ == '__main__':
    main()