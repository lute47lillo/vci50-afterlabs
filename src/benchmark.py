"""Run VCI-50 learners on identical support episodes; save raw predictions and times."""
import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import torch
from learners import CNNLearner, ResNetBackbone, FeatureLearner, FineTuneLearner, RetrievalLearner, MetaICLLearner, CueAverageLearner, CUES, SIDE
from protocol import load_tasks, episodes

CUE_LEARNERS   = {'cue_average': CueAverageLearner}
RESNET_METHODS = ('features', 'finetune', 'retrieval', 'meta_icl', 'spatial_prototypes', *CUE_LEARNERS)
METHODS        = ('cnn',) + RESNET_METHODS

def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def get_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but not available.')
    return device

def build_learner(name, args, device, backbone=None):
    if name == 'cnn':
        return CNNLearner(device, args.cnn_steps, args.cnn_lr)
    if name == 'features':
        return FeatureLearner(backbone, args.logreg_c)
    if name == 'finetune':
        return FineTuneLearner(backbone, args.finetune_steps, args.finetune_lr)
    if name == 'retrieval':
        return RetrievalLearner(backbone)
    if name == 'meta_icl':
        return MetaICLLearner(backbone, args.meta_checkpoint)
    if name in CUE_LEARNERS:
        return CUE_LEARNERS[name](backbone)

def configuration(name, args, device, fingerprint):
    """Record the settings that affect predictions or measured latency."""
    settings = {'learner': name, 'dataset_sha256': fingerprint, 'budgets': args.budgets,
                'runs': args.runs, 'seed': args.seed, 'task_count': 50, 'query_count': 10,
                'device': str(device), 'cpu_threads': args.threads, 'platform': platform.platform(),
                'python': platform.python_version(),
                'versions': {p: version(p) for p in ('torch', 'torchvision', 'numpy', 'Pillow', 'scikit-learn', 'requests')}}
    if device.type == 'cuda':
        settings['gpu'] = torch.cuda.get_device_name(device)
    if name == 'cnn':
        settings.update(steps=args.cnn_steps, lr=args.cnn_lr, image_size=64)
    if name in RESNET_METHODS:
        settings.update(backbone='resnet18', weights='IMAGENET1K_V1', image_size=args.resnet_size)
    if name == 'features':
        settings.update(logreg_c=args.logreg_c)
    if name == 'finetune':
        settings.update(steps=args.finetune_steps, lr=args.finetune_lr, trainable='layer4+head')
    if name == 'meta_icl':
        checkpoint = torch.load(args.meta_checkpoint, map_location='cpu', weights_only=True)
        settings.update(meta_checkpoint_sha256=hashlib.sha256(args.meta_checkpoint.read_bytes()).hexdigest(),
                        meta_architecture=checkpoint['architecture'], meta_training=checkpoint['training'],
                        query_mode='independent contextual predictions')
    if name in CUE_LEARNERS:
        settings.update(cues=list(CUES), cue_image_size=SIDE)
    if name == 'cue_average':
        settings.update(selection='uniform_cosine_average')
    
    return settings

def relative_paths(paths, folder):
    return [p.relative_to(folder).as_posix() for p in paths]

def record_result(episode, result):
    classes = episode['classes']
    if len(result.predictions) != 10 or any(not -1 <= p < len(classes) for p in result.predictions):
        raise ValueError('Learner must return ten valid class indices or -1 for invalid answers.')
    return dict(task_id=episode['task_id'], run=episode['run'], budget=episode['budget'],
                seed=episode['seed'], n_classes=len(classes), classes=classes,
                support_images=relative_paths(episode['support'], episode['folder']),
                support_labels=[classes[int(y)] for y in episode['labels']],
                query_images=relative_paths(episode['query'], episode['folder']),
                predictions=[classes[p] if p >= 0 else None for p in result.predictions],
                adaptation_s=result.adaptation_s, inference_s=result.inference_s,
                total_s=result.adaptation_s + result.inference_s, details=result.details)

def episode_path(folder, episode):
    return folder / f"{episode['task_id']}_r{episode['run']:02d}_n{episode['budget']:03d}.json"

def verify_record(record, episode):
    expected = dict(task_id=episode['task_id'], run=episode['run'], budget=episode['budget'],
                    seed=episode['seed'], classes=episode['classes'],
                    support_images=relative_paths(episode['support'], episode['folder']),
                    support_labels=[episode['classes'][int(y)] for y in episode['labels']],
                    query_images=relative_paths(episode['query'], episode['folder']))
    
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('Existing episode does not match the current support/query split.')
    
    if len(record['predictions']) != 10 or any(p is not None and p not in record['classes'] for p in record['predictions']):
        raise ValueError('Invalid saved predictions.')

def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)

def export_results(out, records, name):
    """Export only raw data. Hidden labels and aggregate scoring are not read here."""
    predictions, timings = [], []
    for r in records:
        keys = {k: r[k] for k in ('task_id', 'run', 'budget', 'seed', 'n_classes')}
        keys['learner'] = name
        for path, prediction in zip(r['query_images'], r['predictions']):
            predictions.append(dict(**keys, image=path, prediction=prediction, invalid_prediction=int(prediction is None)))
        
        timings.append(dict(**keys, adaptation_s=r['adaptation_s'], inference_s=r['inference_s'],
                            total_s=r['total_s'], trainable_parameters=r['details']['trainable_parameters'],
                            support_images=';'.join(r['support_images'])))
    write_csv(out / 'predictions.csv', predictions)
    write_csv(out / 'episodes.csv', timings)

def run_method(name, learner, tasks, args, config):
    out   = args.out / name
    saved = out / 'raw'
    saved.mkdir(parents=True, exist_ok=True)
    
    config_path = out / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f'{out}: configuration changed; choose a fresh --out directory.')
    else:
        if any(saved.glob('*.json')):
            raise ValueError(f'{out}: raw episodes exist without a configuration.')
        atomic_json(config_path, config)
    
    records = []
    count   = sum(len(t['classes']) <= n <= len(t['support_paths']) for t in tasks for n in args.budgets) * args.runs
    for ep in episodes(tasks, args.budgets, args.runs, args.seed):
        path = episode_path(saved, ep)
       
        if path.exists():
            record = json.loads(path.read_text())
            verify_record(record, ep)
        else:
            record = record_result(ep, learner.run(ep))
            atomic_json(path, record)
        
        records.append(record)
        if len(records) % 50 == 0 or len(records) == count:
            print(f'{name}: {len(records)}/{count} episodes', flush=True)
    
    if len(records) != count or len(list(saved.glob('*.json'))) != count:
        raise RuntimeError(f'{name}: incomplete or unexpected episodes.')
    export_results(out, records, name)
    print(f'{name}: complete — {count} episodes, {count * 10} predictions.', flush=True)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('stage2_results'))
    parser.add_argument('--learners', nargs='+', choices=METHODS, required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=[3, 5, 10, 15, 20, 25, 50, 75, 100])
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--cnn-steps', type=int, default=25)
    parser.add_argument('--cnn-lr', type=float, default=.003)
    parser.add_argument('--resnet-size', type=int, default=224)
    parser.add_argument('--logreg-c', type=float, default=1.)
    parser.add_argument('--finetune-steps', type=int, default=10)
    parser.add_argument('--finetune-lr', type=float, default=.0001)
    parser.add_argument('--meta-checkpoint', type=Path, default=Path('meta_icl_prior/meta_icl.pt'))

    args          = parser.parse_args()
    args.budgets  = sorted(set(args.budgets))
    args.learners = list(dict.fromkeys(args.learners))

    if any(not 3 <= n <= 100 for n in args.budgets) or args.runs < 1 or args.threads < 1 or args.seed < 0:
        parser.error('Budgets between 3 and 100; runs/threads >=1; seed >=0.')

    if min(args.cnn_steps, args.finetune_steps) < 1 or args.resnet_size < 32:
        parser.error('Positive step counts and ResNet image size >=32 required.')

    if min(args.cnn_lr, args.finetune_lr, args.logreg_c) <= 0:
        parser.error('Learning rates and C must be positive.')

    return args

def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    tasks, fingerprint = load_tasks(args.data, args.budgets)
    for task in tasks:
        if not any(len(task['classes']) <= n <= len(task['support_paths']) for n in args.budgets):
            raise ValueError(f"{task['task_id']}: no feasible evaluation budget.")
    
    device = get_device(args.device)
    if 'meta_icl' in args.learners:
        if not args.meta_checkpoint.is_file():
            raise FileNotFoundError(f'Meta-ICL checkpoint not found: {args.meta_checkpoint}')
        if any(len(t['classes']) > 5 for t in tasks):
            raise ValueError('Meta-ICL requires at most five classes per task.')
    
    backbone = None
    for name in args.learners:
        config = configuration(name, args, device, fingerprint)
        if name in RESNET_METHODS and backbone is None:
            backbone = ResNetBackbone(device, args.resnet_size)
        learner = build_learner(name, args, device, backbone)
        run_method(name, learner, tasks, args, config)

if __name__ == '__main__':
    main()