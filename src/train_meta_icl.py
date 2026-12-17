"""Train a contextual learner on fresh synthetic latent tasks, never VCI-50 images."""
import argparse
import csv
import json
import random
import torch

from pathlib import Path
from torch.nn import functional as F
from vci50.src.benchmark import get_device
from vci50.src.learners import clock, ContextTransformer, synthetic_episode, TASK_TYPES, CHECKPOINT_VERSION

def sample_batch(args, rng, device, kind):
    budget    = rng.choice(args.budgets)
    n_classes = rng.randint(2, min(5, budget))
    return n_classes, synthetic_episode(args.batch_size, budget, args.queries, n_classes, kind, device, latent_dim=args.latent_dim)

def evaluate(model, args, device):
    """Independent synthetic tasks; diagnostic only, never benchmark selection."""
    torch.manual_seed(args.seed + 1)
    rng = random.Random(args.seed + 1)
    model.eval()
    results = {}
    
    with torch.no_grad():
        
        for kind in TASK_TYPES:
            correct, total, loss, chance = 0, 0, 0., 0.
            for _ in range(args.val_batches):
                c, (support, labels, query, target) = sample_batch(args, rng, device, kind)
                logits   = model(support, labels, query, c)
                n        = target.numel()
                correct += (logits.argmax(-1) == target).sum().item()
                loss    += F.cross_entropy(logits.reshape(-1, c), target.flatten(), reduction='sum').item()
                chance  += n / c
                total   += n
            results[kind] = dict(accuracy=correct / total, chance=chance / total, loss=loss / total, predictions=total)
    return results

def train(args):
    torch.set_num_threads(args.threads)
    
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    rng    = random.Random(args.seed)
    
    architecture = dict(feature_dim=512, hidden_dim=args.hidden_dim, layers=args.layers, heads=args.heads, max_classes=5)
    
    model     = ContextTransformer(**architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.out / 'meta_icl.pt'
    if checkpoint_path.exists() or (args.out / 'training_log.csv').exists():
        raise FileExistsError('Training output exists; use a fresh --out directory.')
    
    start = clock(device)
    logs  = []
    loss_sum, correct, total, steps = 0., 0, 0, 0
    model.train()
    
    for step in range(1, args.steps + 1):
        kind = rng.choice(TASK_TYPES)
        c, (support, labels, query, target) = sample_batch(args, rng, device, kind)
        optimizer.zero_grad(set_to_none=True)
        
        logits = model(support, labels, query, c)
        loss   = F.cross_entropy(logits.reshape(-1, c), target.flatten())
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        
        loss_sum += loss.item()
        correct  += (logits.detach().argmax(-1) == target).sum().item()
        total    += target.numel()
        steps    += 1
        
        if step % args.log_every == 0 or step == args.steps:
            row = dict(step=step, loss=loss_sum / steps, accuracy=correct / total, elapsed_s=clock(device) - start)
            logs.append(row)
            print(f"step {step}/{args.steps} | loss {row['loss']:.4f} | accuracy {row['accuracy']:.3f}", flush=True)
            loss_sum, correct, total, steps = 0., 0, 0, 0
    
    duration   = clock(device) - start
    diagnostic = evaluate(model, args, device)
    training   = dict(seed=args.seed, steps=args.steps, batch_size=args.batch_size, queries=args.queries,
                    budgets=args.budgets, latent_dim=args.latent_dim, lr=args.lr, weight_decay=.01,
                    task_types=list(TASK_TYPES), synthetic_tasks=args.steps * args.batch_size,
                    training_s=duration, device=str(device), torch_version=str(torch.__version__),
                    validation_seed=args.seed + 1, val_batches_per_type=args.val_batches,
                    synthetic_validation=diagnostic)
    checkpoint = dict(format_version=CHECKPOINT_VERSION, architecture=architecture, training=training,
                      model_state={k: v.detach().cpu() for k, v in model.state_dict().items()})
    
    temporary = checkpoint_path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    
    with (args.out / 'training_log.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    (args.out / 'training_config.json').write_text(json.dumps(dict(architecture=architecture, **training), indent=2) + '\n')
    print(json.dumps(diagnostic, indent=2), flush=True)
    print(f'Saved {checkpoint_path}', flush=True)
    return checkpoint_path

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('meta_icl_prior'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--queries', type=int, default=4)
    parser.add_argument('--budgets', type=int, nargs='+', default=[3, 5, 10, 15, 20, 25, 50, 75, 100])
    parser.add_argument('--latent-dim', type=int, default=8)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--val-batches', type=int, default=30)
    args = parser.parse_args()
    
    args.budgets = sorted(set(args.budgets))
    
    if any(not 3 <= n <= 100 for n in args.budgets) or args.seed < 0 or args.latent_dim < 2 or args.lr <= 0:
        parser.error('Budgets between 3 and 100, seed >=0, latent dimension >=2 and positive learning rate required.')
    if min(args.steps, args.batch_size, args.queries, args.hidden_dim, args.layers, args.heads,
           args.log_every, args.val_batches, args.threads) < 1 or args.hidden_dim % args.heads:
        parser.error('Positive sizes and hidden dimension divisible by attention heads required.')
    return args

if __name__ == '__main__':
    train(parse_args())