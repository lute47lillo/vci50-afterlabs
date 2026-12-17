"""Generate and validate VCI-50; keep labels and rules separate from learners."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vci50.generation.primitives import COLORS, SHAPES, SAMPLERS, object_scene, render
from vci50.generation.rules import select_rules

CLASS_NAMES   = ('dax', 'wug', 'zup', 'kiv', 'mep', 'fep', 'tav', 'bim', 'nox', 'lud')
SUPPORT_SIZES = (3, 5, 10, 15, 20, 25, 50, 75, 100)

def json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value))

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=json_value)+'\n')

def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def class_schedule(n, classes, rng):
    """Almost-balanced counts; every class occurs and filenames are shuffled."""
    labels = np.tile(rng.permutation(classes), int(np.ceil(n/classes)))[:n]
    return rng.permutation(labels).tolist()

def logic_scene(rule, target, occurrence, rng):
    # Cover truth-table rows for each class; object count is independent of label.
    a, b = rule.predicates
    valid = []
    
    for bits in product((False, True), repeat=2):
        probe = {'objects': [dict(color=c, shape=s) for (c,s), bit in zip((a,b),bits) if bit]}
        if rule.label(probe) == target:
            valid.append(bits)
    bits  = valid[occurrence % len(valid)]
    scene = object_scene(rng, logic=True)
    objects = scene['objects']
    allowed = [(c,s) for c in COLORS for s in SHAPES[:3] if (c,s) not in (a,b)]
    
    for o in objects:
        if (o['color'],o['shape']) in (a,b):
            o['color'],o['shape'] = allowed[int(rng.integers(len(allowed)))]
    
    slots = iter(rng.permutation(len(objects)))
    for (c,s), bit in zip((a,b),bits):
        if bit:
            o = objects[next(slots)]
            o['color'],o['shape'] = c,s
    return scene

def sample_scene(rule, target, occurrence, rng):
    if rule.predicates:
        scene = logic_scene(rule,target,occurrence,rng)
        assert rule.label(scene) == target
        return scene
    
    for _ in range(12000):
        scene = SAMPLERS[rule.family](rng)
        if rule.label(scene) == target:
            return scene
    
    raise RuntimeError(f'Could not sample {rule.name}, class {target}')

def content_hash(image):
    """Ignore a dominant flat background, then hash reduced quantized RGB."""
    pixels = np.array(image)
    mask   = np.all(pixels == pixels[0,0], axis=2)
    
    if mask.mean() > .35:
        pixels[mask] = 255
    
    small = np.asarray(Image.fromarray(pixels).resize((64,64), Image.Resampling.BOX))
    return hashlib.sha256((small//8).tobytes()).hexdigest()

def make_task(root, task_id, rule, n_support, seed, global_hashes):
    rng    = np.random.default_rng(seed)
    names  = list(rng.permutation(CLASS_NAMES)[:len(rule.classes)])
    public = root/'tasks'/task_id
   
    support, scoring, private = [], [], []
    seen_content = set()
    retries = 0
    
    for split, n in [('support',n_support),('query',10)]:
        (public/split).mkdir(parents=True, exist_ok=True)
        split_rng  = np.random.default_rng(np.random.SeedSequence([seed, 1 if split=='support' else 2]))
        schedule   = class_schedule(n,len(names),split_rng)
        occurrence = Counter()
        
        for i, label in enumerate(schedule):
            for _ in range(1000):
                scene       = sample_scene(rule,label,occurrence[label],split_rng)
                render_seed = int(split_rng.integers(2**32))
                image       = render(scene,rule.family,np.random.default_rng(render_seed))
                digest      = hashlib.sha256(image.tobytes()).hexdigest()
                fingerprint = content_hash(image)
                
                if digest not in global_hashes and fingerprint not in seen_content:
                    break
                retries += 1
            else:
                raise RuntimeError(f'Duplicate generation failure: {task_id}/{split}')
            
            assert rule.label(scene)==label and image.size==(256,256) and image.mode=='RGB'
            
            global_hashes.add(digest)
            seen_content.add(fingerprint)
            occurrence[label] += 1
            path               = f'{split}/{i:03d}.png'
            image.save(public/path)
            row = dict(task_id=task_id,image=path,label=names[label])
            
            (support if split=='support' else scoring).append(row)
            private.append(dict(**row, class_index=label, render_seed=render_seed, scene=scene, pixel_sha256=digest, content_sha256=fingerprint))
    
    save_csv(public/'support.csv',support)
    save_json(root/'design'/'scenes'/f'{task_id}.json',private)
   
    meta   = dict(task_id=task_id, classes=sorted(names), n_support=n_support, n_query=10)
    design = dict(**meta, family=rule.family, name=rule.name, program=rule.program, complexity=rule.complexity,
                  class_meanings=dict(zip(names,rule.classes)), support_counts=dict(Counter(r['label'] for r in support)),
                  query_counts=dict(Counter(r['label'] for r in scoring)), duplicate_retries=retries)
    return meta, design, scoring

def validate(root, rules, design):
    """Re-evaluate saved scenes and re-render pixels; check class quotas and leakage."""
    global_hashes = set()
    n_images      = 0
    
    for rule, task in zip(rules,design):
        tid     = task['task_id']
        assert 3 <= task['n_support'] <= 100
        assert len(task['classes']) <= task['n_support']
        
        records = json.loads((root/'design'/'scenes'/f'{tid}.json').read_text())
        fingerprints = set()
        
        for r in records:
            scene = r['scene']
            for key in ('grid','points','values','center','shift'):
                if key in scene:
                    scene[key] = np.asarray(scene[key])
            label = rule.label(scene)
            
            assert label == r['class_index']
            assert task['class_meanings'][r['label']] == rule.classes[label]
            
            with Image.open(root/'tasks'/tid/r['image']) as image:
                assert image.size==(256,256) and image.mode=='RGB'
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                assert digest==r['pixel_sha256'] and digest not in global_hashes
                assert content_hash(image)==r['content_sha256'] and r['content_sha256'] not in fingerprints
                regenerated = render(scene,rule.family,np.random.default_rng(r['render_seed']))
                assert regenerated.tobytes()==image.tobytes(), (tid,r['image'])
            
            global_hashes.add(digest)
            fingerprints.add(r['content_sha256'])
            n_images += 1
        
        for split,n in [('support',task['n_support']),('query',10)]:
            counts = Counter(r['label'] for r in records if r['image'].startswith(split+'/'))
            assert sum(counts.values())==n and set(counts)==set(task['classes'])
            assert max(counts.values())-min(counts.values())<=1
    
    return dict(tasks=len(design), images=n_images, support_images=n_images-10*len(design),query_images=10*len(design),
                exact_duplicate_images=0, repeated_reduced_content_within_task=0, label_and_rerender_checks='passed',
                support_and_query_class_balance='passed')

def contact_sheets(root, design):
    """One example per class, from support data only, for manual inspection."""
    out = root/'design'/'contact_sheets'
    out.mkdir(parents=True, exist_ok=True)
    
    for family in dict.fromkeys(t['family'] for t in design):
        tasks = [t for t in design if t['family']==family]
        sheet = Image.new('RGB',(1160,5*145),(255,255,255))
        draw  = ImageDraw.Draw(sheet)
        
        for i, task in enumerate(tasks):
            tid = task['task_id']
            draw.text((10,i*145+5),f"{tid}: {task['name']}",fill=(20,20,20))
            with (root/'tasks'/tid/'support.csv').open() as f:
                rows = list(csv.DictReader(f))
            
            for j,label in enumerate(task['classes']):
                row = next(r for r in rows if r['label']==label)
                
                with Image.open(root/'tasks'/tid/row['image']) as image:
                    sheet.paste(image.resize((108,108)),(10+j*114,i*145+22))
                draw.text((10+j*114,i*145+130),label,fill=(20,20,20))
        
        sheet.save(out/f'{family}.png')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('data'))
    parser.add_argument('--seed',type=int,default=2026)
    args = parser.parse_args()
    
    root = args.out
    if (root/'tasks').exists():
        raise SystemExit(f'{root}/tasks already exists; choose a fresh --out directory.')
    
    rules, audit, n_candidates = select_rules(args.seed)
    public, design, scoring = [],[],[]
    hashes = set()
    
    for i,rule in enumerate(rules):
        # Ensure every class has at least one labelled example.
        n = SUPPORT_SIZES[(i % 5 + i // 5) % len(SUPPORT_SIZES)]
        n = next(size for size in SUPPORT_SIZES if size >= max(n, len(rule.classes)))
        task_id            = f'T{i+1:02d}'
        meta, task, labels = make_task(root,task_id,rule,n,args.seed*1000+i,hashes)
        
        public.append(meta)
        design.append(task)
        scoring.extend(labels)
        print(f'{task_id}: {rule.name} ({n} support, 10 query)',flush=True)
    
    save_json(root/'tasks.json',public)
    save_json(root/'design'/'tasks.json',design)
    save_json(root/'design'/'selection_audit.json',audit)
    save_csv(root/'scoring'/'labels.csv',scoring)
    
    results = validate(root,rules,design)
    results.update(seed=args.seed,candidate_count=n_candidates)
    
    save_json(root/'design'/'validation.json',results)
    contact_sheets(root,design)
    print(results,flush=True)

if __name__ == '__main__':
    main()