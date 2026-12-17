"""Additional benchmark diagnostics, separate from learner training."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))

def features(path):
    """Return background colour and a coarse background-normalized image."""
    with Image.open(path) as image:
        pixels = np.array(image)
        bg     = pixels[0,0].copy()
        mask   = np.all(pixels == bg,axis=2)
        
        if mask.mean()>.35:
            pixels[mask] = 255
        small = np.asarray(Image.fromarray(pixels).resize((32,32),Image.Resampling.BOX),dtype=np.float32)/255
    return bg.astype(float)/255, small

def main():
    parser  = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    args    = parser.parse_args()
    
    root    = args.data
    tasks   = json.loads((root/'design'/'tasks.json').read_text())
    scoring = read_csv(root/'scoring'/'labels.csv')
    results = []
    
    for task in tasks:
        tid     = task['task_id']
        folder  = root/'tasks'/tid
        support = read_csv(folder/'support.csv')
        query   = [r for r in scoring if r['task_id']==tid]
        
        records  = json.loads((root/'design'/'scenes'/f'{tid}.json').read_text())
        expected = {(r['image'],r['label']) for r in records}
        assert expected=={(r['image'],r['label']) for r in support+query}
        assert {r['image'] for r in query}=={f'query/{p.name}' for p in (folder/'query').glob('*.png')}
        
        sb, sx = zip(*(features(folder/r['image']) for r in support))
        qb, qx = zip(*(features(folder/r['image']) for r in query))
        sx, qx, sb, qb = map(np.array,(sx,qx,sb,qb))
        
        # A single-corner-pixel probe checks for easy colour cues on all tasks.
        y         = np.array([r['label'] for r in support])
        centroids = np.stack([sb[y == c].mean(0) for c in task['classes']])
        pred      = [task['classes'][i] for i in np.argmin(((qb[:, None]-centroids)**2).sum(2), axis=1)]
        acc       = float(np.mean([p == r['label'] for p,r in zip(pred,query)]))
        
        # Heuristic distance over the foreground union; low values merit visual review.
        nearest = []
        for image in qx:
            union = (np.min(sx,axis=-1)<.95) | (np.min(image,axis=-1)<.95)
            delta = np.abs(sx-image).mean(-1)
            distances = (delta*union).sum((1,2))/np.maximum(union.sum((1,2)),1)
            nearest.append(float(distances.min()))
        results.append(dict(task_id=tid, family=task['family'], corner_accuracy=acc,
                            uniform_chance=1/len(task['classes']), min_content_distance=min(nearest),
                            query_near_duplicate_flags=sum(v<.025 for v in nearest)))
    corner = results
    report = dict(manifest_consistency='passed', corner_probe_tasks=len(corner),
                  corner_probe_accuracy=float(np.mean([r['corner_accuracy'] for r in corner])),
                  corner_probe_chance=float(np.mean([r['uniform_chance'] for r in corner])),
                  near_duplicate_threshold=.025,
                  query_images_flagged=sum(r['query_near_duplicate_flags'] for r in results),
                  per_task=results)
    
    (root/'design'/'additional_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='per_task'})

if __name__ == '__main__':
    main()