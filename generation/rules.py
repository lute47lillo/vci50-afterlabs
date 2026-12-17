"""Typed-by-construction rule templates and stratified candidate selection."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from vci50.generation.primitives import ANGLES, COLORS, FILLS, SHAPES, SAMPLERS

@dataclass(frozen=True)
class Rule:
    family:     str
    group:      str
    name:       str
    program:    str
    classes:    tuple
    evaluate:   object
    complexity: int
    predicates: tuple = ()

    def label(self, scene):
        value = self.evaluate(scene)
        return self.classes.index(value) if value in self.classes else -1

def filtered(scene, **attributes):
    return [o for o in scene['objects'] if all(o[k] == v for k, v in attributes.items())]

def count(scene, **attributes):
    return len(filtered(scene, **attributes))

def compare(a, b):
    return int(np.sign(a-b))

def majority(scene, attribute):
    counts = Counter(o[attribute] for o in scene['objects']).most_common()
    return counts[0][0] if len(counts) == 1 or counts[0][1] > counts[1][1] else None

def by_kind(kind, fn):
    return lambda s: fn(s) if s.get('kind') == kind else None

def spatial_delta(scene, axis):
    a, b  = scene['objects'][1], scene['objects'][0]
    delta = a[axis] - b[axis]
    return int(np.sign(delta)) if abs(delta) >= 12 else None

def nearest(scene, anchor):
    objects   = scene['objects']
    o         = objects[anchor]
    distances = sorted((np.hypot(o['x']-p['x'], o['y']-p['y']), p['color']) for i,p in enumerate(objects) if i != anchor)
    return distances[0][1] if distances[1][0]-distances[0][0] >= 12 else None

def reflection(grid):
    return (bool(np.array_equal(grid, grid[::-1,:])), bool(np.array_equal(grid, grid[:,::-1])))

def rotation(grid):
    return 4 if np.array_equal(grid, np.rot90(grid)) else 2 if np.array_equal(grid, np.rot90(grid, 2)) else 1

def convex(points):
    edges = np.roll(points, -1, axis=0) - points
    nxt   = np.roll(edges, -1, axis=0)
    cross = edges[:,0]*nxt[:,1] - edges[:,1]*nxt[:,0]
    return bool(np.all(cross > 0) or np.all(cross < 0))

def collinear(points):
    _, singular, _ = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)
    return bool(singular[-1] < 2)

def regular_spacing(points):
    if not collinear(points):
        return None
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return bool(np.ptp(gaps) < 3)

def period(seq):
    return next((p for p in range(1, 5) if all(seq[i] == seq[i%p] for i in range(len(seq)))), None)

def alternates(seq):
    if sorted(Counter(seq).values()) != [4,4]:
        return None
    return period(seq) == 2

def palindrome(seq):
    # Match marginal symbol-count parity to reduce an easy non-order shortcut.
    if any(n % 2 for n in Counter(seq).values()):
        return None
    return seq == seq[::-1]

def progression(values):
    delta = np.diff(values)
    return 'constant' if np.max(np.abs(delta)) < .1 else 'increasing' if np.all(delta > .3) else 'decreasing' if np.all(delta < -.3) else 'irregular'

def missing_symbol(seq):
    index     = seq.index(-1)
    plausible = [v for v in range(4) if period(seq[:index]+[v]+seq[index+1:]) is not None]
    return plausible[0] if len(plausible) == 1 else None

def components(scene):
    groups = [{i} for i in range(len(scene['points']))]
    for a,b in scene['edges']:
        left  = next(g for g in groups if a in g)
        right = next(g for g in groups if b in g)
        if left is not right:
            groups.remove(right)
            left.update(right)
    return groups

def density_class(scene):
    # Derive from the realized mask, not just its sampling parameter.
    realized = np.mean(np.random.default_rng(scene['noise_seed']).random((16,16)) < scene['coverage'])
    return int(np.digitize(realized, [.23,.52]))

def candidate_rules():
    """Enumerate parameterized templates, rather than a list of 50 fixed tasks."""
    rules = []
    def add(family, group, name, program, classes, fn, complexity=1, predicates=()):
        rules.append(Rule(family, group, name, program, tuple(classes), fn, complexity, predicates))

    f = 'recognition'
    for attr, values in [('shape', SHAPES), ('color', tuple(COLORS)), ('size', (0,1,2)), ('angle', ANGLES), ('fill', FILLS)]:
        query = (lambda s: s['size']) if attr == 'size' else (lambda s, a=attr: s['objects'][0][a])
        add(f, attr, f'{attr} identity', f'QUERY({attr})', values, query)
        
        # Binary alternatives retain the same capability, not necessarily the same partition.
        for value in values:
            add(f, attr, f'{attr} is {value}', f'EQUAL(QUERY({attr}), {value})', (False,True), lambda s,q=query,v=value:q(s)==v, 2)

    f = 'numerical'
    add(f, 'total', 'total object count (1–5)', 'COUNT(objects)', range(1,6), lambda s:len(s['objects']))
    
    for attr in ('shape','color'):
        for value in (SHAPES[:3] if attr == 'shape' else COLORS):
            add(f,'filtered',f'count {value} objects',f'COUNT(FILTER({attr}={value}))',range(5),lambda s,a=attr,v=value:count(s,**{a:v}),2)
    
    for divisor in (2,3):
        add(f,'parity',f'object count modulo {divisor}',f'MOD(COUNT(objects), {divisor})',range(divisor),lambda s,d=divisor:len(s['objects'])%d,2)
    
    for attr, vals in [('shape', SHAPES[:3]), ('color',tuple(COLORS))]:
        add(f,'majority',f'most frequent {attr}',f'MAJORITY({attr})',vals,lambda s,a=attr:majority(s,a),2)
        for a,b in combinations(vals,2):
            add(f,'comparison',f'compare {a} and {b} counts',f'COMPARE(COUNT(FILTER({a})), COUNT(FILTER({b})))',(-1,0,1),lambda s,k=attr,a=a,b=b:compare(count(s,**{k:a}),count(s,**{k:b})),5)

    f = 'spatial'
    for axis, group in [('x','horizontal'),('y','vertical')]:
        add(f,group,f'blue circle relative to red square ({axis})',f'SIGN(DELTA({axis}, blue, red))',(-1,1),lambda s,a=axis:spatial_delta(s,a),2)
    add(f,'containment','circle fully contained by red square','INSIDE(blue, red)',(False,True),lambda s:s['relation']=='inside')
    add(f,'intersection','circle-square intersection type','INTERSECTION_TYPE(blue, red)',('inside','partial','outside'),lambda s:s['relation'])
    
    for anchor in (0,1,2,3):
        colors = ('red','blue','green','yellow')
        add(f,'nearest',f'nearest object to {colors[anchor]}',f'ARGMIN(DISTANCE({colors[anchor]}, others))',tuple(c for i,c in enumerate(colors) if i!=anchor),lambda s,a=anchor:nearest(s,a),2)

    f = 'geometry'
    add(f,'reflection','reflection symmetry axes','SYMMETRY_AXES(grid)',((False,False),(True,False),(False,True),(True,True)),by_kind('symmetry',lambda s:reflection(s['grid'])))
    add(f,'rotation','rotational symmetry order','ROTATION_ORDER(grid)',(1,2,4),by_kind('symmetry',lambda s:rotation(s['grid'])))
    add(f,'convexity','polygon convexity','CONVEX(polygon)',(False,True),by_kind('polygon',lambda s:convex(s['points'])))
    add(f,'alignment','collinearity of point centers','COLLINEAR(points)',(False,True),by_kind('line',lambda s:collinear(s['points'])))
    add(f,'spacing','equal spacing along a line','UNIFORM(DISTANCES(points))',(False,True),by_kind('line',lambda s:regular_spacing(s['points'])),2)

    f = 'texture'
    add(f,'pattern','texture pattern identity','QUERY(pattern)',('stripes','checker','dots','waves'),by_kind('pattern',lambda s:s['pattern']))
    add(f,'frequency','spatial frequency band','BIN(FREQUENCY(texture))',(0,1,2),by_kind('pattern',lambda s:s['frequency']),2)
    add(f,'orientation','dominant stripe orientation','ORIENTATION(stripes)',(0,45,90,135),by_kind('pattern',lambda s:s['angle'] if s['pattern']=='stripes' else None))
    add(f,'density','foreground coverage band','BIN(COVERAGE(mask))',(0,1,2),by_kind('density',density_class),2)
    add(f,'correlation','noise spatial correlation scale','QUERY(noise_sigma)',(0,2,8),by_kind('noise',lambda s:s['sigma']))

    f = 'logic'
    predicates = [('red','circle'),('blue','square'),('green','triangle'),('yellow','circle'),('purple','square')]
    operators  = {'and':lambda p,q:p and q,'or':lambda p,q:p or q,'xor':lambda p,q:p!=q,
                  'implies':lambda p,q:not p or q,'combination':lambda p,q:2*int(p)+int(q)}
    for a,b in combinations(predicates,2):
        for group, op in operators.items():
            # Both predicates use independent object attribute queries.
            program = f'{group.upper()}(EXISTS(FILTER({a[0]} {a[1]})), EXISTS(FILTER({b[0]} {b[1]})))'
            add(f,group,f'{group}: {a[0]} {a[1]} / {b[0]} {b[1]}',program,range(4) if group=='combination' else (False,True),
                lambda s,a=a,b=b,op=op:op(bool(count(s,color=a[0],shape=a[1])),bool(count(s,color=b[0],shape=b[1]))),5,(a,b))

    f = 'sequence'
    add(f,'alternation','two-symbol alternation','EQUAL(PERIOD(sequence), 2)',(False,True),by_kind('symbols',lambda s:alternates(s['seq'])),2)
    add(f,'period','fundamental repetition period','PERIOD(sequence)',(1,2,3,4,0),by_kind('symbols',lambda s:period(s['seq']) or 0))
    add(f,'progression','size progression','PROGRESSION(sizes)',('increasing','decreasing','constant','irregular'),by_kind('size',lambda s:progression(s['values'])))
    add(f,'palindrome','palindrome detection','EQUAL(sequence, REVERSE(sequence))',(False,True),by_kind('symbols',lambda s:palindrome(s['seq'])),2)
    add(f,'missing','missing periodic symbol (legend position)','COMPLETE_PERIOD(sequence)',range(4),by_kind('missing',lambda s:missing_symbol(s['seq'])),2)

    f = 'transformation'
    for kind, values in [('rotation',ANGLES),('translation',('left','right','up','down')),('scale',('smaller','same','larger')),
                         ('color',('same','cycle','invert')),('reflection',('none','horizontal','vertical'))]:
        add(f,kind,f'{kind} between panels',f'COMPARE_TRANSFORM({kind}, before, after)',values,by_kind(kind,lambda s:s['value']),2)

    f = 'anomaly'
    for attr in ('shape','color'):
        add(f,attr,f'{attr} inconsistency',f'GREATER(COUNT_UNIQUE({attr}), 1)',(False,True),by_kind(attr,lambda s,a=attr:len({o[a] for o in s['cells']})>1),2)
    add(f,'orientation','orientation outlier direction','OUTLIER(orientation)',('none',0,90),by_kind('orientation',lambda s:Counter(o['angle'] for o in s['cells']).most_common()[-1][0] if len({o['angle'] for o in s['cells']})>1 else 'none'))
    add(f,'missing','number of missing grid elements','COUNT(FILTER(missing))',range(3),by_kind('missing',lambda s:sum(o['missing'] for o in s['cells'])),2)
    add(f,'displaced','displaced element quadrant','QUADRANT(OUTLIER(position))',(0,2,6,8),by_kind('displaced',lambda s:next(i for i,o in enumerate(s['cells']) if o['dx'] or o['dy'])),2)

    f = 'topology'
    add(f,'reachability','marked endpoints connected','CONNECTED(red, green)',(False,True),by_kind('graph',lambda s:any(set(s['endpoints'])<=g for g in components(s))))
    add(f,'components','number of graph components','COUNT(COMPONENTS(graph))',range(1,5),by_kind('graph',lambda s:len(components(s))),2)
    add(f,'closure','path closure','CLOSED(path)',(False,True),by_kind('path',lambda s:s['closed']))
    add(f,'holes','number of enclosed holes','COUNT(HOLES(mask))',range(4),by_kind('holes',lambda s:len(s['holes'])),2)
    add(f,'degree','maximum graph node degree','MAX(DEGREE(nodes))',(2,3,4),by_kind('graph',lambda s:max(Counter(v for e in s['edges'] for v in e).values(),default=0)),2)
    return rules

def select_rules(seed=2026, reference_size=2400):
    """Choose one attainable rule per capability group with a seeded RNG."""
    rng        = np.random.default_rng(seed)
    candidates = candidate_rules()
    selected, audit = [], []
    
    for family, sampler in SAMPLERS.items():
        bank         = [sampler(rng) for _ in range(reference_size)]
        family_rules = [r for r in candidates if r.family == family]
        
        for group in dict.fromkeys(r.group for r in family_rules):
            pool = [r for r in family_rules if r.group == group]
            
            # Keep full attribute recognition tasks rather than binary variants.
            if family == 'recognition':
                pool = [r for r in pool if 'identity' in r.name]
            for index in rng.permutation(len(pool)):
                rule   = pool[index]
                labels = np.array([rule.label(scene) for scene in bank])
                counts = np.bincount(labels[labels >= 0], minlength=len(rule.classes))
                if 2 <= len(rule.classes) <= 10 and counts.min() > 0:
                    selected.append(rule)
                    audit.append(dict(family=family, group=group, selected=rule.name,
                                      candidates=len(pool), reference_counts=counts.tolist()))
                    break
            else:
                raise RuntimeError(f'No attainable rule: {family}/{group}')
    assert len(selected) == 50
    assert len({r.program for r in selected}) == 50
    return selected, audit, len(candidates)