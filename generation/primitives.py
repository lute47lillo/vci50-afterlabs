"""Visual scene primitives, procedural samplers, and a shared RGB renderer."""
from collections import Counter
from math import cos, sin, pi

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

SIZE   = 256
COLORS = {'red': (195, 53, 65), 'blue': (41, 98, 191), 'green': (38, 142, 92), 'yellow': (195, 145, 24), 'purple': (139, 67, 174)}
SHAPES = ('circle', 'square', 'triangle', 'pentagon', 'arrow')
FILLS  = ('solid', 'outline', 'stripes', 'dots')
SIZES  = (15, 24, 35)
ANGLES = (0, 90, 180, 270)

def pick(rng, values): return values[int(rng.integers(len(values)))]

def obj(rng, x, y, radius=12, **kwargs):
    result = dict(x=float(x), y=float(y), radius=float(radius), shape=pick(rng, SHAPES[:3]), color=pick(rng, tuple(COLORS)), angle=0, fill='solid')
    result.update(kwargs)
    return result

def attribute_scene(rng):
    size = int(rng.integers(3))
    return {'objects': [obj(rng, rng.integers(65, 192), rng.integers(65, 192), SIZES[size],
                            shape=pick(rng, SHAPES), angle=pick(rng, ANGLES),
                            fill=pick(rng, FILLS), marker=True)], 'size': size}

def object_scene(rng, logic=False):
    n = int(rng.integers(3 if logic else 1, 11))
    
    # Jittered grid prevents accidental occlusion without tying colour to position.
    slots   = rng.choice(16, n, replace=False)
    objects = []
    
    for slot in slots:
        x, y = 35 + (slot % 4) * 62, 35 + (slot // 4) * 62
        objects.append(obj(rng, x + rng.integers(-7, 8), y + rng.integers(-7, 8), rng.integers(8, 18), angle=pick(rng, ANGLES)))
    return {'objects': objects}

def spatial_scene(rng):
    
    # Relative configurations are sampled first; absolute positions vary independently.
    mode         = pick(rng, ('inside', 'partial', 'outside', 'outside'))
    rx, ry       = rng.integers(85, 172, 2)
    half, radius = int(rng.integers(33, 40)), int(rng.integers(10, 15))
    
    if mode == 'inside':
        dx, dy = rng.integers(-half + radius + 4, half - radius - 3, 2)
    
    elif mode == 'partial':
        dx = pick(rng, (-1, 1)) * (half + int(rng.integers(-radius + 4, radius - 3)))
        dy = int(rng.integers(-half + radius, half - radius + 1))
        if rng.random() < .5:
            dx, dy = dy, dx
    
    else:
        for _ in range(100):
            bx, by = rng.integers(23, 234, 2)
            dx, dy = bx - rx, by - ry
            if np.hypot(max(abs(dx) - half, 0), max(abs(dy) - half, 0)) > radius + 5: break
    
    bx, by = rx + dx, ry + dy
    objects = [obj(rng, rx, ry, half, shape='square', color='red', fill='outline'), 
               obj(rng, bx, by, radius, shape='circle', color='blue')]
    
    for color in ('green', 'yellow'):
        for _ in range(200):
            x, y = rng.integers(22, 234, 2)
            if all(np.hypot(x - o['x'], y - o['y']) > o['radius'] * 1.45 + 15 for o in objects):
                objects.append(obj(rng, x, y, 10, shape='square', color=color))
                break
        else:
            return spatial_scene(rng)
    return {'objects': objects, 'relation': mode}

def grid_symmetry(rng):
    # Match the number of dots across symmetry types, preventing a density shortcut.
    mode    = pick(rng, ('none', 'horizontal', 'vertical', 'both2', 'rotate2', 'rotate4_axes', 'rotate4_noaxes'))
    count   = pick(rng, (9, 13, 17))
    indices = np.arange(25).reshape(5, 5)
    
    transforms = [indices]
    if mode in ('horizontal', 'both2', 'rotate4_axes'):
        transforms.append(indices[::-1, :])
    
    if mode in ('vertical', 'both2', 'rotate4_axes'):
        transforms.append(indices[:, ::-1])
    
    if mode in ('both2', 'rotate2', 'rotate4_axes', 'rotate4_noaxes'):
        transforms.append(np.rot90(indices, 2))
    
    if mode.startswith('rotate4'):
        transforms.extend([np.rot90(indices), np.rot90(indices, 3)])
    
    remaining, orbits = set(range(25)), []
    while remaining:
        orbit = {min(remaining)}
        while True:
            expanded = orbit | {int(t.flat[i]) for t in transforms for i in orbit}
            if expanded == orbit:
                break
            orbit = expanded
        remaining -= orbit
        orbits.append(sorted(orbit))
    
    expected = {'none': (False,False,1), 'horizontal': (True,False,1),
                'vertical': (False,True,1), 'both2': (True,True,2),
                'rotate2': (False,False,2), 'rotate4_axes': (True,True,4),
                'rotate4_noaxes': (False,False,4)}[mode]
    
    for _ in range(5000):
        grid = np.zeros(25, dtype=bool)
        
        if mode == 'none':
            grid[rng.choice(25,count,replace=False)] = True
        else:
            selected = rng.random(len(orbits)) < count/25
            if sum(len(o) for o, yes in zip(orbits,selected) if yes) != count:
                continue
            for orbit, yes in zip(orbits, selected):
                if yes:
                    grid[orbit] = True
        
        grid = grid.reshape(5,5)
        h    = np.array_equal(grid,grid[::-1,:])
        v    = np.array_equal(grid,grid[:,::-1])
        
        rotation = 4 if np.array_equal(grid,np.rot90(grid)) else 2 if np.array_equal(grid,np.rot90(grid,2)) else 1
        if (h,v,rotation) == expected:
            return {'kind': 'symmetry', 'grid': grid, 'color': pick(rng, tuple(COLORS)),
                    'shift': rng.integers(-12,13,2), 'radius': int(rng.integers(8,15))}
    raise RuntimeError(f'Cannot construct symmetry {mode} with {count} dots')

def polygon_scene(rng):
    n      = int(rng.integers(5, 9))
    theta  = np.arange(n) * 2 * pi / n + rng.uniform(0, 2 * pi)
    radius = np.full(n, rng.integers(55, 81), dtype=float)
    
    if rng.random() < .5:
        radius[int(rng.integers(n))] *= rng.uniform(.25, .48)
    center = rng.integers(100, 157, 2)
    points = np.column_stack((np.cos(theta), np.sin(theta))) * radius[:, None] + center
    return {'kind': 'polygon', 'points': points, 'color': pick(rng, tuple(COLORS))}

def line_scene(rng):
    n    = int(rng.integers(4, 6))
    gaps = np.full(n - 1, rng.uniform(27, 38))
    
    if rng.random() < .5:
        gaps[int(rng.integers(n - 1))] *= 1.65
        gaps[int(np.argmin(gaps))] *= .65
    
    t  = np.r_[0, np.cumsum(gaps)]
    t -= t.mean()
    
    theta     = rng.uniform(0, pi)
    direction = np.array([cos(theta), sin(theta)])
    points    = t[:, None] * direction + rng.integers(113, 144, 2)
    
    if rng.random() < .5:
        points[int(rng.integers(1, n - 1))] += rng.uniform(17, 26) * np.array([-direction[1], direction[0]])
    return {'kind': 'line', 'points': points, 'color': pick(rng, tuple(COLORS))}

def geometry_scene(rng): return pick(rng, (grid_symmetry, polygon_scene, line_scene))(rng)

def texture_scene(rng):
    kind = pick(rng, ('pattern', 'pattern', 'density', 'noise'))
    
    if kind == 'noise':
        sigma = pick(rng, (0, 2, 8))
        return {'kind': kind, 'sigma': sigma, 'noise_seed': int(rng.integers(2**32))}
    
    if kind == 'density':
        density = int(rng.integers(3))
        return {'kind': kind, 'density': density, 'coverage': rng.uniform(*[(.09, .16), (.30, .40), (.62, .75)][density]),
                'noise_seed': int(rng.integers(2**32)), 'color': pick(rng, tuple(COLORS))}
    
    return {'kind': kind, 'pattern': pick(rng, ('stripes', 'checker', 'dots', 'waves')),
            'frequency': int(rng.integers(3)), 'cycles': rng.uniform(1, 2),
            'angle': pick(rng, (0, 45, 90, 135)), 'phase': rng.uniform(0, 2*pi),
            'color': pick(rng, tuple(COLORS))}

def sequence_scene(rng):
    kind    = pick(rng, ('symbols', 'symbols', 'size', 'missing'))
    palette = rng.choice(tuple(COLORS), 4, replace=False).tolist()
    shift   = rng.integers(-6,7,2)
    radius  = int(rng.integers(8,13))
    n       = 8
    
    if kind == 'size':
        mode   = int(rng.integers(4))
        values = np.linspace(5, 12, n) + rng.uniform(-.2, .2, n)
        
        if mode == 1:
            values = values[::-1]
        elif mode == 2:
            values[:] = rng.uniform(7, 10)
        elif mode == 3:
            values = rng.permutation(values)
        return {'kind': kind, 'values': values, 'palette': palette, 'shift': shift, 'radius': radius}
    
    if kind == 'missing':
        p    = int(rng.integers(2, 5))
        base = rng.choice(4, p, replace=False)
        seq  = np.resize(base, n).tolist()
       
        missing = int(rng.integers(n))
        target  = seq[missing]
        seq[missing] = -1
        return {'kind': kind, 'seq': seq, 'target': int(target), 'palette': palette, 'shift': shift, 'radius': radius}
    
    mode = pick(rng, ('periodic', 'periodic', 'palindrome', 'shuffled_palindrome', 'alternate_negative', 'period4_binary', 'random'))
    if mode == 'periodic':
        p   = int(rng.integers(1, 5))
        seq = np.resize(rng.choice(4, p, replace=False), n).tolist()
    
    elif mode in ('palindrome', 'shuffled_palindrome'):
        half = rng.integers(0, 4, n//2).tolist()
        seq  = half + half[::-1]
        if mode == 'shuffled_palindrome':
            seq = rng.permutation(seq).tolist()
    
    elif mode == 'period4_binary':
        a,b = rng.choice(4,2,replace=False)
        seq = [a,a,b,b]*2
    
    elif mode == 'alternate_negative':
        seq = rng.permutation(np.repeat(rng.choice(4, 2, replace=False), 4)).tolist()
    
    else:
        seq = rng.integers(0, 4, n).tolist()
    
    return {'kind': kind, 'seq': seq, 'palette': palette, 'shift': shift, 'radius': radius}

def transform_scene(rng):
    kind = pick(rng, ('rotation', 'translation', 'scale', 'color', 'reflection'))
    options = {'rotation': (0, 90, 180, 270), 'translation': ('left', 'right', 'up', 'down'),
               'scale': ('smaller', 'same', 'larger'), 'color': ('same', 'cycle', 'invert'),
               'reflection': ('none', 'horizontal', 'vertical')}
    return {'kind': kind, 'value': pick(rng, options[kind]), 'angle': rng.uniform(0, 2*pi),
            'center': rng.integers(-7, 8, 2), 'radius': rng.uniform(22, 29),
            'color': pick(rng, tuple(COLORS)), 'variant': rng.uniform(.65, 1.15)}

def anomaly_scene(rng):
    kind                = pick(rng, ('shape', 'color', 'orientation', 'missing', 'displaced'))
    shape, color, angle = pick(rng, SHAPES[:3]), pick(rng, tuple(COLORS)), pick(rng, (0, 90))
   
    cells = [dict(shape=shape, color=color, angle=angle, dx=0, dy=0, missing=False) for _ in range(9)]
    idx   = int(rng.integers(9))
    
    if kind == 'shape' and rng.random() < .5:
        cells[idx]['shape'] = pick(rng, tuple(s for s in SHAPES[:3] if s != shape))
    
    if kind == 'color' and rng.random() < .5:
        cells[idx]['color'] = pick(rng, tuple(c for c in COLORS if c != color))
    
    if kind == 'orientation':
        for cell in cells:
            cell['shape'] = 'arrow'
        if rng.random() < .67:
            cells[idx]['angle'] = 90 - angle
    
    if kind == 'missing':
        for i in rng.choice(9, int(rng.integers(3)), replace=False):
            cells[i]['missing'] = True
    
    if kind == 'displaced':
        idx = pick(rng, (0, 2, 6, 8))
        cells[idx]['dx'] = pick(rng, (-16, 16))
        cells[idx]['dy'] = pick(rng, (-12, 12))
    return {'kind': kind, 'cells': cells, 'shift': rng.integers(-9, 10, 2)}

def graph_scene(rng):
    # All drawn intersections are actual nodes: edges are nearest-neighbour grid links.
    n      = 3
    coords = [(i % n, i // n) for i in range(n*n)]
    edges  = [(i, j) for i in range(n*n) for j in range(i+1, n*n)
              if sum(abs(a-b) for a,b in zip(coords[i], coords[j])) == 1]
    
    density = rng.uniform(.38, .95)
    edges   = [e for e in edges if rng.random() < density]
    points  = np.array(coords) * 77 + 51 + rng.integers(-12, 13, (9, 2))
   
    endpoints = rng.choice(9, 2, replace=False).tolist()
    return {'kind': 'graph', 'points': points, 'edges': edges, 'endpoints': endpoints}

def topology_scene(rng):
    kind = pick(rng, ('graph', 'graph', 'graph', 'path', 'holes'))
    if kind == 'graph':
        return graph_scene(rng)
    if kind == 'holes':
        n = int(rng.integers(4))
        return {'kind': kind, 'holes': rng.choice(4, n, replace=False).tolist(),
                'color': pick(rng, tuple(COLORS)), 'shift': rng.integers(-9, 10, 2)}
    
    theta  = np.arange(6)*2*pi/6 + rng.uniform(0, 2*pi)
    radius = rng.uniform(48, 85, 6)
    points = np.column_stack((np.cos(theta), np.sin(theta))) * radius[:, None] + rng.integers(110, 147, 2)
    return {'kind': kind, 'points': points, 'closed': bool(rng.integers(2)), 'color': pick(rng, tuple(COLORS))}

SAMPLERS = {'recognition': attribute_scene, 'numerical': object_scene, 'spatial': spatial_scene,
            'geometry': geometry_scene, 'texture': texture_scene, 'logic': lambda rng: object_scene(rng, True),
            'sequence': sequence_scene, 'transformation': transform_scene, 'anomaly': anomaly_scene, 'topology': topology_scene}

def polygon_points(shape, r, angle):
    if shape == 'square':
        points = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * r
    elif shape == 'arrow':
        points = np.array([[-.9,-.35], [.05,-.35], [.05,-.8], [1,0], [.05,.8], [.05,.35], [-.9,.35]]) * r
    else:
        n = {'triangle': 3, 'pentagon': 5}[shape]
        t = np.arange(n)*2*pi/n - pi/2
        points = np.column_stack((np.cos(t), np.sin(t))) * r
    
    t = angle*pi/180
    return points @ np.array([[cos(t), sin(t)], [-sin(t), cos(t)]])

def draw_object(image, o, bg):
    x, y, r = o['x'], o['y'], o['radius']
    color   = COLORS[o['color']]
    mask    = Image.new('L', image.size)
    draw    = ImageDraw.Draw(mask)
    
    if o['shape'] == 'circle':
        draw.ellipse((x-r, y-r, x+r, y+r), fill=255)
    else:
        points = polygon_points(o['shape'], r, o['angle']) + [x, y]
        draw.polygon([tuple(p) for p in points], fill=255)
    
    if o['fill'] == 'outline':
        from PIL import ImageFilter
        mask = Image.fromarray(np.asarray(mask) - np.asarray(mask.filter(ImageFilter.MinFilter(5))))
    elif o['fill'] in ('stripes', 'dots'):
        yy, xx  = np.indices((SIZE, SIZE))
        pattern = (xx % 8 < 4) if o['fill'] == 'stripes' else ((xx % 9 - 4)**2 + (yy % 9 - 4)**2 < 7)
        mask    = Image.fromarray(np.where(pattern, np.asarray(mask), 0).astype('uint8'))
    
    image.paste(color, (0, 0, SIZE, SIZE), mask)
    if o.get('marker'):
        t = o['angle']*pi/180
        mx, my = x + .56*r*cos(t), y + .56*r*sin(t)
        ImageDraw.Draw(image).ellipse((mx-3, my-3, mx+3, my+3), fill=(20, 20, 20), outline=(255,255,255))

def render(scene, family, rng):
    # Background is drawn after the class is chosen, independently of the rule.
    bg    = tuple(int(v) for v in rng.integers(224, 251, 3))
    image = Image.new('RGB', (SIZE, SIZE), bg)
    draw  = ImageDraw.Draw(image)
    kind  = scene.get('kind')
    
    if 'objects' in scene:
        for o in scene['objects']:
            draw_object(image, o, bg)
    
    elif family == 'geometry':
        color = COLORS[scene['color']]
        
        if kind == 'symmetry':
            for i, j in np.argwhere(scene['grid']):
                x, y = 48 + j*40 + scene['shift'][0], 48 + i*40 + scene['shift'][1]
                r    = scene['radius']
                draw.ellipse((x-r,y-r,x+r,y+r), fill=color)
        elif kind == 'polygon':
            draw.polygon([tuple(p) for p in scene['points']], fill=color)
        else:
            for x, y in scene['points']: draw.ellipse((x-7,y-7,x+7,y+7), fill=color)
    
    elif family == 'texture':
        return render_texture(scene, bg)
    
    elif family == 'sequence':
        
        for i in range(8):
            x, y = 23 + i*30 + scene['shift'][0], 106 + scene['shift'][1]
            if kind == 'size':
                r = scene['values'][i]
                draw.ellipse((x-r,y-r,x+r,y+r), fill=COLORS[scene['palette'][0]])
            else:
                value = scene['seq'][i]
                r = scene['radius']
                if value == -1:
                    draw.rectangle((x-r,y-r,x+r,y+r), outline=(85,85,85), width=1)
                else:
                    draw.ellipse((x-r,y-r,x+r,y+r), fill=COLORS[scene['palette'][value]])
        
        if kind == 'missing':
            for i, color in enumerate(scene['palette']):
                x = 68 + i*40
                draw.ellipse((x-9,177,x+9,195), fill=COLORS[color])
    
    elif family == 'transformation':
        render_transform(draw, scene)
    
    elif family == 'anomaly':
        for i, cell in enumerate(scene['cells']):
            if not cell['missing']:
                x = 59 + (i%3)*69 + scene['shift'][0] + cell['dx']
                y = 59 + (i//3)*69 + scene['shift'][1] + cell['dy']
                draw_object(image, obj(rng, x, y, 15, shape=cell['shape'], color=cell['color'], angle=cell['angle']), bg)
    
    elif family == 'topology':
        
        if kind == 'graph':
            points = scene['points']
            for a, b in scene['edges']:
                draw.line([tuple(points[a]), tuple(points[b])], fill=(55,75,95), width=4)
            for i, (x, y) in enumerate(points):
                color = (195,53,65) if i == scene['endpoints'][0] else (38,142,92) if i == scene['endpoints'][1] else (55,75,95)
                draw.ellipse((x-7,y-7,x+7,y+7), fill=color)
        elif kind == 'path':
            points = [tuple(p) for p in scene['points']]
            draw.line(points + ([points[0]] if scene['closed'] else []), fill=COLORS[scene['color']], width=6, joint='curve')
        else:
            dx, dy = scene['shift']
            draw.rounded_rectangle((40+dx,40+dy,216+dx,216+dy), radius=20, fill=COLORS[scene['color']])
            for i in scene['holes']:
                x,y = 90+i%2*76+dx,90+i//2*76+dy
                draw.ellipse((x-18,y-18,x+18,y+18), fill=bg)
    return image

def render_texture(scene, bg):
    yy, xx = np.indices((SIZE, SIZE))
    kind   = scene['kind']
    
    if kind == 'noise':
        noise = np.random.default_rng(scene['noise_seed']).normal(size=(SIZE,SIZE))
        noise = gaussian_filter(noise, scene['sigma'])
        gray  = np.clip(128 + 36*noise/max(noise.std(), 1e-8), 0, 255).astype('uint8')
        return Image.fromarray(np.repeat(gray[...,None], 3, axis=2))
    
    if kind == 'density':
        noise = np.random.default_rng(scene['noise_seed']).random((16,16))
        mask  = np.repeat(np.repeat(noise < scene['coverage'],16,0),16,1)
    
    else:
        theta  = scene['angle']*pi/180
        cycles = (3, 8, 19)[scene['frequency']] + scene['cycles']
        
        u = (xx*cos(theta)+yy*sin(theta))*cycles*2*pi/SIZE + scene['phase']
        v = (-xx*sin(theta)+yy*cos(theta))*cycles*2*pi/SIZE + scene['phase']
        
        pattern = scene['pattern']
        mask    = {'stripes': np.sin(u)>0, 'checker': np.sin(u)*np.sin(v)>0,
                   'dots': np.cos(u)+np.cos(v)>1.0, 'waves': np.sin(u+.8*np.sin(v*.5))>0}[pattern]
    
    pixels = np.where(mask[...,None], np.array(COLORS[scene['color']]), np.array(bg)).astype('uint8')
    return Image.fromarray(pixels)

def render_transform(draw, s):
    draw.line((128,22,128,234), fill=(170,170,170), width=1)
    
    # An asymmetric, chiral polygon makes rotation and reflection distinguishable.
    points       = np.array([[-.9,-.65], [.7,-.65], [.7,-.15], [.22,-.15], [.22,.85], [-.36,.55], [-.9,.2]])
    points[2,0] *= s['variant']
   
    a      = s['angle']
    points = points @ np.array([[cos(a),sin(a)],[-sin(a),cos(a)]]) * s['radius']
    c      = np.array([64,128]) + s['center']
    color  = COLORS[s['color']]
    
    draw.polygon([tuple(p) for p in points+c], fill=color)
    kind, value = s['kind'], s['value']
    shift       = np.array([128,0])
    
    if kind == 'rotation':
        a      = value*pi/180
        points = points @ np.array([[cos(a),sin(a)],[-sin(a),cos(a)]])
    
    elif kind == 'translation':
        shift += np.array({'left':(-21,0),'right':(21,0),'up':(0,-21),'down':(0,21)}[value])
    
    elif kind == 'scale':
        points *= {'smaller':.62,'same':1,'larger':1.45}[value]
    
    elif kind == 'color':
        if value == 'cycle':
            color = (color[2],color[0],color[1])
        elif value == 'invert':
            color = tuple(255-v for v in color)
    
    elif kind == 'reflection':
        points *= {'none':(1,1),'horizontal':(-1,1),'vertical':(1,-1)}[value]
    
    draw.polygon([tuple(p) for p in points+c+shift], fill=color)