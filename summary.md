# VCI-50: Compositional Visual Concept Induction

VCI-50 evaluates how efficiently different learning systems acquire new visual concepts from limited labelled experience. 
Each task provides labelled images, and the learner must classify previously unseen images from that same task. 
Few-shot learning describes the low-data setting; sample efficiency measures how much labelled data a learner needs to achieve good generalization. 

Inspired by earlier work on learning unfamiliar visual categories from a few examples (Omniglot and OmnImage), composing concepts from simpler building blocks (CURI), and discovering visual relationships and rules (ARC). 
All images and task implementations are original to this assessment.

## Dataset and generation

Seed 2026: 140 candidate rule instances; 50 selected tasks, 10 families, five capability groups each. 2,832 support images and 500 held-out query images; all 256 × 256 RGB. Each task has 2–5 named classes, 3–100 support images and exactly ten query images.

Support-pool sizes rotate across the families (3, 5, 10, 15, 20, 25, 50, 75, 100).

A scene sampler creates structured metadata; a rule maps the scene to a discrete class; the shared renderer produces an RGB image. 
Class-conditioned rejection sampling (or conditional construction for logic) gives approximately balanced classes. 
Opaque names are randomly assigned per task. The learner receives neither the rule nor metadata.

## Compositional vocabulary

| Layer | Primitives |
|---|---|
| Visual                  | Shapes: circle, square, triangle, pentagon, arrow; five colours; three size bands; positions; four orientations; solid/outline/stripes/dots; grids, polygons, lines, paths, graph nodes and edges, paired states, noise fields |
| Relationships           | Relative position, containment, intersection, distance, reflection/rotation symmetry, convexity, collinearity, equal spacing, period, transform, consistency, connectivity, closure, node degree |
| Mathematical operations | COUNT, MOD, COMPARE, SIGN, GREATER, EQUAL, ARGMIN, MAX, BIN, MAJORITY, COUNT_UNIQUE |
| Logical operations      | EXISTS, AND, OR, XOR, IMPLIES, COMBINATION |
| Program building blocks | QUERY, FILTER, COUNT, spatial/geometric predicates, sequence operations, transformation comparison, graph operations |

For example, `COMPARE(COUNT(FILTER(circle)), COUNT(FILTER(square)))` defines three classes: fewer circles, equal, more circles. A `FILTER` selects a subset of objects; `COUNT` returns its size; `COMPARE` maps the difference to a discrete sign.

## Final 50 tasks

| ID | Family | Task | Program | C | Support | Query | Complexity |
|---|---|---|---|---:|---:|---:|---:|
| T01 | recognition | shape identity | `QUERY(shape)` | 5 | 25 | 10 | 1 |
| T02 | recognition | color identity | `QUERY(color)` | 5 | 35 | 10 | 1 |
| T03 | recognition | size identity | `QUERY(size)` | 3 | 50 | 10 | 1 |
| T04 | recognition | angle identity | `QUERY(angle)` | 4 | 75 | 10 | 1 |
| T05 | recognition | fill identity | `QUERY(fill)` | 4 | 100 | 10 | 1 |
| T06 | numerical | total object count (1–5) | `COUNT(objects)` | 5 | 35 | 10 | 1 |
| T07 | numerical | count square objects | `COUNT(FILTER(shape=square))` | 5 | 50 | 10 | 2 |
| T08 | numerical | object count modulo 3 | `MOD(COUNT(objects), 3)` | 3 | 75 | 10 | 2 |
| T09 | numerical | most frequent shape | `MAJORITY(shape)` | 3 | 100 | 10 | 2 |
| T10 | numerical | compare blue and yellow counts | `COMPARE(COUNT(FILTER(blue)), COUNT(FILTER(yellow)))` | 3 | 23 | 10 | 5 |
| T11 | spatial | blue circle relative to red square (x) | `SIGN(DELTA(x, blue, red))` | 2 | 50 | 10 | 2 |
| T12 | spatial | blue circle relative to red square (y) | `SIGN(DELTA(y, blue, red))` | 2 | 75 | 10 | 2 |
| T13 | spatial | circle fully contained by red square | `INSIDE(blue, red)` | 2 | 100 | 10 | 1 |
| T14 | spatial | circle-square intersection type | `INTERSECTION_TYPE(blue, red)` | 3 | 23 | 10 | 1 |
| T15 | spatial | nearest object to green | `ARGMIN(DISTANCE(green, others))` | 3 | 35 | 10 | 2 |
| T16 | geometry | reflection symmetry axes | `SYMMETRY_AXES(grid)` | 4 | 75 | 10 | 1 |
| T17 | geometry | rotational symmetry order | `ROTATION_ORDER(grid)` | 3 | 100 | 10 | 1 |
| T18 | geometry | polygon convexity | `CONVEX(polygon)` | 2 | 23 | 10 | 1 |
| T19 | geometry | collinearity of point centers | `COLLINEAR(points)` | 2 | 35 | 10 | 1 |
| T20 | geometry | equal spacing along a line | `UNIFORM(DISTANCES(points))` | 2 | 50 | 10 | 2 |
| T21 | texture | texture pattern identity | `QUERY(pattern)` | 4 | 100 | 10 | 1 |
| T22 | texture | spatial frequency band | `BIN(FREQUENCY(texture))` | 3 | 23 | 10 | 2 |
| T23 | texture | dominant stripe orientation | `ORIENTATION(stripes)` | 4 | 35 | 10 | 1 |
| T24 | texture | foreground coverage band | `BIN(COVERAGE(mask))` | 3 | 50 | 10 | 2 |
| T25 | texture | noise spatial correlation scale | `QUERY(noise_sigma)` | 3 | 75 | 10 | 1 |
| T26 | logic | and: green triangle / yellow circle | `AND(EXISTS(FILTER(green triangle)), EXISTS(FILTER(yellow circle)))` | 2 | 23 | 10 | 5 |
| T27 | logic | or: red circle / green triangle | `OR(EXISTS(FILTER(red circle)), EXISTS(FILTER(green triangle)))` | 2 | 35 | 10 | 5 |
| T28 | logic | xor: blue square / yellow circle | `XOR(EXISTS(FILTER(blue square)), EXISTS(FILTER(yellow circle)))` | 2 | 50 | 10 | 5 |
| T29 | logic | implies: red circle / blue square | `IMPLIES(EXISTS(FILTER(red circle)), EXISTS(FILTER(blue square)))` | 2 | 75 | 10 | 5 |
| T30 | logic | combination: red circle / purple square | `COMBINATION(EXISTS(FILTER(red circle)), EXISTS(FILTER(purple square)))` | 4 | 100 | 10 | 5 |
| T31 | sequence | two-symbol alternation | `EQUAL(PERIOD(sequence), 2)` | 2 | 35 | 10 | 2 |
| T32 | sequence | fundamental repetition period | `PERIOD(sequence)` | 5 | 50 | 10 | 1 |
| T33 | sequence | size progression | `PROGRESSION(sizes)` | 4 | 75 | 10 | 1 |
| T34 | sequence | palindrome detection | `EQUAL(sequence, REVERSE(sequence))` | 2 | 100 | 10 | 2 |
| T35 | sequence | missing periodic symbol (legend position) | `COMPLETE_PERIOD(sequence)` | 4 | 23 | 10 | 2 |
| T36 | transformation | rotation between panels | `COMPARE_TRANSFORM(rotation, before, after)` | 4 | 50 | 10 | 2 |
| T37 | transformation | translation between panels | `COMPARE_TRANSFORM(translation, before, after)` | 4 | 75 | 10 | 2 |
| T38 | transformation | scale between panels | `COMPARE_TRANSFORM(scale, before, after)` | 3 | 100 | 10 | 2 |
| T39 | transformation | color between panels | `COMPARE_TRANSFORM(color, before, after)` | 3 | 23 | 10 | 2 |
| T40 | transformation | reflection between panels | `COMPARE_TRANSFORM(reflection, before, after)` | 3 | 35 | 10 | 2 |
| T41 | anomaly | shape inconsistency | `GREATER(COUNT_UNIQUE(shape), 1)` | 2 | 75 | 10 | 2 |
| T42 | anomaly | color inconsistency | `GREATER(COUNT_UNIQUE(color), 1)` | 2 | 100 | 10 | 2 |
| T43 | anomaly | orientation outlier direction | `OUTLIER(orientation)` | 3 | 23 | 10 | 1 |
| T44 | anomaly | number of missing grid elements | `COUNT(FILTER(missing))` | 3 | 35 | 10 | 2 |
| T45 | anomaly | displaced element quadrant | `QUADRANT(OUTLIER(position))` | 4 | 50 | 10 | 2 |
| T46 | topology | marked endpoints connected | `CONNECTED(red, green)` | 2 | 100 | 10 | 1 |
| T47 | topology | number of graph components | `COUNT(COMPONENTS(graph))` | 4 | 23 | 10 | 2 |
| T48 | topology | path closure | `CLOSED(path)` | 2 | 35 | 10 | 1 |
| T49 | topology | number of enclosed holes | `COUNT(HOLES(mask))` | 4 | 50 | 10 | 2 |
| T50 | topology | maximum graph node degree | `MAX(DEGREE(nodes))` | 3 | 75 | 10 | 2 |

## Neutral class names and meanings

- **T01**: zup = circle; lud = square; wug = triangle; bim = pentagon; dax = arrow
- **T02**: nox = red; lud = blue; mep = green; fep = yellow; dax = purple
- **T03**: zup = 0; wug = 1; bim = 2
- **T04**: dax = 0; bim = 90; tav = 180; nox = 270
- **T05**: kiv = solid; lud = outline; nox = stripes; fep = dots
- **T06**: kiv = 1; wug = 2; dax = 3; tav = 4; mep = 5
- **T07**: fep = 0; tav = 1; wug = 2; mep = 3; nox = 4
- **T08**: kiv = 0; zup = 1; wug = 2
- **T09**: nox = circle; dax = square; zup = triangle
- **T10**: mep = -1; fep = 0; bim = 1
- **T11**: nox = -1; bim = 1
- **T12**: dax = -1; wug = 1
- **T13**: dax = False; tav = True
- **T14**: tav = inside; dax = partial; lud = outside
- **T15**: fep = red; nox = blue; zup = yellow
- **T16**: mep = [False, False]; zup = [True, False]; nox = [False, True]; dax = [True, True]
- **T17**: tav = 1; bim = 2; kiv = 4
- **T18**: bim = False; nox = True
- **T19**: zup = False; tav = True
- **T20**: fep = False; lud = True
- **T21**: tav = stripes; fep = checker; bim = dots; lud = waves
- **T22**: lud = 0; mep = 1; wug = 2
- **T23**: lud = 0; tav = 45; nox = 90; zup = 135
- **T24**: tav = 0; zup = 1; nox = 2
- **T25**: tav = 0; mep = 2; lud = 8
- **T26**: fep = False; wug = True
- **T27**: dax = False; kiv = True
- **T28**: wug = False; kiv = True
- **T29**: zup = False; fep = True
- **T30**: mep = 0; bim = 1; wug = 2; kiv = 3
- **T31**: bim = False; tav = True
- **T32**: bim = 1; dax = 2; wug = 3; mep = 4; nox = 0
- **T33**: mep = increasing; nox = decreasing; bim = constant; lud = irregular
- **T34**: wug = False; lud = True
- **T35**: dax = 0; mep = 1; tav = 2; zup = 3
- **T36**: fep = 0; lud = 90; kiv = 180; bim = 270
- **T37**: tav = left; zup = right; fep = up; lud = down
- **T38**: mep = smaller; wug = same; tav = larger
- **T39**: bim = same; mep = cycle; nox = invert
- **T40**: zup = none; wug = horizontal; kiv = vertical
- **T41**: kiv = False; lud = True
- **T42**: tav = False; mep = True
- **T43**: kiv = none; tav = 0; dax = 90
- **T44**: bim = 0; tav = 1; lud = 2
- **T45**: tav = 0; wug = 2; nox = 6; mep = 8
- **T46**: tav = False; dax = True
- **T47**: dax = 1; nox = 2; fep = 3; zup = 4
- **T48**: tav = False; nox = True
- **T49**: fep = 0; wug = 1; zup = 2; dax = 3
- **T50**: kiv = 2; zup = 3; nox = 4

## Controls, checks, and remaining limitations

- Spurious correlation: Sample backgrounds independently of labels; randomize irrelevant position, colour, and scale where applicable; sample logical truth-table rows within each class and vary object count independently; match symmetry dot-count distributions; constrain alternation/palindrome symbol counts. Other correlated features (e.g. geometry, density, object identity) may remain.
- Class imbalance: Approximately balanced support/query quotas, difference ≤1 within each split, all classes represented. Ten query images mean that exact balance is impossible for 3/4 classes.
- Ambiguous labels: Reject tied majorities, close horizontal/vertical boundaries, near-equal distances, nonapplicable scenes, and missing-symbol puzzles with multiple valid completions under periods 1–4. Asymmetric transformation polygons avoid rotational/reflection ambiguity. |
- Data leakage: Independent split RNGs, global exact pixel hash, within-task normalized reduced-content hash, separate reference bank. Additional coarse similarity audit flags near-duplicates for inspection, not proof of absence.
- Semantic leakage: Per-task randomly permuted neutral labels; generic image filenames and task IDs. Learner only reads public manifest, images, and support labels; design/scoring files and this summary must not be provided to the learner.
- Insufficient diversity: 10 families × five capability groups, distinct program strings, and attainable classes. Some tasks are related (e.g. containment and intersection) by design; semantic redundancy is not measured quantitatively.
- Impossible or invisible tasks: Task-specific generation constraints, bounded geometry, no unintended overlaps in object scenes, exact graph edges, class reachability checks, and support-only contact sheets. Automated checks re-run the rule and renderer, but do not replace independent human label verification. |
- Few-shot identifiability: Finite support sets can fit multiple hypotheses. Logical truth-table coverage is enforced in the full pools, not necessarily every sampled subset. The intended rule is never disclosed.
- Evaluation validity: All tasks have fixed ten-image queries; use paired nested supports, evaluate all 50 tasks at every reported budget, report chance-normalized accuracy and task-level uncertainty. Per-task accuracy is coarse.

## References

- Lake et al. (2015), Human-level concept learning through probabilistic program induction. https://doi.org/10.1126/science.aab3050
- Frati et al. (2023), OmnImage: Evolving 1k Image Cliques for Few-Shot Learning. https://github.com/lfrati/OmnImage
- Vedantam et al. (2021), CURI. https://proceedings.mlr.press/v139/vedantam21a.html
- Chollet (2019), On the Measure of Intelligence. https://arxiv.org/abs/1911.01547

## Tool disclosure

ChatGPT assisted with brainstorming, writing the implementation, execution, debugging, and documentation.
No external dataset images or trained models were used in generation or the randomly initialized CNN baseline. 
Independently review the code and data before submission.