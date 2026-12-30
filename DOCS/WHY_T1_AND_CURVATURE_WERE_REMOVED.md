# Why T1 and curvature were removed

This explains three things: what these two measurements actually computed and why they were
dropped, what removing them does to running time, and what it does to precision and why. Written
for someone who knows the codebase but has not seen the measurements.

## 1. What the two measurements were

**T1 (`t1_genus.py`)** describes the topology of a part as **four numbers**: how many separate
solid bodies it has, the log of its genus (how many through-holes), how many sealed internal
cavities, and the total number of boundary loops across its components. It works on the whole
mesh exactly, with no sampling, by counting connected components and Euler characteristics.

**Curvature (`curvature_shape_index.py`)** describes how the surface bends. It samples 120 000
points on the part, and around each point it collects up to 30 neighbours within a radius of
0.02 of the part's diameter, fits a quadric surface to that patch, and gets the two principal
curvatures. Those become a shape index (is this patch a pit, a saddle, a ridge, a dome?) and a
curvedness (how sharply does it bend?). The pair is binned into a 96-cell 2-D histogram, with one
extra number for the fraction of flat area. 97 numbers in total.

Both sound useful. The problem is what happens when you run them on real CAD parts.

## 2. Why they were removed

### T1: the output space is too small to tell parts apart

Take a typical folder of mechanical parts: brackets, housings, plates, shafts. Almost every one
of them is a single solid body, with no through-holes that change the genus, no sealed internal
cavity, and one boundary loop. So almost every part produces the **same four numbers**.

A descriptor that gives the same answer for most of the database cannot rank anything. Measured
on its own against 1771 parts, T1 put the correct part first for **15 % of queries**, and its
typical position for the correct answer was **28th**. Every other measurement scored above 0.72,
and most above 0.92.

That alone would make it useless. What makes it actively harmful is the fusion step, explained in
section 4: a measurement with almost no signal still takes up a full share of the final
fingerprint, so its near-random output gets mixed into every comparison at full strength.

### Curvature: real CAD parts are mostly flat, and the neighbourhood is too small

Curvature's radius is 0.02 of the part's diameter, capped at 30 neighbours. On a machined part,
most of the surface is planar faces, and a planar face wider than that radius reads as perfectly
flat. So on a typical part a large majority of samples fall into the flat bin, and the remaining
bins get thin, noisy counts from the fillets and holes.

The result is a 97-number histogram that looks much the same for most parts, with the differences
between them sitting mostly in the noisy part. It is also one of the four blocks with measurable
sampling noise (the others being NCF, CRS-A and MTS), which is why the sample count was already
raised from 20 000 to 120 000 earlier, at real cost in time.

Measured: removing curvature changed same-part retrieval by **exactly 0.000** and *improved*
category retrieval. It was contributing nothing and costing more than every other measurement
combined.

### This was not a new suspicion

The BLR Phase 5 work had already flagged DAD, PAF, curvature and T1 as too unreliable under
same-design perturbation to carry weight. That was reached by a different method, on different
data, and it named two of the same blocks. The ablation here is independent confirmation.

## 3. Effect on running time

### Why curvature was so expensive

Cost per part, one core, measured on 713 real parts:

| Measurement | ms per part | What drives the cost |
|---|---|---|
| curvature | 3252 | 120 000 sample points, a spatial-index lookup for each, then a quadric fit over up to 30 neighbours |
| ncf | 816 | 3.2 million sampled point pairs |
| mts | 385 | 20 000 samples x 16 ray casts |
| lbe | 287 | eigenvalues of a sparse Laplacian, cost grows about as V^1.3 |
| shps | 285 | spherical harmonics over all faces |
| t1 | 5 | one pass over vertices and faces |
| everything else | 5 to 139 each | |

Curvature is roughly **O(n log n)** in the number of sample points for the neighbour search, plus
a constant-size linear solve per point. The problem is not the exponent, it is the constant: n is
120 000 rather than the 20 000 most other blocks use, which is six times more work before the
per-point fitting even starts. T1 by contrast is **O(V + F)**, a single pass, which is why it
costs 5 ms.

So the two blocks are opposite cases. Curvature was removed partly for cost. **T1 was not removed
for cost at all** — 5 ms is nothing. It was removed purely because it hurt the results.

### What the removal actually saves

| Level | Before, ms per part | After, ms per part | Faster by |
|---|---|---|---|
| Fast | 347 | 342 | 1.4 % |
| Balanced | 808 | 803 | 0.6 % |
| High | 1591 | 1586 | 0.3 % |
| Maximum | 5798 | 2541 | **56.2 %** |

Maximum is **2.28x faster**. Counting only the measurement work and excluding the 300 ms of
loading, welding and sampling that every level pays once per file, the saving is 59.2 %.

Only Maximum gets faster because curvature was only ever in Maximum. Fast, Balanced and High
contained T1 but not curvature, so they lose 5 ms and gain accuracy instead.

In wall-clock terms, on a folder of 16 627 parts on one core, a full Maximum build goes from about
**26.8 hours to 11.7 hours**.

There is a second, smaller saving at search time. The fused fingerprint drops from 781 numbers to
680, a 13 % cut. Search is a dense scan, so its cost is proportional to database size times
fingerprint length, which means searches get about 13 % cheaper too. That is small next to the
build saving but it is free.

## 4. Effect on precision, and why

### The mechanism: every block gets an equal vote whether it earned one or not

This is the part that explains everything else.

When the 15 measurements are combined, each one is first scaled to unit length on its own, then
multiplied by its weight, and only then are they joined together. That normalisation is the
crux. It means **the size of a measurement's raw output does not matter** — a block whose numbers
barely differ between parts gets stretched up to exactly the same length as a block full of real
information.

So when T1 produces nearly the same four numbers for every part, those tiny differences, which
are mostly rounding and mesh artefacts, get amplified to full scale and then mixed into every
comparison with the same strength as a measurement that genuinely distinguishes parts. The system
is forced to treat noise as evidence.

This is also why the old weighting made things worse rather than better: T1 carried the
second-highest weight of all 15, at 0.67, so its amplified noise was then multiplied again.

### What the numbers say

Removing both, measured as the paired per-query difference with a 95 % confidence interval:

| Measure | Change | Confidence interval | Reading |
|---|---|---|---|
| Category, first hit correct | +0.036 | +0.015 to +0.057 | real improvement |
| Category, whole ranking (mAP) | +0.029 | +0.024 to +0.035 | real improvement |
| Same-part, first hit correct | -0.003 | -0.008 to +0.000 | one query in 389; indistinguishable from zero |

Per level, same-part retrieval against 1771 candidates:

| Level | Before | After |
|---|---|---|
| Fast | 0.892 | 0.907 |
| Balanced | 0.949 | 0.961 |
| High | 0.972 | 0.969 |
| Maximum | 0.992 | 0.990 |

And category retrieval, first hit correct, over 889 models in 92 classes: **0.520 to 0.556**.

### Why the two tasks react differently

Category retrieval improves clearly. Same-part retrieval does not move. That difference is
informative, not an inconsistency.

Finding the part an edited part came from is an easy problem when the edit is small: a hidden
internal cavity barely changes the outside of the part, so the strongest measurements already
rank the right answer first about 99 % of the time. There is almost no headroom left, so removing
a noisy block cannot show up as a gain. It can only confirm that nothing was lost.

Grouping parts by category is a much harder problem, and the system gets it right only about half
the time. There is plenty of headroom, so noise injected into the fingerprint genuinely costs
accuracy, and removing it genuinely helps.

Read together: the two blocks were adding noise. On the hard task that noise was measurably
costing accuracy; on the easy task there was enough margin to absorb it. Removing them recovers
the first and does not damage the second.

## 5. What was not done, and why

**The descriptor code was not deleted.** Both classes stay registered, keep their configuration
sections, and keep their tests. They are excluded from the four levels by one tuple in
`levels.py`. Putting either back is deleting a name from that tuple. This matters because T1
measures something real — if a future dataset is full of multi-body assemblies or parts with
internal cavities, T1 would have signal that it simply does not have on the parts measured here.

**Only two blocks were removed, not four.** PAF and PHD each look mildly removable when tested on
their own. Removing all four together erases the entire gain: category accuracy goes to -0.005
with an interval spanning zero. Testing one block at a time cannot detect a group that is jointly
redundant, so the evidence supports cutting exactly the two that were measured together, and no
more.

**Three blocks clearly earn their place** and should not be touched: CRS-A, NCF and D4 all make
results worse when removed. CRS-A is the single most valuable one, which is worth knowing because
it has a known defect on round, symmetrical parts. It should be repaired, not retired.

## 6. Honest limits on these numbers

The category benchmark is the Princeton Shape Benchmark, which is everyday objects — aircraft,
chairs, animals — not mechanical CAD. It measures general shape discrimination, and it is the
only one of the two with published results to compare against.

The same-part benchmark sits near a ceiling at Maximum, as explained above, so it can refute a
change there but not endorse one. Its useful range is at Fast, where scores spread from 0.80 to
0.91.

The statistics used to put the blocks on a common scale are computed over the whole evaluated
set. That is how the app does it on a user's own database too, so it matches deployment, but it
is not a held-out estimate.

Finally, 18 Princeton models and 11 CAD parts could not be processed at all, through timeouts and
an LBE failure on malformed meshes. They are excluded from every configuration equally, so the
comparisons are fair, but that failure is a separate open problem.
