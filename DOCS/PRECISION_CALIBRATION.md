# Precision and descriptor calibration

2026-12-18 · Aarsh Jain

CADFinder finds CAD parts that look like the one you give it. Until now nobody had checked how
often it gets that right. This note explains what we set out to learn, how we tested it, and
what we changed as a result. Two settings were costing accuracy. On real
CAD parts, fixing the first lifted the hit rate from 0.799 to 0.902 in Fast mode and from 0.985 to
0.992 in Maximum, where little room is left; the second, still proposed, would make the
slowest search mode 2.3 times faster while improving results.

## What we set out to do

The question was simple: when someone searches with a part, how often does the right part come
back first? We had never answered it with real evidence — the only numbers we had came from a
synthetic set we built ourselves, which scored a perfect 1.000, telling us nothing because the
test was too easy.

We also wanted to know whether all 15 measurements CADFinder takes are helping. Some are
expensive, and one that costs seconds per part without improving the answer should go.

## How we got here

We needed test data where the right answer is already known, and we found two sets.

The first is the Princeton Shape Benchmark: 889 everyday objects — aircraft, chairs, animals —
sorted into 92 categories by hand. It is not CAD, but researchers have published scores on it for
twenty years, so it shows where we stand against known methods.

The second is closer to the real job: 271 real CAD parts, each with copies that have hidden
cavities cut inside them. The file names record which copy came from which original, so we can
ask the real question — given an edited part, does it find the part it came from? We added 1500
unrelated parts alongside, giving 1771 candidates and plenty of room to be wrong.

Neither answer key was used to tune anything; both only mark the results.

## How we measured it

Each part in turn becomes the search query, and we check what comes back. On the Princeton set
an answer counts as right if it is in the same category. On the CAD set it counts as right only
if it is the exact part the query was edited from.

Averaged over every query, we report the hit rate (how often the first result is right), the
share of the top five and top ten that are right, and mAP, which judges the whole ranked list
rather than just the first hit.

A small difference over a few hundred queries can be luck, so every comparison also gets a
confidence interval from re-sampling the queries thousands of times. Where that interval
includes zero we call the difference noise instead of claiming an improvement.

## How the score is worked out

CADFinder measures each part in 15 ways and turns each measurement into a list of numbers. The
lists are put on a common scale, each is given a weight, and they are joined into one long
fingerprint. Comparing two parts compares their fingerprints, giving one similarity score between
0 and 1 — the percentage the app shows you. The weights decide how much each measurement counts,
and that is the setting that turned out to be wrong.

## What we found

The weights CADFinder shipped with came from a design document and had never been tested. They
were close to backwards: T1 carried the second-highest weight of all, yet on its own it puts the
right part first only 15 % of the time, typically 28th out of 1771, while the two strongest
measurements sat near the bottom. Giving all 15 equal weight does better — it won 13 of 16
comparisons across both test sets, and the three it lost were by 0.003, inside the noise.

| Find the part it was edited from | Old weights | Equal weights |
|---|---|---|
| Fast mode | 0.799 | 0.902 |
| Balanced | 0.931 | 0.959 |
| High | 0.974 | 0.982 |
| Maximum | 0.985 | 0.992 |

Corrected on 29 December 2026. The first version gave Maximum as 0.974 to 0.992. Two of the 1771
candidates are practically identical, and rounding decided which came first, moving about 1 % of
queries. Scores within one millionth now count as a tie, and a tie with the right part counts as
correct. At Maximum the gain is 3 queries out of 389, at the edge of noise; the Fast gain is solid.

On the Princeton categories, equal weights raise the first-hit rate from 0.478 to 0.520, and
removing two measurements raises it again to 0.556. For context, the best-known published method
on this set scores 0.657 and the classic spherical-harmonics method scores 0.556, so CADFinder
now sits alongside established methods rather than below them.

We then removed each of the 15 measurements in turn. Two do not earn their keep. Curvature costs
3.3 seconds per part — more than half the total time — and removing it changes the CAD result by
exactly nothing while making categories better. T1 is cheap but actively unhelpful. Removing both
improves the ranking at every mode and leaves the hit rate unchanged within noise, matching what
the BLR work found separately.

Three do clearly earn their place: CRS-A, NCF and D4 all make results worse when taken away.
CRS-A is the most valuable of all, which matters because it has a known defect on round,
symmetrical parts. It should be repaired, not removed.

## What changes

| | Change 1: equal weights | Change 2: drop T1 and curvature |
|---|---|---|
| Status | Done, committed | Proposed, not yet applied |
| Effect | Hit rate 0.799 to 0.902 at Fast, 0.985 to 0.992 at Maximum | Better ranking at every mode |
| Speed | No change | Maximum 2.3x faster, 5.8 s to 2.5 s a part |
| For users | Databases ask to be rebuilt once | Same, plus search modes change meaning |
| Rebuild | Seconds. Nothing is re-measured | Seconds. Nothing is re-measured |

On a 16 627-part folder the second change would cut a full rebuild from roughly 27 hours to 12.

## What this does not tell us

The Princeton set is everyday objects, so it measures general shape sense, not CAD accuracy. A
cavity hidden inside a part barely changes its outside, so Maximum mode sits near a ceiling at
0.99 and cannot separate good options there — the Fast-mode spread, 0.799 to 0.918, is where that
test discriminates. Removing measurements one at a time also cannot spot a group that is
redundant together: dropping four instead of two wipes out the gain entirely, so the evidence
supports cutting two and no more. Finally, 18 Princeton models and 11 CAD parts could not be
processed at all, through timeouts and an LBE failure on malformed meshes; they are excluded from
every configuration equally, so comparisons stay fair, but that is its own open issue.
