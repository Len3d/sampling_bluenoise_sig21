# Review and fix notes: Sobol generation and blue-noise optimization

**Project**: GPU optimizer for Heitz et al. 2019 style screen-space blue-noise Sobol masks.
**Scope**: line-by-line review of the Sobol generation and blue-noise optimization code
against the paper, fixing the defects found and building an academic-grade RQMC validation
suite.
**Date**: 2026-10-02

## 1. Background

The project reproduces Heitz et al. 2019, *A Low-Discrepancy Sampler that Distributes Monte
Carlo Errors as a Blue-Noise in Screen Space*: for each pixel's Owen-scrambled Sobol sample
set, two families of keys are optimized.

- **Scrambling keys** `s_ij`: per dimension pair, shaping the error map into blue noise over
  the screen.
- **Ranking keys** `r_ij`: permuting the sample order, also for a blue-noise error map.

The sampling chain (paper, Algorithm 1) is:

```
m = sampleID ^ rankingKeys[i][j];  sample = db_sobol_int(m, d) ^ scramblingKeys[i][j][d & 15]
```

Goal: turn the project into an implementation that is usable, correct and strictly
verifiable against academic criteria.

## 2. What changed

### 2.1 Early work

- C++17 port of `sobol_burley` (Burley's seedable Owen-scrambled Sobol), verified bit for bit.
- Static table `sobol_4096spp_256d.h` (4096 x 256, seed 0).
- Ranking-key support in the GPU optimizer; the greedy CPU variant did not converge, so it
  was replaced by the paper's Metropolis annealing.
- The optimizer exports a **self-contained dynamic** `mask.h` (embedded `db_rev_vectors`
  direction numbers plus `db_sobol_int`; no static table dependency, no sample-index cap).
- The Owen-scrambled Sobol sequence is precomputed in memory instead of being read from
  `sobol_4096spp_256d.h`.

### 2.2 Three problems in the `mask.h` generation code

| # | Problem | Fix |
|---|---|---|
| 1 | Sample entry point took `int` | Changed to `uint32_t` |
| 2 | `db_sobol_int` incorrectly used `d & 15` | Uses the original `d`; only `scramblingKeys[i][j][d & 15]` is clamped |
| 3 | Function name `sample` too generic | Renamed to `sample_sobol_bluenoise` |

### 2.3 RQMC validation suite

- `test_mask.cpp`: end-to-end consistency (value range, multiset permutation, non-trivial
  ranking keys).
- `test_rqmc.cpp`: integration convergence on five integrands (multilinear, gaussian,
  product peak, additive, fully discontinuous): slope and variance reduction.
- `test_suite.cpp`: eight checks (2D stratification, nested prefixes, marginal chi-square,
  2D star discrepancy, unbiasedness, effective dimension, autocorrelation, screen blue
  noise).

## 3. Defects found and fixed

### 3.1 Metropolis annealing that silently degenerated into a greedy search

**Symptom**: `ranking.comp` accepted swaps with `exp(delta/T)`, but the energy
`E = |e|^2 A + B - 2 e.S` is of order `O(100 .. 1e6)` while the initial temperature was
`T = 0.1`. Every real swap therefore had `exp(delta/T) ~ 0`, random acceptance never fired
and the annealing behaved as greedy ascent.

**Fix**: normalize the energies before uploading them (divide by the mean `|E|` so that a
swap delta is `O(1)`) and raise the initial temperature from `0.1` to `1.0`.

**Measured effect**:

| Stage | Before (T = 0.1) | After (normalized, T = 1.0) |
|---|---|---|
| Initial acceptance | 3.64% (no exploration) | 46.4% |
| Cooling curve | flat | smooth 46% to 3% |
| Er at 1 spp (paper metric) | 6267370 | 6271442 (better) |

**Lesson**: the annealing temperature has to match the scale of the energy. Raw energies
with a mismatched temperature degrade into a greedy search without any error message; energy
normalization plus a sane initial temperature restores genuine stochastic exploration.

### 3.2 Dead parameter

`optimizeRankingKeys(int swapThreshold)` never used `swapThreshold`. The parameter was
removed from the header, the implementation and the call site; convergence is driven by
`RankMaxSteps / RankEarlyStopRate / RankMinSteps`.

### 3.3 High-dimension out-of-range access and dimension folding

This was the most valuable correction of the review.

**First attempt (wrong)**: clamp with `d = d & 255u`. But `d & 255 = d mod 256` folds whole
dimensions: 256, 512, 768, ... all map back to 0, 1, 2, ..., and because the final scramble
`ds = d >> 2` is folded as well, those dimensions return *identical* sample values and
high-dimensional integration collapses.

Observed with `vclip.cpp`:

```
d=0, d=256, d=512   -> identical value 0x05CA3F35 (folded)
d=7, d=263, d=519   -> identical value
```

**Why "no clamp" appeared to work**: without the clamp, `set = d >> 2` reads past the end of
`db_rev_vectors` for `d >= 256` (undefined behavior), but the actual memory layout happened
to return different bytes for different `d`, so dimensions stayed distinguishable and
integration "accidentally" worked. That is a layout-dependent coincidence and not portable.

**Second attempt (correct)**: `set = (dimension >> 2) & 63u`. The key insight is that
`db_sobol_int` scrambles with the full `ds = d >> 2`, so clamping only the direction-number
set index does not fold dimensions.

| | `d & 255` (wrong) | `set & 63` (correct) |
|---|---|---|
| What is clamped | the whole dimension (including the scramble `ds`) | only the direction-number set index |
| `d` vs `d + 256` | identical (folded) | same set, different scramble, so different values |
| High-dimensional integration | repeated dimensions, wrong | dimensions distinguishable, unbiased |

Validation with `vhigh.cpp`:

```
1) range: d < 2048 all within [0,1), 0 violations
2) no folding: d vs d + 256 all different (diff = 1024, same = 0)
3) high-dimensional integral (d = 512 multilinear, truth 53.756):
   N=256 mean 53.7539, N=1024 mean 53.7596 (relative error ~2e-5, unbiased)
```

**Lesson**: a range guard must not fold the indexed dimension, otherwise the fold reappears
at a higher level (the scramble). Clamp the index only and keep every quantity that
distinguishes dimensions. For a genuinely high-dimensional Sobol sequence, extend the Joe &
Kuo direction numbers instead of reusing or folding sets.

### 3.4 Float precision loss in `mask.h`

The sampler used `(sample + 0.5f)`. `sample` is a 32-bit unsigned integer, so the implicit
conversion to `float` (24-bit mantissa) loses precision above `2^24` and disagrees with the
double reconstruction path, which showed up as `RANKED/PLAIN multisets differ`.

**Fix**: `(sample + 0.5)`, evaluated in double.

**Lesson**: a `float` cannot represent a full 32-bit integer. Convert integer to `[0,1)`
through double.

### 3.5 A review false alarm, kept for the record

An earlier pass reported a "GPU concurrency race" and "wasted SSBO/dispatch resources". Both
turned out to be wrong:

- `permutationArraySize = PixelCount / SwapAttemptsDivisor = 8192` counts `GLuint`s, not
  pairs. The SSBO is `uvec2[]`, so it holds 8192/2 = 4096 pairs, exactly matching the 4096
  dispatch work items. No waste.
- A partial Fisher-Yates shuffle (the first 8192 slots drawn from 16384 distinct values) plus
  `to2DIndex(...) ^ permutationScramble` (a bijection) means each pixel appears at most once
  per dispatch, so two invocations never write the same pixel. No race.

**Lesson**: distinguish element counts from pair counts and check the array length unit
before declaring a bug.

### 3.6 Two traps in the test code itself

- **Rebuilding integers from multisets is unreliable**: the original `test_mask` compared
  `(uint32_t)(sample * 2^32)`, which is exactly the float-precision problem above. It now
  compares the float sample values directly.
- **An absolute threshold on a single-sample spectrum is not robust**: the original check
  required the ranked lowest frequency to be below the white-noise mean of 1.0, but an
  annealing solution that is better in Er does not have to satisfy that, and the 24-layer
  white-noise baseline has sampling noise of its own (an observed random baseline of 0.758
  is noise, not signal). The test now compares ranked against unranked, which is what the
  paper actually claims.

### 3.7 Stack overflow exposed by a higher-quality setting

Raising `RankHeavisideCount` from 8 to 64 made the optimization crash during the ranking
stage (no `mask.h` was exported). The per-pixel error vector length
`H = (D/2) * RankHeavisideCount` went from 64 to 512 while the energy accumulation array was
a hard-coded `float S[128]`, so `for (q = 0; q < H; ++q) S[q] += ...` wrote past the end and
corrupted the stack. With the old setting `H = 64 < 128` the bug never appeared.

**Fix**: make the length a `constexpr` (`constexpr size_t H = numPairs * RankHeavisideCount`)
and declare `float S[H]` (fixed-size, configuration-driven, not a VLA).

**Lesson**: hard-coded array capacities are silent stack overflows waiting for a
configuration change. Any locally sized array whose length is derived from configuration must
follow that configuration, and capacity-changing edits need a regression run.

### 3.8 Extending Sobol from 256 to 1024 dimensions

The `set & 63` scheme above is correct up to 256 dimensions, but for `d >= 256` it reuses a
direction-number set and relies on the per-dimension scramble. Supporting 1024 dimensions
means 1024 genuinely independent dimensions.

**Implementation**: regenerate the direction numbers from the Joe & Kuo
`new-joe-kuo-6.21201` table (first 1024 dimensions).

- New `gen_rev_1024.cpp`: reimplements `sobol_burley.hpp::detail::rev_vectors()` (parse
  d/s/a/m_i, build the direction vectors, `reverse_bits`, interleave into
  `db_rev_vectors[set][row][sub]`) and self-checks that the first 64 sets (4096 values) match
  the previous 256-dimension table bit for bit (0 differences), which validates both the
  generator and the shared provenance of the two tables.
- Constants updated: `NUM_DIMENSIONS` 256 to 1024, the set mask `&63` to `&255`,
  `buildSobolSequence` `kDims` 256 to 1024, `m_sobolSeq` `[256]` to `[1024]`, and the export
  `db_rev_vectors[64][16][4]` to `[256][16][4]`.
- Scrambling and ranking optimization still only touch the first 16 dimensions (`D=16`);
  high dimensions only require real direction numbers and no folding to converge with low
  discrepancy.

**Encoding bug while generating the table**: the first version emitted each set row as
`{r0},{r1},...` without the outer brace of the set, so the array initializer was malformed
and the compiler reported C2143/C2447. Fixed to `{{r0},...,{r15}}` with a brace-balance check
(open = close = 4353).

**Validation of the new `mask.h` (max quality)**:

```
- generator self-check: first 64 sets, 4096 values vs the old 256-dim table -> 4096 match, 0 differ
- vhigh: range ok for d < 2048; d vs d + 1024 all different (diff = 1024, same = 0);
         d = 1020 multilinear unbiased (mean 2800.9-2801.4 vs truth 2801.1, error < 0.1%)
- vhigh_rqmc (d = 512/1024): multilinear -1.84/-1.53, gaussian -1.84/-1.53,
         product_peak -1.57/-1.38, additive -2.73/-2.45 (RQMC slopes far better than MC,
         variance reduction from thousands to 2e5), fully discontinuous degrades towards MC
         (-0.94/-1.25) as expected
- low-dimension regression: test_mask ALL PASSED; test_suite 0 failures;
         test_rqmc smooth slopes -2.1 to -3.1, variance reduction 1e4 to 1e6 (all pass)
```

**Lessons**:

1. The correct way to build a high-dimensional Sobol sequence is to take the first N
   dimensions of the official Joe & Kuo table, not to reuse or fold direction-number sets. A
   generator that self-checks "the first K dimensions match a known smaller table" is the
   strongest evidence of correctness.
2. When emitting C array literals the brace nesting must match the declared type exactly
   (`uint32_t[256][16][4]` needs a brace pair per set), and a script should verify brace
   balance before the compiler sees the file.
3. High-dimensional RQMC convergence needs low-variance, closed-form integrands
   (`1 + 0.5/d` normalized multilinear / gaussian / product peak). Applying `1 + x/64` in
   high dimensions (truth around 2800) has too much variance: the mean over randomizations
   fluctuates enough to mask the trend in N, so it can only verify unbiasedness.

## 4. Validation results

| Test | Key result |
|---|---|
| `test_mask` | ALL MASK TESTS PASSED (15226/16384 non-zero ranking keys) |
| `test_suite` (8 checks) | 0 failures; 2D star discrepancy 5.2 to 12.9 times better than MC and improving with N; marginal chi-square 16/16; unbiased z = 0.28; screen blue noise ranked 1.051 < unranked 1.395 |
| `test_rqmc` | smooth RQMC slopes -2.2 to -2.5 (MC about -1.1), variance reduction 3e4 to 1.7e5; additive slope -3; the fully discontinuous integrand behaves as theory predicts |
| `vhigh` | range respected, `d` and `d + 1024` distinct, unbiased at `d = 1020` |
| `vhigh_rqmc` | RQMC slopes -1.4 to -2.7 at `d = 512/1024` (MC about -1.1 to -1.3), variance reduction up to 2e5; discontinuous case degrades correctly |

## 5. Takeaways

1. **Annealing temperature must match the energy scale.** Raw energies with a fixed small T
   degrade silently into a greedy search; normalization, a sensible initial temperature and
   acceptance-rate-driven cooling produce real annealing.
2. **A range guard must not fold the indexed dimension.** `d & 255` folded the whole
   dimension including the scramble and created periodic repetition; clamp the index only
   (`set & 63` / `& 255`) and keep the full `ds = d >> 2`.
3. **"It works without the guard" is usually undefined behavior.** Out-of-range reads depend
   on the memory layout and break with a different compiler, linker or field order.
4. **A float cannot carry a 32-bit integer** (24-bit mantissa). Convert through double.
5. **Check the unit when reviewing**: GLuint counts versus `uvec2` pair counts, bytes versus
   elements. Verify suspicious findings with a structural argument (pixel uniqueness within
   a dispatch) rather than intuition.
6. **Acceptance tests do find real bugs**: the multiset check exposed the float precision
   issue and the spectrum check exposed a badly designed criterion. Test code can be wrong
   too; calibrate it against the paper's intent.
7. **Validation should follow the paper's goal**: low discrepancy needs star discrepancy (the
   centered L2 measure saturates in high dimensions at `(13/12)^d`), and blue noise needs a
   ranked-versus-unranked comparison (a function error map is polluted by the spectrum of the
   function itself).
8. **Build high-dimensional Sobol from the official direction-number table** (Joe & Kuo,
   first N dimensions), not by reuse or folding; self-check the generator against a known
   smaller table, and verify brace nesting with a script before compiling.
9. **Capacities derived from configuration must stay derived.** A hard-coded `S[128]` broke
   as soon as the Heaviside count was raised; `constexpr` sizing fixes it and higher-quality
   settings need a regression run.

## 6. References

| Topic | Reference |
|---|---|
| Core paper (blue-noise Sobol mask) | Heitz, Peron, Rohmer, Poulin, Pauly. *A Low-Discrepancy Sampler that Distributes Monte Carlo Errors as a Blue-Noise in Screen Space* (SIGGRAPH 2019), https://hal.science/hal-02150657/document |
| Sampling in time (animation / per-frame reuse) | Heitz & Belcour. *Distributed Multi-Sampling for Approximate Rendering* (2019), https://hal.science/hal-02158423/document |
| Spatiotemporal blue noise (alternative) | Ahmed et al. *Spatiotemporal Blue Noise Masks* (2022), https://arxiv.org/pdf/2112.09629 |
| Direction numbers (standard high-dimensional Sobol) | Joe & Kuo. *Constructing Sobol sequences with better 2-D projections*, http://web.maths.unsw.edu.au/~fkuo/sobol/ |
| Hash-based Owen scrambling | Burley. *Practical Hash-Based Owen Scrambling* (2020) |
| Scrambling and randomization theory | Owen. *Scrambled net variance for integrals of smooth functions* (1997); *Monte Carlo theory, methods and examples* (2013) |
| RQMC convergence reference | Dick, Kuo, Sloan. *High-dimensional integration: The quasi-Monte Carlo way* (2013) |

## 7. Relevant files

- Generated `mask.h`: 1024-dimension `db_rev_vectors[256][16][4]`, `set & 255`, double
  precision, `sample_sobol_bluenoise`.
- `src/optimizer.cpp`: annealing normalization, `set & 255`, 1024 dimensions, dead parameter
  removal and the other fixes.
- `include/optimizer.hpp`, `include/rank_sobol.hpp`: 1024-dimension direction numbers.
- `gen_rev_1024.cpp`: direction-number generator with the first-64-set self-check.
- `vhigh.cpp`, `vhigh_rqmc.cpp`: high-dimension diagnostics and convergence tests.
- `shaders/optimizer.comp`, `shaders/ranking.comp`: scramble and ranking swap shaders.
- `test_mask.cpp`, `test_rqmc.cpp`, `test_suite.cpp`, `vtile.cpp`, `vclip.cpp`: acceptance
  tests, tileability, and the folding diagnostic.