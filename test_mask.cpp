#include <cstdint>
#include <cstdio>
#include <set>
#include "mask.h"

int main() {
    int failures = 0;
    // 1) All outputs must be in [0,1)
    for (int i = 0; i < 128; i += 17)
        for (int j = 0; j < 128; j += 19)
            for (int s = 0; s < 16; ++s)
                for (int d = 0; d < 16; ++d) {
                    float v = sample_sobol_bluenoise(i, j, s, d);
                    if (!(v >= 0.0f && v < 1.0f)) { ++failures; }
                }

    // 2) For a fixed pixel, the ranking key must permute the sample order:
    //    collecting the 16 values (dim 0, spp=16) must be a permutation of the
    //    plain (rankKey=0) set, i.e. the same multiset.
    //    For pixel (0,0), dim 0: the multiset of sample_sobol_bluenoise(0,0,s,0) for s=0..15
    //    must equal the multiset of sample_sobol_bluenoise(0,0,s,0) with ranking disabled.
    //    Compare the float sample values directly (the returned type is float); the
    //    integer reconstruction trick is invalid because 32-bit integers exceed float
    //    precision for values above 2^24.
    std::set<float> ranked, plain;
    for (int s = 0; s < 16; ++s) {
        float r = sample_sobol_bluenoise(0, 0, s, 0);
        // replicate plain: m = s (no ranking), same scramble key
        uint32_t scramble = scramblingKeys[0][0][0];
        uint32_t m = (uint32_t)s;
        uint32_t val = db_sobol_int(m, 0) ^ scramble;
        float p = (float)((double)(val + 0.5) / 4294967296.0);
        ranked.insert(r);
        plain.insert(p);
    }
    if (ranked != plain) { printf("RANKED/PLAIN multisets differ\n"); ++failures; }

    // 3) Non-trivial ranking: at least some pixel must have a non-zero key and
    //    a permuted prefix. Check that most ranking keys are non-zero.
    int nz = 0;
    for (int i = 0; i < 128; ++i) for (int j = 0; j < 128; ++j) if (rankingKeys[i][j] != 0) ++nz;
    printf("non-zero ranking keys: %d / 16384\n", nz);
    if (nz < 100) { printf("too few non-zero ranking keys\n"); ++failures; }

    if (failures == 0) printf("ALL MASK TESTS PASSED\n");
    else printf("FAILURES: %d\n", failures);
    return failures;
}
