#include <cstdint>
#include <cstdio>
#include "mask.h"

int main() {
    const uint32_t m = 3u;   // one fixed sample index
    int diffs = 0, repeats = 0;

    printf("d   | no-clip(orig d)   | clip(d&255)      | equal?\n");
    printf("----+-------------------+------------------+--------\n");
    for (int d = 0; d < 520; ++d) {
        uint32_t a = db_sobol_int(m, (uint32_t)d);          // no-clip: original d
        uint32_t b = db_sobol_int(m, (uint32_t)(d & 255));  // what `d &= 255u` did
        if (a == b) {
            // For d < 256 clip is a no-op; for d>=256 equality means folding.
            if (d < 256) continue;
            printf("%3d   | 0x%08X  | 0x%08X        | SAME (folding)\n", d, a, b);
            ++repeats;
        } else {
            if (d < 256) { printf("%3d   | 0x%08X  | 0x%08X        | DIFF (should be equal!)\n", d, a, b); ++diffs; }
            else if (d <= 264) printf("%3d   | 0x%08X  | 0x%08X        | DIFF (no-clip reads OOB)\n", d, a, b);
        }
    }
    printf("\n");
    // Show the folding repetition explicitly for a few (d, d+256) pairs under clip:
    printf("Clip-folding repetition (d & 255):\n");
    int dlist[] = {0, 7, 255};
    for (int i = 0; i < 3; ++i) {
        int d0 = dlist[i];
        uint32_t c0 = db_sobol_int(m, (uint32_t)d0);
        for (int k = 1; k <= 2; ++k) {
            int dk = d0 + 256 * k;
            uint32_t ck = db_sobol_int(m, (uint32_t)(dk & 255));
            printf("  d=%3d -> clip=%3d, value 0x%08X ;  d=%3d -> clip=%3d, value 0x%08X  => %s\n",
                   d0, d0 & 255, c0, dk, dk & 255, ck, (c0 == ck) ? "IDENTICAL" : "diff");
        }
    }
    printf("\ndiffs(low-dim mismatch)=%d  fold-repeats=%d\n", diffs, repeats);
    return 0;
}
