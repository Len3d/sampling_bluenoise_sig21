// gen_rev_1024.cpp
//
// Generate a 1024-dimension reversed-bit Sobol direction-number table
// `db_rev_vectors[256][16][4]` (Joe & Kuo, new-joe-kuo-6.21201) for
// include/rank_sobol.hpp.
//
// The generation logic (vectors -> reversed bits -> interleave) is an exact
// copy of sobol_burley.hpp::detail::rev_vectors(), so the first 64 dimension
// sets (dimensions 0..255) must bit-match the existing 256-dimension table.
// The program verifies this automatically before writing the new header.
//
// Build:
//   cl /nologo /O2 /std:c++17 /EHsc gen_rev_1024.cpp
// Run:
//   gen_rev_1024 <new-joe-kuo-6.21201> [output header]
//
// Inputs (command line):
//   argv[1]  Joe & Kuo direction-number table new-joe-kuo-6.21201, available at
//            http://web.maths.unsw.edu.au/~fkuo/sobol/ (only the first 1024
//            dimensions are used)
//   argv[2]  header to write (and to read back for verification); defaults to
//            include/rank_sobol.hpp
// Output:
//   the header given by argv[2] (overwritten)

#include <cstdint>
#include <cstdio>
#include <cctype>
#include <array>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>

constexpr int NUM_DIMENSIONS   = 1024;   // target dimension count
constexpr int NUM_SETS         = NUM_DIMENSIONS / 4;   // 256
constexpr int SOBOL_BITS       = 32;
constexpr int SOBOL_DEPTH      = 16;

using Vectors = std::array<std::array<uint32_t, SOBOL_DEPTH>, NUM_DIMENSIONS>;

static uint32_t reverse_bits(uint32_t n) {
    n = ((n & 0x55555555u) << 1) | ((n >> 1) & 0x55555555u);
    n = ((n & 0x33333333u) << 2) | ((n >> 2) & 0x33333333u);
    n = ((n & 0x0f0f0f0fu) << 4) | ((n >> 4) & 0x0f0f0f0fu);
    n = ((n & 0x00ff00ffu) << 8) | ((n >> 8) & 0x00ff00ffu);
    n = (n << 16) | (n >> 16);
    return n;
}

// Mirror sobol_burley.hpp::detail::parse_direction_numbers
static bool parse_direction_numbers(const std::string& line, uint32_t& a,
                                    std::vector<uint32_t>& m) {
    std::vector<std::string> tokens;
    {
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t start = pos;
            while (pos < line.size() &&
                   !(line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\r')) ++pos;
            if (pos > start) tokens.push_back(line.substr(start, pos - start));
            ++pos;
        }
    }
    if (tokens.size() < 4 || (!line.empty() && line.front() == '#')) return false;
    a = 0;
    try { a = (uint32_t)std::stoul(tokens[2]); }
    catch (...) { return false; }
    m.clear();
    for (size_t i = 3; i < tokens.size(); ++i) {
        try { m.push_back((uint32_t)std::stoul(tokens[i])); }
        catch (...) { return false; }
    }
    return true;
}

// Build the raw direction vectors (dimension 0 = van der Corput), exactly as
// sobol_burley.hpp::detail::rev_vectors().
static Vectors generate_vectors(const char* table_path, int& parsed_dims) {
    Vectors vectors{};
    for (int i = 0; i < SOBOL_DEPTH; ++i)
        vectors[0][i] = 1u << (SOBOL_BITS - 1 - i);

    std::ifstream f(table_path);
    if (!f) { std::fprintf(stderr, "error: cannot open %s\n", table_path); std::exit(1); }

    std::string line;
    int dim = 1;
    while (std::getline(f, line)) {
        uint32_t a = 0;
        std::vector<uint32_t> m;
        if (!parse_direction_numbers(line, a, m)) continue;
        if (dim >= NUM_DIMENSIONS) break;   // table has far more; we only need 1024
        const int s = (int)m.size();
        for (int i = 0; i < std::min(s, SOBOL_DEPTH); ++i)
            vectors[dim][i] = m[(size_t)i] << (SOBOL_BITS - (i + 1));
        if (s < SOBOL_DEPTH) {
            for (int i = s; i < SOBOL_DEPTH; ++i) {
                vectors[dim][i] = vectors[dim][i - s] ^ (vectors[dim][i - s] >> s);
                for (int k = 1; k < s; ++k)
                    vectors[dim][i] ^= ((a >> (s - 1 - k)) & 1u) * vectors[dim][i - k];
            }
        }
        ++dim;
    }
    parsed_dims = dim;
    return vectors;
}

// Interleave four dimensions per set, reversed bits + reversed depth order.
static void interleave(const Vectors& v, uint32_t table[][SOBOL_DEPTH][4]) {
    for (uint32_t set = 0; set < (uint32_t)NUM_SETS; ++set)
        for (int row = 0; row < SOBOL_DEPTH; ++row) {
            const int depth = SOBOL_DEPTH - 1 - row;
            for (int sub = 0; sub < 4; ++sub)
                table[set][row][sub] = reverse_bits(v[set * 4 + sub][depth]);
        }
}

// Parse the OLD 256-dim table from rank_sobol.hpp (for bit-match verification).
// Returns number of 4-dim sets parsed.
static int parse_old_table(const char* path, uint32_t old[][SOBOL_DEPTH][4]) {
    std::ifstream f(path);
    if (!f) return -1;
    std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // find "db_rev_vectors["
    auto b = all.find("db_rev_vectors[");
    if (b == std::string::npos) return -1;
    b = all.find('{', b);
    if (b == std::string::npos) return -1;
    ++b;  // skip first '{'
    // Now parse brace-delimited numbers. Structure: sets{ rows{ {v,v,v,v},...} }
    int set = 0, row = 0, sub = 0;
    bool in_set = false;
    size_t i = b;
    std::vector<uint32_t> nums;
    // Tokenize all hex literals inside the array body.
    std::string body = all.substr(b);
    std::vector<std::string> toks;
    size_t pos = 0;
    while (pos < body.size()) {
        if (body.compare(pos, 2, "0x") == 0) {
            size_t s2 = pos + 2;
            size_t e2 = s2;
            while (e2 < body.size() && std::isxdigit((unsigned char)body[e2])) ++e2;
            if (e2 > s2) toks.push_back(body.substr(s2, e2 - s2));
            pos = e2;
        } else ++pos;
    }
    if (toks.size() < (size_t)64 * SOBOL_DEPTH * 4) return -1;
    for (set = 0; set < 64; ++set)
        for (row = 0; row < SOBOL_DEPTH; ++row)
            for (sub = 0; sub < 4; ++sub) {
                uint32_t v;
                try { v = (uint32_t)std::stoul(toks[(size_t)set * SOBOL_DEPTH * 4 + row * 4 + sub], 0, 16); }
                catch (...) { return -1; }
                old[set][row][sub] = v;
            }
    return 64;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <new-joe-kuo-6.21201> [output header]\n"
                     "  new-joe-kuo-6.21201: Joe & Kuo direction numbers\n"
                     "  output header:       defaults to include/rank_sobol.hpp\n",
                     argv[0]);
        return 1;
    }
    const char* src  = argv[1];
    const char* out  = (argc > 2) ? argv[2] : "include/rank_sobol.hpp";

    int parsed_dims = 0;
    Vectors v = generate_vectors(src, parsed_dims);
    if (parsed_dims != NUM_DIMENSIONS) {
        std::fprintf(stderr, "error: parsed %d dimensions, expected %d\n",
                     parsed_dims, NUM_DIMENSIONS);
        return 1;
    }

    static uint32_t table[NUM_SETS][SOBOL_DEPTH][4];
    interleave(v, table);

    // ---- verification: first 64 sets must match the existing 256-dim table ----
    uint32_t old[64][SOBOL_DEPTH][4];
    int n_old = parse_old_table(out, old);
    if (n_old != 64) {
        std::fprintf(stderr, "error: could not parse old table for verification\n");
        return 1;
    }
    long matches = 0, diffs = 0;
    for (int s = 0; s < 64; ++s)
        for (int r = 0; r < SOBOL_DEPTH; ++r)
            for (int q = 0; q < 4; ++q)
                if (table[s][r][q] == old[s][r][q]) ++matches; else ++diffs;
    std::printf("dimensions parsed: %d (need %d)\n", parsed_dims, NUM_DIMENSIONS);
    std::printf("first 64 sets vs existing 256-dim table: %ld match, %ld differ\n",
                matches, diffs);
    if (diffs != 0) {
        std::fprintf(stderr, "error: new table diverges from existing table -- aborting write\n");
        return 1;
    }
    std::printf("OK: new 1024-dim table is backward-compatible with the old 256-dim table.\n");

    // ---- write new rank_sobol.hpp ----
    std::ofstream f(out);
    if (!f) { std::fprintf(stderr, "error: cannot open %s for writing\n", out); return 1; }
    f << "#pragma once\n\n";
    f << "// Reversed-bit Sobol direction numbers (Joe & Kuo, new-joe-kuo-6.21201),\n";
    f << "// [dimension_set][depth][sub].  Dimensions 0..1023 (256 sets).\n";
    f << "// Auto-generated by gen_rev_1024.cpp; the first 256 dimensions are\n";
    f << "// bit-identical to the previous new-joe-kuo-6.256 table.\n\n";
    f << "static const uint32_t db_rev_vectors[256][16][4] = {\n";
    for (int set = 0; set < NUM_SETS; ++set) {
        f << "  {";   // open the [16][4] set (outer brace)
        for (int row = 0; row < SOBOL_DEPTH; ++row) {
            if (row) f << ",";
            f << "{";
            for (int sub = 0; sub < 4; ++sub) {
                if (sub) f << ",";
                char buf[16];
                std::snprintf(buf, sizeof buf, "0x%08x", table[set][row][sub]);
                f << buf;
            }
            f << "}";
        }
        f << "},\n";   // close the [16][4] set
    }
    f << "};\n";
    f.close();

    std::printf("Wrote %s (%d sets)\n", out, NUM_SETS);
    return 0;
}
