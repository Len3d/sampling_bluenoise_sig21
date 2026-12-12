
#include <optimizer.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iomanip>

#include <rank1_4096spp_10d.h>
#include <rank_sobol.hpp>

#include <fstream>
#include <ostream>

/* Generate a floating point value from 'x'
*/
static inline
float binary_to_float(uint32_t x)
{
	double r = double(x) / (1ull << (CHAR_BIT*sizeof(uint32_t)));
	return float(r);
}

//---------------------------------------------------------------------------
// In-memory Owen-scrambled Sobol generation.
//
// Compiled port of sobol_burley/gen_sobol_table.cpp: builds the 32-bit integer
// underlying sobol_burley::sample(m, d, seed = 0) from the embedded reversed-bit
// direction numbers db_rev_vectors (rank_sobol.hpp).  The in-memory table
// m_sobolSeq replaces the external sobol_4096spp_256d.h and produces bit-identical
// values, for m in [0, 2^16) and d in [0, 1024).
//---------------------------------------------------------------------------
static inline uint32_t rev_bits32(uint32_t n) {
    n = ((n & 0x55555555u) << 1) | ((n >> 1) & 0x55555555u);
    n = ((n & 0x33333333u) << 2) | ((n >> 2) & 0x33333333u);
    n = ((n & 0x0f0f0f0fu) << 4) | ((n >> 4) & 0x0f0f0f0fu);
    n = ((n & 0x00ff00ffu) << 8) | ((n >> 8) & 0x00ff00ffu);
    n = (n << 16) | (n >> 16);
    return n;
}

static inline uint32_t hash32(uint32_t n) {
    n ^= 0xe6fe3bebu;  // So zero doesn't map to zero.
    n ^= n >> 16;
    n *= 0x7feb352du;
    n ^= n >> 15;
    n *= 0x846ca68bu;
    n ^= n >> 16;
    return n;
}

static inline uint32_t owen_scramble_rev32(uint32_t n_rev, uint32_t scramble) {
    n_rev ^= n_rev * 0x3d20adeau;
    n_rev += scramble;
    n_rev *= (scramble >> 16) | 1u;
    n_rev ^= n_rev * 0x05526c56u;
    n_rev ^= n_rev * 0x53a22864u;
    return n_rev;
}

static inline uint32_t sobol_rev_dim(uint32_t sample_index_rev, uint32_t dimension) {
    const uint32_t set = (dimension >> 2) & 255u;   // up to 1024 dimensions (256 sets)
    const uint32_t sub = dimension & 0b11u;
    uint32_t sobol = 0u;
    for (int i = 16; i < 32; ++i) {
        const uint32_t mask = 0u - ((sample_index_rev >> i) & 1u);
        sobol ^= mask & db_rev_vectors[set][i - 16][sub];
    }
    return sobol;
}

// The 32-bit integer underlying sobol_burley::sample(m, d, seed = 0), exactly
// as computed by gen_sobol_table.cpp's sample_int().
static inline uint32_t owen_sobol_int(uint32_t m, uint32_t d) {
    const uint32_t shuffled_rev_index =
        owen_scramble_rev32(rev_bits32(m), hash32(0x79c68e4au));
    const uint32_t sobol = sobol_rev_dim(shuffled_rev_index, d);
    static const uint32_t kScrambleConsts[4] = {
        0x912f69bau, 0x174f18abu, 0x691e72cau, 0xb40cc1b8u};
    const uint32_t ds = d >> 2;
    const uint32_t scramble = ds ^ 0u ^ kScrambleConsts[d & 0b11u];
    const uint32_t sobol_owen_rev = owen_scramble_rev32(sobol, hash32(scramble));
    return rev_bits32(sobol_owen_rev);
}

#include <omp.h>


// Constants definition
constexpr int HeavisideCount = 1024;
constexpr int SwapAttemptsDivisor = 2; // Swap attempts count = Pixel count / (2 * swapAttemptsDivisor)
constexpr int WorkGroupCount = PixelCount / (32 * 2 * SwapAttemptsDivisor);

// Ranking-key optimization parameters (Heitz et al. 2019, GPU side).
// RankHeavisideCount is the number of Heaviside integrands used per dimension
// pair; the per-pixel error vectors concatenated over all D/2 pairs therefore
// have length (D/2) * RankHeavisideCount. 128 per pair (H = D/2 * 128 = 1024
// for D=16) is the max-quality setting, matching the scramble stage's heavy
// Heaviside sampling (HeavisideCount = 1024) exactly: the per-pixel error
// vector then has the same length as the scramble energy, giving the smoothest
// well-defined blue-noise energy landscape, at the cost of a slower CPU energy
// recompute (accept a longer precompute).
constexpr int RankHeavisideCount = 128;

// Simulated-annealing schedule for the ranking-key optimization, following the
// paper (temperature-cooled Metropolis acceptance). The swap shader accepts a
// bit exchange if it increases Er, otherwise with probability exp(delta/T). The
// temperature T is adapted each step from the measured acceptance rate so that
// the rate follows a geometric schedule from hot (accept ~half) to cold (accept
// ~3%), which avoids both greedy oscillation and random-walk behavior.
constexpr int RankMaxSteps = 800;            // annealing steps per halving level
constexpr float RankTargetStart = 0.50f;     // initial acceptance-rate target
constexpr float RankTargetEnd = 0.03f;       // final acceptance-rate target
constexpr float RankEarlyStopRate = 0.001f;  // sustained rate below this stops early
constexpr int RankMinSteps = 50;             // never stop before this many steps

Optimizer::Optimizer(int spp, SamplerType type)
    : m_program(buildShaders({PROJECT_ROOT "shaders/optimizer.comp"}, {GL_COMPUTE_SHADER},
                             {{"D", D}, {"MASK_SIZE", MaskSize}})),
      m_scrambles(D * PixelCount), m_spp(spp), m_type(type) {
    LOG << "Initializing the optimizer..." << std::endl;
    if(m_type == SamplerType::OWEN) {
       LOG << "Using Owen + XOR sampler" << std::endl;
    } else if(m_type == SamplerType::RANK1) {
       LOG << "Using Rank1 + CPR sampler" << std::endl;
    } else {
       ERROR << "Unknown sampler" << std::endl;
    }

    m_generator.seed(std::random_device{}());

    if (m_type == SamplerType::OWEN) buildSobolSequence();

    generatePermutationsSSBO();
    generateAtomicCounter();
    setupTextures();
    setupRankingResources();
}

void Optimizer::buildSobolSequence() {
    constexpr uint32_t kSamples = 4096;
    constexpr uint32_t kDims = 1024;
    m_sobolSeq.resize(kSamples);
    for (uint32_t m = 0; m < kSamples; ++m)
        for (uint32_t d = 0; d < kDims; ++d)
            m_sobolSeq[m][d] = owen_sobol_int(m, d);
    LOG << "Precomputed Owen-scrambled Sobol sequence in memory: "
        << kSamples << " x " << kDims << " (replaces sobol_4096spp_256d.h)" << std::endl;
}

void Optimizer::setupRankingResources() {
    // Build the ranking-key swap shader. It only reads the per-pixel neighbor
    // energies (eFirst, eLast) recomputed on the CPU each swap window, so its
    // dispatches stay light.
    m_rankingProgram = buildShaders({PROJECT_ROOT "shaders/ranking.comp"}, {GL_COMPUTE_SHADER},
                                    {{"MASK_SIZE", MaskSize}});

    // SSBOs used by the ranking shader: per-pixel energies (P*2) and the
    // current per-pixel bit (P). Bindings 3-5 are dedicated to ranking
    // (scramble uses 0-1, atomic uses 2).
    glGenBuffers(1, &m_rankEnergiesSSBO);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_rankEnergiesSSBO);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(float) * PixelCount * 2, nullptr, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, m_rankEnergiesSSBO);

    glGenBuffers(1, &m_rankBitsSSBO);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_rankBitsSSBO);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(uint32_t) * PixelCount, nullptr, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, m_rankBitsSSBO);

    // Reuse the scramble permutations buffer (random pixel pairs) at binding 3.
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, m_permutationsSSBO);
}

void Optimizer::freeGLRessources() {
    glDeleteBuffers(1, &m_permutationsSSBO);
    glDeleteBuffers(1, &m_distanceMatrixSSBO);
    glDeleteBuffers(1, &m_atomicCounter);
    glDeleteTextures(1, &m_scramblesIn);
    glDeleteTextures(1, &m_scramblesOut);
    glDeleteTextures(1, &m_displayIn);
    glDeleteTextures(1, &m_displayOut);
    glDeleteProgram(m_program);
    glDeleteProgram(m_rankingProgram);
    glDeleteBuffers(1, &m_rankEnergiesSSBO);
    glDeleteBuffers(1, &m_rankBitsSSBO);
}

void Optimizer::run() const {
    glUseProgram(m_program);

    std::uniform_int_distribution<uint> distribution(0, MaskSize - 1);
    glUniform2i(glGetUniformLocation(m_program, "permutationScramble"), distribution(m_generator), distribution(m_generator));
    glDispatchCompute(WorkGroupCount, 1, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT | GL_ATOMIC_COUNTER_BARRIER_BIT);

    glCopyImageSubData(m_scramblesOut, GL_TEXTURE_2D, 0, 0, 0, 0, m_scramblesIn, GL_TEXTURE_2D, 0, 0, 0, 0, MaskSize,
                       MaskSize, 1);
    glCopyImageSubData(m_displayOut, GL_TEXTURE_2D, 0, 0, 0, 0, m_displayIn, GL_TEXTURE_2D, 0, 0, 0, 0, MaskSize,
                       MaskSize, 1);
}

bool Optimizer::nextDimensions() {
    // Dump the scramble values in a buffer to export them later
    std::vector<GLuint> scrambles(4 * PixelCount);
    glBindTexture(GL_TEXTURE_2D, m_scramblesIn);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT, scrambles.data());

    for(int i = 0; i < PixelCount; ++i) {
        m_scrambles[i * D + m_dimension] = scrambles[4 * i];
        m_scrambles[i * D + m_dimension + 1] = scrambles[4 * i + 1];
    }

    m_dimension += 2;
    if(m_dimension < D) {
        setupTextures();

        return true;
    }

    return false;
}

uint32_t Optimizer::acceptedSwapCount() const {
    GLuint swapCounter;

    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, m_atomicCounter);
    GLuint *ptr = (GLuint *)glMapBufferRange(GL_ATOMIC_COUNTER_BUFFER, 0, sizeof(GLuint), GL_MAP_READ_BIT);
    swapCounter = *ptr;
    glUnmapBuffer(GL_ATOMIC_COUNTER_BUFFER);

    return (uint32_t)swapCounter;
}

GLuint Optimizer::displayTexture() const { return m_displayIn; }

// Source text of the compact dynamic Sobol generator embedded in an exported
// mask.h.  It reproduces the 32-bit integer underlying sobol_burley::sample(m,d,0)
// (the seedable Owen-scrambled Sobol, seed = 0) from the embedded direction
// numbers db_rev_vectors, so no external static table is required and any
// sample index in [0, 2^16) is supported.
static const char *kRankSobolHelpers = R"HLP(
__forceinline uint32_t db_reverse_bits(uint32_t n) {
    n = ((n & 0x55555555u) << 1) | ((n >> 1) & 0x55555555u);
    n = ((n & 0x33333333u) << 2) | ((n >> 2) & 0x33333333u);
    n = ((n & 0x0f0f0f0fu) << 4) | ((n >> 4) & 0x0f0f0f0fu);
    n = ((n & 0x00ff00ffu) << 8) | ((n >> 8) & 0x00ff00ffu);
    n = (n << 16) | (n >> 16);
    return n;
}

__forceinline uint32_t db_hash(uint32_t n) {
    n ^= 0xe6fe3bebu;  // So zero doesn't map to zero.
    n ^= n >> 16;
    n *= 0x7feb352du;
    n ^= n >> 15;
    n *= 0x846ca68bu;
    n ^= n >> 16;
    return n;
}

__forceinline uint32_t db_owen_scramble_rev(uint32_t n_rev, uint32_t scramble) {
    n_rev ^= n_rev * 0x3d20adeau;
    n_rev += scramble;
    n_rev *= (scramble >> 16) | 1u;
    n_rev ^= n_rev * 0x05526c56u;
    n_rev ^= n_rev * 0x53a22864u;
    return n_rev;
}

#define SOBOL_REV_ITERATE(i) \
    mask = 0u - ((sample_index_rev >> i) & 1u);\
    sobol ^= mask & db_rev_vectors[set][i - 16][sub];

__forceinline uint32_t db_sobol_rev(uint32_t sample_index_rev, uint32_t dimension) {
    const uint32_t set = (dimension >> 2) & 255u;   // up to 1024 dimensions (256 sets)
    const uint32_t sub = dimension & 0b11u;
    uint32_t sobol = 0u;
    uint32_t mask;
    // Manual unroll of for loop
    SOBOL_REV_ITERATE(16);
    SOBOL_REV_ITERATE(17);
    SOBOL_REV_ITERATE(18);
    SOBOL_REV_ITERATE(19);
    SOBOL_REV_ITERATE(20);
    SOBOL_REV_ITERATE(21);
    SOBOL_REV_ITERATE(22);
    SOBOL_REV_ITERATE(23);
    SOBOL_REV_ITERATE(24);
    SOBOL_REV_ITERATE(25);
    SOBOL_REV_ITERATE(26);
    SOBOL_REV_ITERATE(27);
    SOBOL_REV_ITERATE(28);
    SOBOL_REV_ITERATE(29);
    SOBOL_REV_ITERATE(30);
    SOBOL_REV_ITERATE(31);
    return sobol;
}

// The 32-bit integer underlying sobol_burley::sample(m, d, seed = 0).
// Valid for any m in [0, 2^16) and d in [0, 1024).
__forceinline uint32_t db_sobol_int(uint32_t m, uint32_t d) {
    const uint32_t shuffled_rev_index =
        db_owen_scramble_rev(db_reverse_bits(m), db_hash(0x79c68e4au));
    const uint32_t sobol = db_sobol_rev(shuffled_rev_index, d);
    static const uint32_t kScrambleConsts[4] = {
        0x912f69bau, 0x174f18abu, 0x691e72cau, 0xb40cc1b8u};
    const uint32_t ds = d >> 2;
    const uint32_t scramble = ds ^ 0u ^ kScrambleConsts[d & 0b11u];
    const uint32_t sobol_owen_rev = db_owen_scramble_rev(sobol, db_hash(scramble));
    return db_reverse_bits(sobol_owen_rev);
}
)HLP";

// Dump the embedded reversed-bit direction numbers into a mask.h as literals.
static void dumpRevVectors(std::ostream &file) {
    file << "static const uint32_t db_rev_vectors[256][16][4] = {\n";
    for (int set = 0; set < 256; ++set) {
        file << "  {";
        for (int row = 0; row < 16; ++row) {
            file << "{";
            for (int sub = 0; sub < 4; ++sub) {
                file << "0x" << std::hex << std::uppercase << std::setfill('0')
                     << std::setw(8) << db_rev_vectors[set][row][sub];
                file << std::dec << (sub == 3 ? "" : ",");
            }
            file << "}" << (row == 15 ? "" : ",");
        }
        file << "}" << (set == 255 ? "" : ",") << "\n";
    }
    file << "};\n\n" << std::dec;
}

void Optimizer::exportMaskAsHeader(const char *filename) const {
    std::ofstream file;
    file.open(filename);

    std::uniform_int_distribution<uint32_t> distribution;

    file << "#pragma once\n\n";
    if(m_type == SamplerType::OWEN) {
      // Self-contained dynamic mask: the Sobol sequence is generated on the fly
      // from the embedded direction numbers, so no sobol_4096spp_256d.h table
      // is needed and any sample index in [0, 2^16) is supported.
      file << "// Auto-generated by the Optimizer. Do not edit.\n"
              "// Self-contained: the per-pixel sample sets are the seedable\n"
              "// Owen-scrambled Sobol sequence (sobol_burley, seed = 0), generated on\n"
              "// the fly from the embedded reversed-bit direction numbers (Joe & Kuo).\n"
              "// No external sobol_4096spp_256d.h table is required.\n\n"
              "#include <cstdint>\n\n";
      dumpRevVectors(file);
      file << kRankSobolHelpers << "\n";
    } else if(m_type == SamplerType::RANK1) {
      file << "#include \"rank1_1024spp_10d.h\"\n\n\n";
    }

    // Dump the scrambling keys
    file << "static const uint32_t scramblingKeys[" << MaskSize << "][" << MaskSize << "][" << D << "] = {\n";
    for(int i = 0; i < MaskSize; ++i) {
        file << "    {";
        for(int j = 0; j < MaskSize; ++j) {
            file << "{";

            int index = D * (i * MaskSize + j);
            for(int d = 0; d < D; ++d) {
                file << m_scrambles[index + d] << 'U';

                if(d != D - 1)
                    file << ", ";
            }
            file << "}";

            if(j != MaskSize - 1)
                file << ", ";
        }
        file << "}";

        if(i != MaskSize - 1)
            file << ",\n";
    }
    file << "\n};\n\n\n";

    // Dump the ranking keys (one uint32 index-xor key per pixel, log2(spp) bits).
    file << "static const uint32_t rankingKeys[" << MaskSize << "][" << MaskSize << "] = {\n";
    for(int i = 0; i < MaskSize; ++i) {
        file << "    {";
        for(int j = 0; j < MaskSize; ++j) {
            file << m_rankingKeys[static_cast<size_t>(i) * MaskSize + j] << 'U';
            if(j != MaskSize - 1)
                file << ", ";
        }
        file << "}";

        if(i != MaskSize - 1)
            file << ",\n";
    }
    file << "\n};\n\n\n";

    // Dump the sampling function (Heitz et al. 2019, Algorithm 1):
    //   m = xor(sampleID, rankingKey) ; sample = xor(sobol_int(m, d), scrambleKey)
    file << "inline float sample_sobol_bluenoise(uint32_t i, uint32_t j, uint32_t sampleID, uint32_t d) {\n";
    file << "    i = i & " << (MaskSize - 1) << ";\n";
    file << "    j = j & " << (MaskSize - 1) << ";\n\n";
    if(m_type == SamplerType::OWEN) {
       // No sampleID cap: db_sobol_int supports any index in [0, 2^16), and the
       // ranking key (< spp) only permutes the sample order within each block.
       // db_sobol_int consumes the full dimension d; only the scramble-key table
       // is indexed mod spp (its last axis is D entries wide).
       file << "    const uint32_t m = sampleID ^ rankingKeys[i][j];\n";
       file << "    const uint32_t sample = db_sobol_int(m, d) ^ scramblingKeys[i][j][d & " << (D - 1) << "];\n\n";
       file << "    return (float)(((double)sample + 0.5) / (double)" << (1ULL << 32) << "ULL);\n";
    } else if(m_type == SamplerType::RANK1) {
       file << "    d = d & " << (D - 1) << ";\n\n";
       file << "    sampleID = sampleID & " << (m_spp - 1) << ";\n\n";
       file << "    uint32_t m = sampleID ^ rankingKeys[i][j];\n";
       file << "    float scramble = float(double(scramblingKeys[i][j][d]) / double(" << (1ULL << 32) << "ULL));\n";
       file << "    float sample = fmodf(rank1_sequence[m][d] + scramble, 1.0f);\n\n";
       file << "    return sample;\n";
    }
    file << "}\n\n";
}

void Optimizer::exportMaskAsTile(const char *filename) const {
    std::ofstream file(filename);
    file << MaskSize << std::endl;
    file << m_spp << std::endl;
    file << D << std::endl;

    for(uint32_t j=0; j<MaskSize; ++j) {
        for(uint32_t i=0; i<MaskSize; ++i) {
            uint32_t index = D * (i * MaskSize + j);
            uint32_t rankKey = m_rankingKeys[static_cast<size_t>(i) * MaskSize + j];
            for(uint32_t k=0; k<uint32_t(m_spp); ++k) {
                uint32_t m = k ^ rankKey;   // ranking key: reorder the sample indices
                for(uint32_t d=0; d<D; ++d) {
                   float sample;
                   if(m_type == SamplerType::OWEN) {
                      sample = binary_to_float(m_sobolSeq[m][d] ^ m_scrambles[index + d]);
                   } else if(m_type == SamplerType::RANK1) {
                      float shift  = binary_to_float(m_scrambles[index + d]);
                      sample = fmodf(rank1_sequence[m][d] + shift, 1.0f);
                   }
                   file << sample << std::endl;
                }
            }
        }
    }
}

void Optimizer::generatePermutationsSSBO() {
    const uint permutationArraySize = PixelCount / SwapAttemptsDivisor;

    std::vector<GLuint> permutations(PixelCount);

    for(uint i = 0; i < PixelCount; ++i)
        permutations[i] = i;

    for(uint i = 0; i < permutationArraySize; ++i) {
        std::uniform_int_distribution<uint> distribution(i, PixelCount - 1);

        std::swap(permutations[i], permutations[distribution(m_generator)]);
    }

    glGenBuffers(1, &m_permutationsSSBO);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_permutationsSSBO);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint) * permutationArraySize, permutations.data(), GL_STATIC_DRAW);

    GLuint blockID = glGetProgramResourceIndex(m_program, GL_SHADER_STORAGE_BLOCK, "SwapData");
    glShaderStorageBlockBinding(m_program, blockID, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_permutationsSSBO);
}

void Optimizer::generateAtomicCounter() {
    GLuint counter = 0;

    glGenBuffers(1, &m_atomicCounter);
    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, m_atomicCounter);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, sizeof(GLuint), &counter, GL_DYNAMIC_READ);
    glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 2, m_atomicCounter);
}

void Optimizer::setupTextures() {
    LOG << "Dimensions " << m_dimension + 1 << " and " << m_dimension + 2 << " out of " << D << ":\n";
    LOG << "Generating the scramble values... " << std::endl;
    std::vector<GLuint> scrambles(4 * PixelCount);

    std::uniform_int_distribution<GLuint> distribution;
    for(int i = 0; i < PixelCount; ++i) {
        scrambles[4 * i] = distribution(m_generator);
        scrambles[4 * i + 1] = distribution(m_generator);
        scrambles[4 * i + 2] = i;  // Index of the sequence to access the distance matrix
        scrambles[4 * i + 3] = 0U; // Padding
    }

    LOG << "Pre-integrating the heavisides and the display gaussian..." << std::endl;
    generateDistanceMatrix(scrambles.data());

    std::vector<GLfloat> result = preintegrateDisplay(scrambles.data());

    // Create the textures if they were never created
    // Else just update their content
    if(m_dimension == 0) {
        m_scramblesIn =
            generateTexture(GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, 0, GL_READ_ONLY, scrambles.data());
        m_scramblesOut =
            generateTexture(GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, 1, GL_WRITE_ONLY, scrambles.data());
        m_displayIn = generateTexture(GL_R32F, GL_RED, GL_FLOAT, 2, GL_READ_ONLY, result.data());
        m_displayOut = generateTexture(GL_R32F, GL_RED, GL_FLOAT, 3, GL_WRITE_ONLY, result.data());
    } else {
        glBindTexture(GL_TEXTURE_2D, m_scramblesIn);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, MaskSize, MaskSize, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT,
                     scrambles.data());
        glBindTexture(GL_TEXTURE_2D, m_scramblesOut);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, MaskSize, MaskSize, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT,
                     scrambles.data());

        glBindTexture(GL_TEXTURE_2D, m_displayIn);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, MaskSize, MaskSize, 0, GL_RED, GL_FLOAT, result.data());
        glBindTexture(GL_TEXTURE_2D, m_displayOut);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, MaskSize, MaskSize, 0, GL_RED, GL_FLOAT, result.data());
    }
}

GLuint Optimizer::generateTexture(GLenum internal_format, GLenum format, GLenum data_type, int image_unit,
                                  GLenum access, const void *data) const {
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, MaskSize, MaskSize, 0, format, data_type, data);

    glBindImageTexture(image_unit, texture, 0, GL_FALSE, 0, access, internal_format);

    return texture;
}

GLfloat squaredL2Norm(GLfloat *v1, GLfloat *v2, int dimension) {
    GLfloat l2sq = 0.f;

    for(int i = 0; i < dimension; ++i) {
        GLfloat diff = v1[i] - v2[i];
        l2sq += diff * diff;
    }

    return l2sq;
}

void Optimizer::generateDistanceMatrix(GLuint *scrambles) {
    std::uniform_real_distribution<GLfloat> distribution;

    // A rotation vector + a point
    std::vector<Heaviside> heavisides(HeavisideCount);

    const float PI = 3.14159265359f;
    for(int i = 0; i < HeavisideCount; ++i) {
        float theta = 2 * PI * distribution(m_generator);

        heavisides[i].nx = std::cos(theta);
        heavisides[i].ny = std::sin(theta);
        heavisides[i].px = distribution(m_generator);
        heavisides[i].py = distribution(m_generator);
    }

    std::vector<float> estimates(PixelCount * HeavisideCount);
    std::vector<GLfloat> distanceMatrix(DistanceMatrixSize);

#pragma omp parallel
    {
#pragma omp for
        for(int i = 0; i < PixelCount; ++i) {
            int scrambleIndex = 4 * i;

            for(int j = 0; j < HeavisideCount; ++j) {
                int index = i * HeavisideCount + j;
                estimates[index] = integrateHeaviside(&scrambles[scrambleIndex], heavisides[j]);
            }
        }


#pragma omp for schedule(dynamic)
        for(int i = 0; i < PixelCount; ++i) {
            for(int j = i; j < PixelCount; ++j) {
                GLuint offset_i = i * HeavisideCount;
                GLuint offset_j = j * HeavisideCount;
                GLfloat distance =
                    squaredL2Norm(estimates.data() + offset_i, estimates.data() + offset_j, HeavisideCount);

                GLuint index = j + i * PixelCount - i * (i + 1) / 2;
                distanceMatrix[index] = distance; 
            }
        }
    }

    // Generate the buffer if it is was not initialized before
    if(m_dimension == 0) {
        glGenBuffers(1, &m_distanceMatrixSSBO);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_distanceMatrixSSBO);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(GLfloat) * DistanceMatrixSize, distanceMatrix.data(),
                     GL_STATIC_DRAW);

        GLuint blockID = glGetProgramResourceIndex(m_program, GL_SHADER_STORAGE_BLOCK, "DistanceData");
        glShaderStorageBlockBinding(m_program, blockID, 1);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, m_distanceMatrixSSBO);
    } else {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_distanceMatrixSSBO);

        GLfloat *buffer = (GLfloat *)glMapBuffer(GL_SHADER_STORAGE_BUFFER, GL_WRITE_ONLY);
        std::memcpy(buffer, distanceMatrix.data(), sizeof(GLfloat) * DistanceMatrixSize);

        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    }
}

std::vector<GLfloat> Optimizer::preintegrateDisplay(GLuint *scrambling) const {
    std::vector<GLfloat> result(PixelCount);

    double variance = 0.0;
    for(int i = 0; i < PixelCount; ++i) {
        double sum = 0.0;

        for(int j = 0; j < m_spp; ++j) {
           float x=0.0f, y=0.0f;
           if(m_type == SamplerType::OWEN) {
              x = binary_to_float(m_sobolSeq[j][m_dimension + 0] ^ scrambling[4 * i + 0]);
              y = binary_to_float(m_sobolSeq[j][m_dimension + 1] ^ scrambling[4 * i + 1]);
           } else if(m_type == SamplerType::RANK1) {
              x = fmodf(rank1_sequence[j][m_dimension + 0] + binary_to_float(scrambling[4 * i + 0]), 1.0f);
              y = fmodf(rank1_sequence[j][m_dimension + 1] + binary_to_float(scrambling[4 * i + 1]), 1.0f);
           }
            sum += std::exp(-x * x - y * y);
        }

        result[i] = float(sum / m_spp - 0.5577462854);
        variance += double(result[i] * result[i]);
    }
    variance /= PixelCount;
    float stddev = float(std::sqrt(variance));

    // Set the standard deviation to 1/4
    for(int i = 0; i < PixelCount; ++i)
        result[i] = result[i] / (4 * stddev) + 0.5f;

    return result;
}

float Optimizer::integrateHeaviside(GLuint scramble[2], Heaviside heavisides) const {
    const double SampleWeight = 1.f / m_spp;

    // Orientation vector
    float n[2] = {heavisides.nx, heavisides.ny};

    float x = heavisides.px;
    float y = heavisides.py;

    double sum = 0.f;
    double sample[2] = {0.0f, 0.0f};
    for(int k = 0; k < m_spp; ++k) {
       if(m_type == SamplerType::OWEN) {
          sample[0] = binary_to_float(m_sobolSeq[k][m_dimension + 0] ^ scramble[0]);
          sample[1] = binary_to_float(m_sobolSeq[k][m_dimension + 1] ^ scramble[1]);
       } else if(m_type == SamplerType::RANK1) {
          sample[0] = fmod(rank1_sequence[k][m_dimension + 0] + binary_to_float(scramble[0]), 1.0);
          sample[1] = fmod(rank1_sequence[k][m_dimension + 1] + binary_to_float(scramble[1]), 1.0);
       }
       double v[2] = {sample[0] - x, sample[1] - y};

       double eval = (v[0] * n[0] + v[1] * n[1] < 0.f ? 1.f : 0.f);

       sum += eval;
    }

    return float(sum * SampleWeight);
}

void Optimizer::optimizeRankingKeys() {
    const int N = m_spp;
    if (N <= 1) {
        m_rankingKeys.assign(PixelCount, 0u);
        return;
    }

    // L = log2(N), the number of ranking bits.
    int L = 0;
    for (int t = N; t > 1; t >>= 1) ++L;

    m_rankingKeys.assign(PixelCount, 0u);

    constexpr int numPairs = D / 2;
    constexpr int RH = RankHeavisideCount; // Heavisides per dimension pair
    // Compile-time length of the per-pixel error vector, so the local energy
    // accumulation arrays below can be sized H (not a hard-coded 128, which
    // overflowed the stack once RankHeavisideCount > 8 made H > 128).
    constexpr size_t H = static_cast<size_t>(numPairs) * RH;
    const float PI = 3.14159265359f;

    // Deterministic Heaviside integrands (oriented normal + phase point).
    std::vector<Heaviside> hs(RH);
    {
        std::mt19937 rng(20240607u);
        std::uniform_real_distribution<float> unif;
        for (auto &h : hs) {
            float th = 2.0f * PI * unif(rng);
            h.nx = std::cos(th);
            h.ny = std::sin(th);
            h.px = unif(rng);
            h.py = unif(rng);
        }
    }

    // Precompute, for every pixel and every dimension pair, the 2D scrambled
    // Sobol point for each sample index m in [0, N): point = sobol[m][d] ^ scramble.
    const size_t npxPairs = static_cast<size_t>(PixelCount) * numPairs;
    std::vector<float> pts(npxPairs * N * 2);
    for (int i = 0; i < PixelCount; ++i) {
        for (int p = 0; p < numPairs; ++p) {
            const uint32_t sx = m_scrambles[static_cast<size_t>(i) * D + 2 * p];
            const uint32_t sy = m_scrambles[static_cast<size_t>(i) * D + 2 * p + 1];
            float *base = &pts[(static_cast<size_t>(i * numPairs + p)) * N * 2];
            for (int m = 0; m < N; ++m) {
                base[2 * m] = binary_to_float(m_sobolSeq[m][2 * p] ^ sx);
                base[2 * m + 1] = binary_to_float(m_sobolSeq[m][2 * p + 1] ^ sy);
            }
        }
    }

    // Per-level error-vector buffers (computed on the CPU).
    std::vector<float> EFirst(PixelCount * H, 0.0f);
    std::vector<float> ELast(PixelCount * H, 0.0f);
    std::vector<float> norms(PixelCount * 2, 0.0f);
    std::vector<uint32_t> bits(PixelCount, 0u);

    // Process each halving level from the coarsest (spp = N/2) to the finest
    // (spp = 1). Bit k of the ranking key decides, at each pixel, whether the
    // first or the last half of the current dyadic block is retained.
    for (int k = L - 1; k >= 0; --k) {
        const int halfSize = 1 << k;
        const float invHalf = 1.0f / float(halfSize);
        const int spp = halfSize; // sample count being optimized at this level

        LOG << "Ranking level: optimizing " << spp << " spp (" << halfSize << " samples per half)..." << std::endl;

        // Evaluate the Heaviside means over the first and last halves of each
        // pixel's current block (higher bits of the ranking key are already set).
#pragma omp parallel for schedule(static)
        for (int i = 0; i < PixelCount; ++i) {
            const uint32_t base = (m_rankingKeys[i] >> (k + 1)) << (k + 1);
            float *ef = &EFirst[static_cast<size_t>(i) * H];
            float *el = &ELast[static_cast<size_t>(i) * H];
            for (int p = 0; p < numPairs; ++p) {
                const float *q = &pts[(static_cast<size_t>(i * numPairs + p)) * N * 2];
                for (int t = 0; t < RH; ++t) {
                    const Heaviside &h = hs[t];
                    float sf = 0.0f, sl = 0.0f;
                    for (int m = 0; m < halfSize; ++m) {
                        const float *a = &q[2 * (base + m)];
                        sf += ((a[0] - h.px) * h.nx + (a[1] - h.py) * h.ny < 0.0f) ? 1.0f : 0.0f;
                        const float *b = &q[2 * (base + halfSize + m)];
                        sl += ((b[0] - h.px) * h.nx + (b[1] - h.py) * h.ny < 0.0f) ? 1.0f : 0.0f;
                    }
                    ef[static_cast<size_t>(p) * RH + t] = sf * invHalf;
                    el[static_cast<size_t>(p) * RH + t] = sl * invHalf;
                }
            }
            double nf = 0.0, nl = 0.0;
            for (size_t q = 0; q < H; ++q) {
                double vf = EFirst[static_cast<size_t>(i) * H + q];
                double vl = ELast[static_cast<size_t>(i) * H + q];
                nf += vf * vf;
                nl += vl * vl;
            }
            norms[2 * i] = float(nf);
            norms[2 * i + 1] = float(nl);
        }

        // Simulated-annealing ranking (Heitz et al. 2019, §2.2). The per-pixel
        // neighbor energies (eFirst, eLast) are recomputed on the CPU each
        // annealing step from the current bit assignment (mirroring how the
        // scramble distance matrix is CPU-precomputed); the GPU swap shader then
        // performs temperature-cooled Metropolis bit-exchange decisions. One
        // dispatch per step keeps the GPU dispatches light and the energy field
        // fresh, which is what lets the annealing converge instead of oscillating.
        const float sigma2 = 2.1f * 2.1f;
        std::vector<float> energies(PixelCount * 2, 0.0f);
        // A bit-exchange move conserves the number of "last-half" pixels, so the
        // split must be initialized balanced (roughly half 1s), as in the paper,
        // for swaps to be able to move energy.
        std::mt19937 bitRng(20240607u ^ (uint32_t(k + 1) * 7919u));
        std::bernoulli_distribution ber(0.5f);
        for (int i = 0; i < PixelCount; ++i) bits[i] = ber(bitRng) ? 1u : 0u;

        glUseProgram(m_rankingProgram);
        const GLint locTemp = glGetUniformLocation(m_rankingProgram, "temperature");
        const GLint locScr  = glGetUniformLocation(m_rankingProgram, "permutationScramble");
        std::uniform_int_distribution<uint> scrambleDist(0, MaskSize - 1);
        const uint32_t totalAttempts = uint32_t(WorkGroupCount) * 32u;
        const float rateStart = RankTargetStart, rateEnd = RankTargetEnd;
        const float lnRateRatio = std::log(rateEnd / rateStart);
        float T = 1.0f; // energies are uploaded normalized (mean |E| = 1), so T~O(1) is a real Metropolis temperature
        int lowRateStreak = 0;
        int steps = 0;

        for (; steps < RankMaxSteps; ++steps) {
            // Recompute each pixel's energy of using the first vs last half
            // against its neighbors' currently-active error vectors.
#pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < PixelCount; ++i) {
                const int cx = i % MaskSize;
                const int cy = i / MaskSize;
                float A = 0.0f, B = 0.0f;
                float S[H] = {0.0f}; // sized to the full error-vector length H
                for (int dy = -6; dy <= 6; ++dy) {
                    for (int dx = -6; dx <= 6; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int jx = (cx + dx + MaskSize) % MaskSize;
                        const int jy = (cy + dy + MaskSize) % MaskSize;
                        const int j = jy * MaskSize + jx;
                        const int ddx = std::min(std::abs(dx), MaskSize - std::abs(dx));
                        const int ddy = std::min(std::abs(dy), MaskSize - std::abs(dy));
                        const float w = std::exp(-static_cast<float>(ddx * ddx + ddy * ddy) / sigma2);
                        const bool bj = bits[j] != 0u;
                        const float *Vj = bj ? &ELast[static_cast<size_t>(j) * H] : &EFirst[static_cast<size_t>(j) * H];
                        const float nn2 = bj ? norms[2 * j + 1] : norms[2 * j];
                        A += w;
                        B += w * nn2;
                        for (size_t q = 0; q < H; ++q) S[q] += w * Vj[q];
                    }
                }
                double dFirst = 0.0, dLast = 0.0;
                const float *ef = &EFirst[static_cast<size_t>(i) * H];
                const float *el = &ELast[static_cast<size_t>(i) * H];
                for (size_t q = 0; q < H; ++q) {
                    dFirst += double(ef[q]) * S[q];
                    dLast += double(el[q]) * S[q];
                }
                energies[2 * i] = float(norms[2 * i] * A + B - 2.0 * dFirst);
                energies[2 * i + 1] = float(norms[2 * i + 1] * A + B - 2.0 * dLast);
            }

            // Normalize the energies to a unit scale before upload so that the
            // Metropolis temperature is meaningful. Raw energies are ~O(100..1e6);
            // with T~0.1, exp(delta/T) was ~0 for any real swap and the annealing
            // silently degenerated into greedy ascent. After dividing by the mean
            // |energy| the swap delta is O(1), so exp(delta/T) is neither 0 (greedy)
            // nor 1 (random walk) and the temperature can genuinely explore.
            double sumAbs = 0.0;
            for (int i = 0; i < PixelCount; ++i)
                sumAbs += std::fabs(energies[2 * i]) + std::fabs(energies[2 * i + 1]);
            float escale = float(sumAbs / (2.0 * PixelCount));
            if (!(escale > 1e-6f)) escale = 1e-6f;
            std::vector<float> upload(PixelCount * 2);
            for (int i = 0; i < PixelCount; ++i) {
                upload[2 * i] = energies[2 * i] / escale;
                upload[2 * i + 1] = energies[2 * i + 1] / escale;
            }

            // Upload the energies and the current bits.
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_rankEnergiesSSBO);
            glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(float) * PixelCount * 2, upload.data(), GL_DYNAMIC_DRAW);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_rankBitsSSBO);
            glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(uint32_t) * PixelCount, bits.data(), GL_DYNAMIC_DRAW);

            // Reset the swap counter for this step.
            glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, m_atomicCounter);
            GLuint *cnt = (GLuint *)glMapBufferRange(GL_ATOMIC_COUNTER_BUFFER, 0, sizeof(GLuint), GL_MAP_WRITE_BIT);
            if (cnt) *cnt = 0u;
            glUnmapBuffer(GL_ATOMIC_COUNTER_BUFFER);

            // One dispatch of Metropolis swaps with the current temperature.
            glUniform2i(locScr, scrambleDist(m_generator), scrambleDist(m_generator));
            glUniform1f(locTemp, T);
            glDispatchCompute(WorkGroupCount, 1, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_ATOMIC_COUNTER_BARRIER_BIT);

            uint32_t accepted = acceptedSwapCount();
            float rate = float(accepted) / float(totalAttempts);

            // Read back the updated bits.
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_rankBitsSSBO);
            GLuint *ptr = (GLuint *)glMapBuffer(GL_SHADER_STORAGE_BUFFER, GL_READ_ONLY);
            if (ptr) {
                std::memcpy(bits.data(), ptr, sizeof(uint32_t) * PixelCount);
                glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
            }

            // Adaptive cooling: drive the acceptance rate toward a geometric
            // target that drops from hot (0.5) to cold (0.03) over the run.
            float target = rateStart * std::exp(lnRateRatio * float(steps) / float(RankMaxSteps - 1));
            if (rate > target) T *= 0.95f; // too hot -> cool
            else               T *= 1.05f; // too cold -> heat
            if (T < 1e-6f) T = 1e-6f;

            // Early stop once acceptance is negligible and temperature is low.
            if (steps >= RankMinSteps && rate < RankEarlyStopRate) {
                if (++lowRateStreak >= 5) { ++steps; break; }
            } else {
                lowRateStreak = 0;
            }

            if ((steps % 20) == 0 || steps == RankMaxSteps - 1)
                LOG << "  spp " << spp << " step " << std::setw(4) << steps
                    << " T=" << std::fixed << std::setprecision(4) << T
                    << " accept=" << std::setprecision(2) << (100.0 * rate) << "%"
                    << std::defaultfloat << std::endl;
        }

        // Final per-level energy and balance statistics.
        double er = 0.0;
        for (int i = 0; i < PixelCount; ++i)
            er += double(bits[i] ? energies[2 * i + 1] : energies[2 * i]);
        int ones = 0;
        for (int i = 0; i < PixelCount; ++i) ones += int(bits[i]);
        LOG << "(level " << spp << " spp: " << steps << " steps, Er=" << std::fixed
            << std::setprecision(6) << er << ", last-half pixels " << ones << "/"
            << PixelCount << ")" << std::defaultfloat << std::endl;

        for (int i = 0; i < PixelCount; ++i) {
            if (bits[i]) m_rankingKeys[i] |= (1u << k);
        }
    }
}
