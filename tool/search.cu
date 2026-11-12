// NeighborSeed-PSSM-SW GPU : protein homology search (seed / ungapped x-drop / gapped SW on CUDA)
// See NOTES.md for the algorithm description.
#include <cuda_runtime.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static double T0;
#define LOG(...) do { fprintf(stderr, "[%7.2fs] ", now() - T0); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } while (0)

static double envd(const char* n, double d) { const char* v = getenv(n); return v ? atof(v) : d; }

// ------------------------------------------------------------------ matrices
static const char* AA = "ARNDCQEGHILKMFPSTWYV";
static const int B62[20][20] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4}};
static const double BG[20] = {0.07805,0.05129,0.04487,0.05364,0.01925,0.04264,0.06295,0.07377,0.02199,0.05142,
                              0.09019,0.05744,0.02243,0.03856,0.05203,0.07120,0.05841,0.01330,0.03216,0.06441};
static const int SCALE = 2;          // integer score units per BLOSUM62 unit
static const int SEP = 31;           // separator code
static uint8_t ENC[256];
static double QIJ[20][20];           // BLOSUM62 implied target frequencies
static double COND[20][20];          // P(b|a)

static void initTables() {
    memset(ENC, 255, 256);
    for (int c = 'A'; c <= 'Z'; c++) { ENC[c] = 20; ENC[c + 32] = 20; }
    for (int i = 0; i < 20; i++) { ENC[(int)AA[i]] = i; ENC[(int)AA[i] + 32] = i; }
    double tot = 0;
    for (int a = 0; a < 20; a++) for (int b = 0; b < 20; b++) { QIJ[a][b] = BG[a] * BG[b] * exp(0.3176 * B62[a][b]); tot += QIJ[a][b]; }
    for (int a = 0; a < 20; a++) for (int b = 0; b < 20; b++) QIJ[a][b] /= tot;
    for (int a = 0; a < 20; a++) { double s = 0; for (int b = 0; b < 20; b++) s += QIJ[a][b]; for (int b = 0; b < 20; b++) COND[a][b] = QIJ[a][b] / s; }
}

// ------------------------------------------------------------------ FASTA
struct Fasta {
    const char* buf = nullptr; size_t size = 0;
    size_t n = 0;
    std::vector<uint64_t> idOff; std::vector<uint32_t> idLen;
    std::vector<uint64_t> off; std::vector<uint32_t> len;
    uint8_t* data = nullptr; uint64_t total = 0;   // data[0]=SEP, each seq followed by SEP
    uint64_t nres = 0;
    std::string id(size_t i) const { return std::string(buf + idOff[i], idLen[i]); }
};

static size_t findRecStart(const char* buf, size_t size, size_t b) {
    if (b == 0 && size > 0 && buf[0] == '>') return 0;
    size_t p = b;
    while (p < size) {
        const char* q = (const char*)memchr(buf + p, '>', size - p);
        if (!q) return size;
        p = q - buf;
        if (p == 0 || buf[p - 1] == '\n') return p;
        p++;
    }
    return size;
}

// Single-pass parallel parser. The encoded sequence of a file range never needs more bytes than the range
// itself, so every thread writes its residues into data[] at (roughly) its own file offsets; the unused bytes
// between thread segments are filled with separators. The file is read exactly once.
static void parseFasta(const char* path, Fasta& F, int threads) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    struct stat st; fstat(fd, &st);
    size_t size = st.st_size;
    F.size = 0;
    if (size == 0) { F.buf = (char*)calloc(8, 1); F.data = (uint8_t*)malloc(1024); memset(F.data, SEP, 1024); F.total = 1; close(fd); return; }
    const char* buf = (const char*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (buf == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
    madvise((void*)buf, size, MADV_SEQUENTIAL);
    close(fd);
    int T = std::max(1, threads);
    if (size < (1u << 20)) T = 1;
    std::vector<size_t> sp(T + 1);
    for (int t = 0; t < T; t++) sp[t] = findRecStart(buf, size, size / T * t);
    sp[T] = size;
    F.data = (uint8_t*)malloc(size + 1024);
    if (!F.data) { fprintf(stderr, "out of memory\n"); exit(1); }
    memset(F.data + size, SEP, 1024);
    if (sp[0] > 0) memset(F.data, SEP, sp[0]);
    struct Rec { uint64_t off; uint32_t len, idLen; };
    std::vector<std::vector<Rec>> recs(T); std::vector<std::vector<char>> idb(T);
    std::vector<uint64_t> nresT(T, 0);
    #pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; t++) {
        size_t p = sp[t], e = sp[t + 1]; if (p >= e) continue;
        size_t relFrom = p; uint64_t c = p, nr = 0;
        F.data[c++] = SEP;
        auto& R = recs[t]; auto& I = idb[t];
        while (p < e) {
            const char* nl = (const char*)memchr(buf + p, '\n', size - p);
            size_t he = nl ? (size_t)(nl - buf) : size;
            size_t ie = p + 1;
            while (ie < he && !isspace((unsigned char)buf[ie])) ie++;
            I.insert(I.end(), buf + p + 1, buf + ie);
            uint32_t idLen = (uint32_t)(ie - p - 1);
            p = nl ? he + 1 : size;
            uint64_t c0 = c;
            while (p < size && buf[p] != '>') {
                const char* le = (const char*)memchr(buf + p, '\n', size - p);
                size_t q = le ? (size_t)(le - buf) : size;
                for (size_t x = p; x < q; x++) { uint8_t v = ENC[(uint8_t)buf[x]]; if (v != 255) F.data[c++] = v; }
                p = q + 1;
            }
            R.push_back(Rec{c0, (uint32_t)(c - c0), idLen}); nr += c - c0;
            F.data[c++] = SEP;
            if (p - relFrom > (256u << 20)) {   // these file pages are never needed again
                size_t a0 = (relFrom + 4095) & ~(size_t)4095, a1 = p & ~(size_t)4095;
                if (a1 > a0) madvise((void*)(buf + a0), a1 - a0, MADV_DONTNEED);
                relFrom = p;
            }
        }
        if (c < e) memset(F.data + c, SEP, e - c);
        nresT[t] = nr;
    }
    std::vector<uint64_t> rb(T + 1, 0), ibb(T + 1, 0);
    F.nres = 0;
    for (int t = 0; t < T; t++) { rb[t + 1] = rb[t] + recs[t].size(); ibb[t + 1] = ibb[t] + idb[t].size(); F.nres += nresT[t]; }
    F.n = rb[T]; F.total = size + 1;
    F.idOff.resize(F.n); F.idLen.resize(F.n); F.off.resize(F.n); F.len.resize(F.n);
    char* pool = (char*)malloc(ibb[T] + 8);
    if (!pool) { fprintf(stderr, "out of memory\n"); exit(1); }
    #pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; t++) {
        uint64_t r = rb[t], ib = ibb[t];
        if (!idb[t].empty()) memcpy(pool + ib, idb[t].data(), idb[t].size());
        for (auto& x : recs[t]) { F.off[r] = x.off; F.len[r] = x.len; F.idOff[r] = ib; F.idLen[r] = x.idLen; ib += x.idLen; r++; }
        std::vector<Rec>().swap(recs[t]); std::vector<char>().swap(idb[t]);
    }
    munmap((void*)buf, size);
    F.buf = pool;
}

// ------------------------------------------------------------------ query set / profiles
struct QSet {
    int nq = 0;
    std::vector<uint32_t> qStart, qLen;   // row index of first residue of each query
    uint64_t rows = 0;
    std::vector<int8_t> prof;             // rows*32, position-major (ungapped extension + seeding)
    std::vector<uint32_t> qidOf;          // rows
    std::vector<uint8_t> mask;            // rows: 1 = not usable for seeding
    std::vector<int8_t> profT;            // per query 21*Lq, letter-major (SW)
    std::vector<int8_t> profTrev;         // same for the reversed query (reverse-null scoring)
    std::vector<uint32_t> profTOff;
    std::vector<int8_t> bias;             // rows: local composition bias offset (score units)
};

static void maskLowComplexity(const uint8_t* s, int L, uint8_t* m) {
    const int W = 12; const double TH = envd("SRCH_SEG", 2.2);
    memset(m, 0, L);
    for (int i = 0; i < L; i++) if (s[i] >= 20) m[i] = 1;
    if (L < W) return;
    int cnt[32]; memset(cnt, 0, sizeof(cnt));
    static double plogp[W + 1];
    static bool init = false;
    #pragma omp critical
    { if (!init) { plogp[0] = 0; for (int i = 1; i <= W; i++) { double p = (double)i / W; plogp[i] = -p * log2(p); } init = true; } }
    for (int i = 0; i < L; i++) {
        cnt[s[i]]++;
        if (i >= W) cnt[s[i - W]]--;
        if (i >= W - 1) {
            double H = 0; for (int a = 0; a < 21; a++) H += plogp[cnt[a]];
            if (H < TH) for (int j = i - W + 1; j <= i; j++) m[j] = 1;
        }
    }
}

static inline int8_t clamp8(int v) { return (int8_t)std::max(-100, std::min(100, v)); }

// initial (BLOSUM62 + local composition bias) profiles
static void buildQSet(const Fasta& Q, QSet& S) {
    int nq = (int)Q.n; S.nq = nq;
    S.qStart.resize(nq); S.qLen.resize(nq); S.profTOff.resize(nq + 1);
    uint64_t r = 1, pt = 0;
    for (int q = 0; q < nq; q++) { S.qStart[q] = (uint32_t)r; S.qLen[q] = Q.len[q]; r += Q.len[q] + 1; S.profTOff[q] = (uint32_t)pt; pt += 21ull * Q.len[q]; }
    S.profTOff[nq] = (uint32_t)pt;
    S.rows = r + 1;
    S.prof.assign(S.rows * 32, (int8_t)-127);
    S.qidOf.assign(S.rows, 0);
    S.mask.assign(S.rows, 1);
    S.profT.assign(pt + 64, 0); S.profTrev.assign(pt + 64, 0);
    S.bias.assign(S.rows, 0);
    double biasScale = envd("SRCH_BIAS", 1.0);
    double biasDead = envd("SRCH_BIASDEAD", 0.25);
    #pragma omp parallel for schedule(dynamic, 64)
    for (int q = 0; q < nq; q++) {
        int L = Q.len[q]; const uint8_t* s = Q.data + Q.off[q]; uint32_t g0 = S.qStart[q];
        maskLowComplexity(s, L, S.mask.data() + g0);
        for (int i = 0; i < L; i++) {
            S.qidOf[g0 + i] = q;
            int8_t* row = &S.prof[(uint64_t)(g0 + i) * 32];
            int a = s[i];
            if (a >= 20) { for (int b = 0; b < 31; b++) row[b] = -SCALE; row[31] = -127; continue; }
            int lo = std::max(0, i - 20), hi = std::min(L, i + 20);
            double sum = 0;
            for (int j = lo; j < hi; j++) if (j != i && s[j] < 20) sum += B62[a][s[j]];
            double d = -sum / (hi - lo);
            for (int b = 0; b < 20; b++) d += BG[b] * B62[a][b];
            if (d > biasDead) d -= biasDead; else if (d < -biasDead) d += biasDead; else d = 0;   // soft threshold
            int bias = (int)lround(SCALE * biasScale * d);
            S.bias[g0 + i] = (int8_t)std::max(-60, std::min(60, bias));
            for (int b = 0; b < 20; b++) row[b] = clamp8(SCALE * B62[a][b] + bias);
            for (int b = 20; b < 31; b++) row[b] = -SCALE;
            row[31] = -127;
        }
    }
}

static void buildProfT(QSet& S) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int q = 0; q < S.nq; q++) {
        int L = S.qLen[q]; uint32_t g0 = S.qStart[q];
        int8_t* pt = &S.profT[S.profTOff[q]];
        int8_t* pr = &S.profTrev[S.profTOff[q]];
        for (int a = 0; a < 21; a++) for (int i = 0; i < L; i++) { int8_t v = S.prof[(uint64_t)(g0 + i) * 32 + a]; pt[(size_t)a * L + i] = v; pr[(size_t)a * L + (L - 1 - i)] = v; }
    }
}

// ------------------------------------------------------------------ seed table
struct SeedTable { int k = 5; int T = 0; uint32_t ncodes = 0; std::vector<uint32_t> koff; std::vector<uint32_t> kent; };

struct EnumCtx { const int8_t* rows[8]; int maxSuf[9]; int k; int T; };
template <class F> static inline void enumRec(const EnumCtx& E, int depth, int score, uint32_t code, F& f) {
    const int8_t* r = E.rows[depth];
    if (depth == E.k - 1) {
        int need = E.T - score;
        for (int a = 0; a < 20; a++) if (r[a] >= need) f(code * 20 + a);
        return;
    }
    int need = E.T - score - E.maxSuf[depth + 1];
    for (int a = 0; a < 20; a++) if (r[a] >= need) enumRec(E, depth + 1, score + r[a], code * 20 + a, f);
}
static inline bool setupEnum(const QSet& S, uint64_t g, int k, int T, EnumCtx& E) {
    for (int x = 0; x < k; x++) if (S.mask[g + x]) return false;
    E.k = k; E.T = T;
    for (int x = 0; x < k; x++) E.rows[x] = &S.prof[(g + x) * 32];
    E.maxSuf[k] = 0;
    for (int x = k - 1; x >= 0; x--) { int m = -127; for (int a = 0; a < 20; a++) m = std::max(m, (int)E.rows[x][a]); E.maxSuf[x] = E.maxSuf[x + 1] + m; }
    return E.maxSuf[0] >= T;
}

// choose (k, T) from exact per-position score distributions (convolutions) on a sample of positions
static void chooseSeed(const QSet& S, double dbRes, double hitBudget, double entBudget, int& kOut, int& TOut, double& expHits, double& expEnt) {
    const int OFFS = 640, R = 1281;
    int kForce = (int)envd("SRCH_K", 0), tForce = (int)envd("SRCH_T", 0);
    uint64_t rows = S.rows;
    uint64_t stride = std::max<uint64_t>(1, rows / 20000);
    int kmin = 3, kmax = 6;
    if (kForce) kmin = kmax = kForce;
    kOut = 0; int candK[8], candT[8]; double candH[8], candE[8]; int ncand = 0;
    for (int k = kmax; k >= kmin; k--) {
        std::vector<double> ph(R, 0.0), pc(R, 0.0);
        double nSeedPos = 0, nSampled = 0;
        #pragma omp parallel
        {
            std::vector<double> lh(R, 0.0), lc(R, 0.0), a(R), b(R), c(R), d(R);
            double ls = 0, lsamp = 0;
            #pragma omp for schedule(dynamic, 256)
            for (uint64_t g = 1; g < rows - k; g++) {
                bool ok = true;
                for (int x = 0; x < k; x++) if (S.mask[g + x]) { ok = false; break; }
                if (!ok) continue;
                ls += 1;
                if (g % stride) continue;
                lsamp += 1;
                std::fill(a.begin(), a.end(), 0.0); std::fill(c.begin(), c.end(), 0.0);
                a[OFFS] = 1; c[OFFS] = 1; int lo = OFFS, hi = OFFS;
                for (int x = 0; x < k; x++) {
                    const int8_t* r = &S.prof[(g + x) * 32];
                    int nlo = std::max(0, lo - 101), nhi = std::min(R - 1, hi + 101);
                    for (int s = nlo; s <= nhi; s++) { b[s] = 0; d[s] = 0; }
                    for (int s = lo; s <= hi; s++) {
                        if (c[s] == 0) continue;
                        for (int aa = 0; aa < 20; aa++) { int t = s + r[aa]; if (t < 0 || t >= R) continue; b[t] += a[s] * BG[aa]; d[t] += c[s]; }
                    }
                    for (int s = nlo; s <= nhi; s++) { a[s] = b[s]; c[s] = d[s]; }
                    lo = nlo; hi = nhi;
                }
                for (int s = lo; s <= hi; s++) { lh[s] += a[s]; lc[s] += c[s]; }
            }
            #pragma omp critical
            { for (int s = 0; s < R; s++) { ph[s] += lh[s]; pc[s] += lc[s]; } nSeedPos += ls; nSampled += lsamp; }
        }
        if (nSampled == 0) continue;
        // suffix sums: P(score >= T)
        for (int s = R - 2; s >= 0; s--) { ph[s] += ph[s + 1]; pc[s] += pc[s + 1]; }
        double f = nSeedPos / nSampled;
        int Tbest = -1;
        for (int s = 0; s < R; s++) {
            double hits = ph[s] * f * dbRes, ent = pc[s] * f;
            if (hits <= hitBudget && ent <= entBudget) { Tbest = s; break; }
        }
        if (tForce) Tbest = tForce + OFFS;
        if (Tbest < 0) continue;
        double hits = ph[Tbest] * f * dbRes, ent = pc[Tbest] * f;
        candK[ncand] = k; candT[ncand] = Tbest - OFFS; candH[ncand] = hits; candE[ncand] = ent; ncand++;
        fprintf(stderr, "    seed option k=%d T=%d expHits=%.3g entries=%.3g\n", k, Tbest - OFFS, hits, ent);
    }
    double mx = 0; for (int i = 0; i < ncand; i++) mx = std::max(mx, candH[i]);
    for (int i = 0; i < ncand; i++) if (candH[i] >= 0.5 * mx) { kOut = candK[i]; TOut = candT[i]; expHits = candH[i]; expEnt = candE[i]; break; }
    if (kOut == 0) { kOut = 3; TOut = 40; expHits = 0; expEnt = 0; }
}

static void buildSeedTable(const QSet& S, int k, int T, SeedTable& ST) {
    ST.k = k; ST.T = T; uint32_t nc = 1; for (int i = 0; i < k; i++) nc *= 20; ST.ncodes = nc;
    std::vector<uint32_t> cnt(nc + 1, 0);
    uint64_t rows = S.rows;
    #pragma omp parallel for schedule(dynamic, 1024)
    for (uint64_t g = 1; g < rows - k; g++) {
        EnumCtx E; if (!setupEnum(S, g, k, T, E)) continue;
        auto f = [&](uint32_t code) { __sync_fetch_and_add(&cnt[code], 1); };
        enumRec(E, 0, 0, 0, f);
    }
    ST.koff.resize(nc + 1);
    uint64_t tot = 0;
    for (uint32_t c = 0; c < nc; c++) { ST.koff[c] = (uint32_t)tot; tot += cnt[c]; cnt[c] = ST.koff[c]; }
    ST.koff[nc] = (uint32_t)tot;
    if (tot >= 0xFFFFFFF0ull) { fprintf(stderr, "seed table too large\n"); exit(1); }
    ST.kent.resize(tot + 1);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (uint64_t g = 1; g < rows - k; g++) {
        EnumCtx E; if (!setupEnum(S, g, k, T, E)) continue;
        auto f = [&](uint32_t code) { uint32_t p = __sync_fetch_and_add(&cnt[code], 1); ST.kent[p] = (uint32_t)g; };
        enumRec(E, 0, 0, 0, f);
    }
}

// ------------------------------------------------------------------ CUDA kernels
#define EMPTYKEY 0xFFFFFFFFFFFFFFFFull

// Kernel 1: seed lookup + ungapped x-drop extension + (query,target) max-score hash insert.
__global__ void seedKernel(const uint8_t* __restrict__ db, uint32_t nPos, int k, uint32_t strip,
                           const uint32_t* __restrict__ koff, const uint32_t* __restrict__ kent,
                           const int8_t* __restrict__ prof, const uint32_t* __restrict__ qidOf,
                           const uint32_t* __restrict__ qStart, const int* __restrict__ thr,
                           const uint32_t* __restrict__ seqStart, uint32_t nSeq, uint32_t tidBase,
                           unsigned long long* hkeys, unsigned long long* hvals, uint64_t hmask,
                           int* overflow, int X, unsigned long long* hitCount) {
    uint64_t g = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t p64 = g * strip;
    if (p64 >= nPos) return;
    uint32_t p = (uint32_t)p64;
    uint32_t pend = (uint32_t)min((uint64_t)nPos, p64 + strip);
    uint32_t e = 0, eend = 0, curp = 0, qp = 0;
    int st = 0, s = 0, best = 0, d = 0;
    const int8_t* pr = prof; const uint8_t* tp = db;
    unsigned long long nh = 0;
    for (;;) {
        if (st == 0) {
            bool done = false;
            while (e == eend) {
                if (p >= pend) { done = true; break; }
                uint32_t code = 0; bool ok = true;
                for (int x = 0; x < k; x++) { uint32_t c = db[p + x]; ok = ok && (c < 20); code = code * 20 + c; }
                if (ok) { e = koff[code]; eend = koff[code + 1]; curp = p; }
                p++;
            }
            if (done) break;
            qp = kent[e++];
            pr = prof + (size_t)qp * 32; tp = db + curp;
            s = 0; best = 0; d = 0; st = 1; nh++;
        }
        int sc = pr[d * 32 + (int)tp[d]];
        s += sc;
        if (s > best) best = s;
        if (best - s > X) {
            if (st == 1) { st = 2; s = best; d = -1; }
            else {
                uint32_t qid = qidOf[qp];
                if (best >= thr[qid]) {
                    uint32_t lo = 0, hi = nSeq;
                    while (hi - lo > 1) { uint32_t mid = (lo + hi) >> 1; if (seqStart[mid] <= curp) lo = mid; else hi = mid; }
                    int diag = (int)(curp - seqStart[lo]) - (int)(qp - qStart[qid]);
                    unsigned long long key = ((unsigned long long)qid << 32) | (unsigned long long)(tidBase + lo);
                    unsigned long long val = ((unsigned long long)(uint32_t)best << 32) | (unsigned long long)(uint32_t)(diag + 0x40000000);
                    uint64_t slot = ((key * 0x9E3779B97F4A7C15ull) >> 24) & hmask;
                    bool okIns = false;
                    for (int probe = 0; probe < 512; probe++) {
                        unsigned long long cur = hkeys[slot];
                        if (cur == EMPTYKEY) cur = atomicCAS(&hkeys[slot], EMPTYKEY, key);
                        if (cur == EMPTYKEY || cur == key) { if (hvals[slot] < val) atomicMax(&hvals[slot], val); okIns = true; break; }
                        slot = (slot + 1) & hmask;
                    }
                    if (!okIns) *overflow = 1;
                }
                st = 0;
            }
        } else {
            d += (st == 1) ? 1 : -1;
        }
    }
    if (hitCount && nh) atomicAdd(hitCount, nh);
}

struct PairJob { uint32_t profOff, Lq, tOff, Lt; int diag, band; };   // band<=0: full DP

// Kernel 2: full Smith-Waterman (affine gaps) score, one thread per (query,target) pair.
// H and E are stored as two unsigned 16-bit halves of one 32-bit word, warp-interleaved.
__global__ void swKernel(const int8_t* __restrict__ profT, const uint8_t* __restrict__ tbuf,
                         const PairJob* __restrict__ jobs, int n, uint32_t* __restrict__ HE, uint32_t wsStride,
                         int* __restrict__ out, int go, int ge) {
    int sIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sIdx >= n) return;
    PairJob jb = jobs[sIdx];
    uint32_t* he = HE + (size_t)(sIdx >> 5) * wsStride + (sIdx & 31);
    int Lq = jb.Lq, Lt = jb.Lt;
    for (int i = 0; i < Lq; i++) he[(size_t)i * 32] = 0;
    int best = 0, bi = 0, bj = 0;
    const int8_t* P = profT + jb.profOff;
    const uint8_t* t = tbuf + jb.tOff;
    int band = jb.band, dg = jb.diag;
    int j0 = 0, j1 = Lt;
    if (band > 0) { j0 = max(0, dg - band); j1 = min(Lt, Lq + dg + band); }
    for (int j = j0; j < j1; j++) {
        const int8_t* row = P + (size_t)t[j] * Lq;
        int i0 = 0, i1 = Lq;
        if (band > 0) { i0 = max(0, j - dg - band); i1 = min(Lq, j - dg + band + 1); }
        int hdiag = (i0 > 0) ? (int)(he[(size_t)(i0 - 1) * 32] & 0xffff) : 0, f = 0;
        if (band > 0 && j == j0) hdiag = 0;
        for (int i = i0; i < i1; i++) {
            uint32_t v = he[(size_t)i * 32];
            int hprev = v & 0xffff, e = v >> 16;
            e = max(max(hprev - go, e - ge), 0);
            int h = max(max(hdiag + (int)row[i], e), f);
            h = min(h, 60000);
            if (h > best) { best = h; bi = i; bj = j; }
            f = max(max(h - go, f - ge), 0);
            hdiag = hprev;
            he[(size_t)i * 32] = (uint32_t)h | ((uint32_t)e << 16);
        }
    }
    out[sIdx * 3] = best; out[sIdx * 3 + 1] = bi; out[sIdx * 3 + 2] = bj;
}

// ------------------------------------------------------------------ search round
struct Cand { uint32_t tid; int32_t us; int32_t diag; int32_t sw; int32_t qe, te; int32_t swr; };

struct Params {
    int threads = 8;
    int X = 28;
    int kcand = 4000;
    double hitBudget = 4e11, entBudget = 6e8;
    int go = 22, ge = 2;      // gap open(first position)= 11+1 in BLOSUM units, extend 1  (x SCALE)
    bool allPairs = false;
};

static void seedStage(const Fasta& D, const QSet& S, const Params& P, std::vector<std::vector<Cand>>& cands) {
    int nq = S.nq;
    cands.assign(nq, {});
    if (P.allPairs) {
        for (int q = 0; q < nq; q++) { cands[q].resize(D.n); for (size_t t = 0; t < D.n; t++) cands[q][t] = Cand{(uint32_t)t, 0, 0, 0, 0, 0, 0}; }
        return;
    }
    int k, T; double eh, ee;
    chooseSeed(S, (double)D.nres, P.hitBudget, P.entBudget, k, T, eh, ee);
    LOG("seed choice: k=%d T=%d expected hits %.3g entries %.3g", k, T, eh, ee);
    SeedTable ST; buildSeedTable(S, k, T, ST);
    LOG("seed table built: %zu entries", ST.kent.size() - 1);
    // thresholds
    std::vector<int> thr(nq);
    const double lamU = 0.3176 / SCALE, Ku = 0.134;
    double epass = envd("SRCH_EPASS", 2.0) * P.kcand;
    int thrFloor = (int)envd("SRCH_THRFLOOR", 22) * SCALE;
    for (int q = 0; q < nq; q++) {
        double v = log(Ku * std::max(1u, S.qLen[q]) * (double)std::max<uint64_t>(1, D.nres) / epass) / lamU;
        thr[q] = std::max(thrFloor, (int)ceil(v));
    }
    // device buffers
    uint32_t *dKoff, *dKent, *dQidOf, *dQStart, *dSeqStart; int8_t* dProf; int* dThr; uint8_t* dDb;
    unsigned long long *dHK, *dHV, *dHitCount; int* dOvf;
    CK(cudaMalloc(&dKoff, ST.koff.size() * 4)); CK(cudaMemcpy(dKoff, ST.koff.data(), ST.koff.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dKent, ST.kent.size() * 4)); CK(cudaMemcpy(dKent, ST.kent.data(), ST.kent.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dProf, S.prof.size())); CK(cudaMemcpy(dProf, S.prof.data(), S.prof.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dQidOf, S.qidOf.size() * 4)); CK(cudaMemcpy(dQidOf, S.qidOf.data(), S.qidOf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dQStart, nq * 4)); CK(cudaMemcpy(dQStart, S.qStart.data(), nq * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dThr, nq * 4));
    CK(cudaMalloc(&dOvf, 4)); CK(cudaMalloc(&dHitCount, 8));
    std::vector<uint32_t>().swap(ST.kent);
    uint64_t chunkRes = (uint64_t)envd("SRCH_CHUNK", 1.0e9);
    uint64_t maxChunkBytes = std::min<uint64_t>(D.total + 64, 3900000000ull);
    CK(cudaMalloc(&dDb, maxChunkBytes + 256));
    // hash table size
    uint64_t want = (uint64_t)nq * std::min<uint64_t>(2ull * P.kcand, D.n) * 3;
    uint64_t hsize = 1 << 20; while (hsize < want && hsize < (1ull << 27)) hsize <<= 1;
    CK(cudaMalloc(&dHK, hsize * 8)); CK(cudaMalloc(&dHV, hsize * 8));
    unsigned long long *hK, *hV;
    bool pinned = true;
    if (cudaMallocHost(&hK, hsize * 8) != cudaSuccess) { pinned = false; hK = nullptr; }
    if (pinned && cudaMallocHost(&hV, hsize * 8) != cudaSuccess) { cudaFreeHost(hK); pinned = false; }
    if (!pinned) {   // fall back to pageable host memory
        cudaGetLastError();
        hK = (unsigned long long*)malloc(hsize * 8); hV = (unsigned long long*)malloc(hsize * 8);
        if (!hK || !hV) { fprintf(stderr, "out of memory\n"); exit(1); }
    }
    size_t maxSeqChunk = D.n + 1;
    CK(cudaMalloc(&dSeqStart, maxSeqChunk * 4));
    std::vector<uint32_t> seqStart;
    unsigned long long totalHits = 0; uint64_t totalPairs = 0;
    int strip = (int)envd("SRCH_STRIP", 8);
    // work list of sequence ranges
    std::vector<std::pair<size_t, size_t>> work;
    {
        size_t a = 0;
        while (a < D.n) {
            size_t b = a; uint64_t res = 0;
            while (b < D.n && (b == a || res + D.len[b] + 1 <= chunkRes) ) { res += D.len[b] + 1; b++; if (res + 2 >= 3800000000ull) break; }
            work.push_back({a, b}); a = b;
        }
        std::reverse(work.begin(), work.end());
    }
    while (!work.empty()) {
        auto [a, b] = work.back(); work.pop_back();
        uint64_t base = D.off[a] - 1;
        uint64_t nPos = D.off[b - 1] + D.len[b - 1] + 1 - base;
        if (nPos + 64 > maxChunkBytes + 200) { fprintf(stderr, "sequence chunk too large\n"); exit(1); }
        CK(cudaMemcpy(dDb, D.data + base, nPos + 64, cudaMemcpyHostToDevice));   // data has 256 SEP pad at end
        // make sure the tail is terminated (bytes past nPos may belong to the next sequence, which is fine: they're valid codes,
        // and extension stops at the SEP at position nPos-1). k-mers starting before nPos-1 never cross a SEP validly.
        seqStart.resize(b - a + 1);
        #pragma omp parallel for
        for (size_t i = a; i < b; i++) seqStart[i - a] = (uint32_t)(D.off[i] - base);
        seqStart[b - a] = (uint32_t)nPos;
        CK(cudaMemcpy(dSeqStart, seqStart.data(), (b - a + 1) * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dThr, thr.data(), nq * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dHK, 0xFF, hsize * 8)); CK(cudaMemset(dHV, 0, hsize * 8));
        CK(cudaMemset(dOvf, 0, 4)); CK(cudaMemset(dHitCount, 0, 8));
        uint64_t nThreads = (nPos + strip - 1) / strip;
        uint32_t blocks = (uint32_t)((nThreads + 255) / 256);
        seedKernel<<<blocks, 256>>>(dDb, (uint32_t)nPos, k, strip, dKoff, dKent, dProf, dQidOf, dQStart, dThr, dSeqStart,
                                    (uint32_t)(b - a), (uint32_t)a, dHK, dHV, hsize - 1, dOvf, P.X, dHitCount);
        CK(cudaGetLastError());
        int ovf = 0; unsigned long long hc = 0;
        CK(cudaMemcpy(&ovf, dOvf, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&hc, dHitCount, 8, cudaMemcpyDeviceToHost));
        totalHits += hc;
        if (ovf && b - a > 1) {
            size_t mid = a + (b - a) / 2;
            work.push_back({mid, b}); work.push_back({a, mid});
            LOG("hash overflow on chunk [%zu,%zu): splitting", a, b);
            continue;
        }
        CK(cudaMemcpy(hK, dHK, hsize * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hV, dHV, hsize * 8, cudaMemcpyDeviceToHost));
        // merge (parallel over query partitions)
        int nt = P.threads;
        std::vector<std::vector<std::pair<uint32_t, Cand>>> tmp(nt);
        #pragma omp parallel num_threads(nt)
        {
            int t = omp_get_thread_num();
            uint64_t lo = hsize * t / nt, hi = hsize * (t + 1) / nt;
            auto& v = tmp[t];
            for (uint64_t i = lo; i < hi; i++) {
                if (hK[i] == EMPTYKEY) continue;
                uint32_t qid = (uint32_t)(hK[i] >> 32), tid = (uint32_t)hK[i];
                v.push_back({qid, Cand{tid, (int32_t)(hV[i] >> 32), (int32_t)((uint32_t)hV[i]) - 0x40000000, 0, 0, 0, 0}});
            }
        }
        for (int t = 0; t < nt; t++) { for (auto& pr : tmp[t]) cands[pr.first].push_back(pr.second); totalPairs += tmp[t].size(); }
        #pragma omp parallel for schedule(dynamic, 16)
        for (int q = 0; q < nq; q++) {
            auto& v = cands[q];
            if ((int)v.size() > 2 * P.kcand) {
                std::nth_element(v.begin(), v.begin() + P.kcand, v.end(), [](const Cand& x, const Cand& y) { return x.us > y.us; });
                v.resize(P.kcand);
                int mn = v[0].us; for (auto& c : v) mn = std::min(mn, c.us);
                thr[q] = std::max(thr[q], mn);
            }
        }
        if (work.size() % 8 == 0) LOG("seed chunk [%zu,%zu) done, hits so far %.3g, pairs %.3g", a, b, (double)totalHits, (double)totalPairs);
    }
    #pragma omp parallel for schedule(dynamic, 16)
    for (int q = 0; q < nq; q++) {
        auto& v = cands[q];
        if ((int)v.size() > P.kcand) {
            std::nth_element(v.begin(), v.begin() + P.kcand, v.end(), [](const Cand& x, const Cand& y) { return x.us > y.us; });
            v.resize(P.kcand);
        }
    }
    LOG("seed stage done: %.4g seed hits, %.4g candidate pairs emitted", (double)totalHits, (double)totalPairs);
    cudaFree(dKoff); cudaFree(dKent); cudaFree(dProf); cudaFree(dQidOf); cudaFree(dQStart); cudaFree(dThr); cudaFree(dOvf); cudaFree(dHitCount);
    cudaFree(dDb); cudaFree(dHK); cudaFree(dHV); cudaFree(dSeqStart);
    if (pinned) { cudaFreeHost(hK); cudaFreeHost(hV); } else { free(hK); free(hV); }
}

struct PairRef { uint32_t q, idx; uint32_t Lq, Lt; };

static void swStage(const Fasta& D, const QSet& S, const Params& P, std::vector<std::vector<Cand>>& cands, bool rev) {
    int nq = S.nq;
    std::vector<PairRef> pairs;
    size_t tot = 0; for (int q = 0; q < nq; q++) tot += cands[q].size();
    pairs.reserve(tot);
    for (int q = 0; q < nq; q++) for (size_t i = 0; i < cands[q].size(); i++) {
        uint32_t Lt = D.len[cands[q][i].tid];
        if (rev) { if (cands[q][i].swr != -1) continue; cands[q][i].swr = 0; if ((double)S.qLen[q] * Lt > envd("SRCH_BANDCELLS", 3e6)) continue; }
        if (S.qLen[q] == 0 || Lt == 0) { cands[q][i].sw = 0; continue; }
        pairs.push_back({(uint32_t)q, (uint32_t)i, S.qLen[q], Lt});
    }
    if (pairs.empty()) return;
    // sort by (Lq, q, Lt)
    #pragma omp parallel
    {
        #pragma omp single
        {
            // simple parallel-ish sort: std::sort is fine for up to ~1e8 elements
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const PairRef& a, const PairRef& b) {
        if (a.Lq != b.Lq) return a.Lq < b.Lq;
        if (a.q != b.q) return a.q < b.q;
        return a.Lt < b.Lt;
    });
    const std::vector<int8_t>& PT = rev ? S.profTrev : S.profT;
    int8_t* dProfT; CK(cudaMalloc(&dProfT, PT.size())); CK(cudaMemcpy(dProfT, PT.data(), PT.size(), cudaMemcpyHostToDevice));
    const uint64_t WS_MAX = (uint64_t)envd("SRCH_WSMAX", 6e9), TB_MAX = 1500000000ull; const size_t NB_MAX = 1 << 20;
    uint32_t* dHE; uint8_t* dT; PairJob* dJobs; int* dOut;
    uint64_t wsAlloc = std::min<uint64_t>(WS_MAX, 0), tbAlloc = 0; size_t nAlloc = 0;
    dHE = nullptr; dT = nullptr; dJobs = nullptr; dOut = nullptr;
    std::vector<PairJob> jobs; std::vector<uint8_t> tbuf; std::vector<int> out;
    const double bandCells = envd("SRCH_BANDCELLS", 3e6); const int bandW = (int)envd("SRCH_BANDW", 400);
    size_t pos = 0; double cells = 0; int nb = 0;
    while (pos < pairs.size()) {
        size_t n = 0; uint64_t tb = 0; uint32_t LqMax = 0;
        while (pos + n < pairs.size() && n < NB_MAX) {
            const PairRef& pr = pairs[pos + n];
            uint64_t ws = (uint64_t)((n + 1 + 31) / 32) * 32 * pr.Lq * 4;
            if (n > 0 && (ws > WS_MAX || tb + pr.Lt > TB_MAX)) break;
            LqMax = pr.Lq; tb += pr.Lt; n++;
        }
        jobs.resize(n); if (tbuf.size() < tb + 64) tbuf.resize(tb + 64); out.resize(n * 3);
        uint64_t o = 0;
        for (size_t i = 0; i < n; i++) {
            const PairRef& pr = pairs[pos + i];
            const Cand& cc = cands[pr.q][pr.idx];
            int band = 0, dg = 0;
            if (!rev && (double)pr.Lq * pr.Lt > bandCells) { band = bandW; dg = (cc.sw > 0) ? (cc.te - cc.qe) : cc.diag; }
            jobs[i] = PairJob{S.profTOff[pr.q], pr.Lq, (uint32_t)o, pr.Lt, dg, band}; o += pr.Lt;
            cells += band ? (double)std::min<double>(pr.Lt, pr.Lq + 2.0 * band) * std::min<double>(pr.Lq, 2.0 * band + 1) : (double)pr.Lq * pr.Lt;
        }
        #pragma omp parallel for schedule(static, 4096)
        for (size_t i = 0; i < n; i++) {
            const PairRef& pr = pairs[pos + i];
            memcpy(&tbuf[jobs[i].tOff], D.data + D.off[cands[pr.q][pr.idx].tid], pr.Lt);
        }
        uint64_t ws = (uint64_t)((n + 31) / 32) * 32 * LqMax * 4;
        if (ws > wsAlloc) { if (dHE) cudaFree(dHE); wsAlloc = std::max<uint64_t>(ws, std::min<uint64_t>(WS_MAX, 2 * ws)); CK(cudaMalloc(&dHE, wsAlloc)); }
        if (tb + 64 > tbAlloc) { if (dT) cudaFree(dT); tbAlloc = std::max<uint64_t>(tb + 64, std::min<uint64_t>(TB_MAX + 64, 2 * tb)); CK(cudaMalloc(&dT, tbAlloc)); }
        if (n > nAlloc) { if (dJobs) { cudaFree(dJobs); cudaFree(dOut); } nAlloc = std::max(n, std::min(NB_MAX, 2 * n)); CK(cudaMalloc(&dJobs, nAlloc * sizeof(PairJob))); CK(cudaMalloc(&dOut, nAlloc * 12)); }
        CK(cudaMemcpy(dT, tbuf.data(), tb, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dJobs, jobs.data(), n * sizeof(PairJob), cudaMemcpyHostToDevice));
        swKernel<<<(unsigned)((n + 127) / 128), 128>>>(dProfT, dT, dJobs, (int)n, dHE, LqMax * 32, dOut, P.go, P.ge);
        CK(cudaGetLastError());
        CK(cudaMemcpy(out.data(), dOut, n * 12, cudaMemcpyDeviceToHost));
        #pragma omp parallel for schedule(static, 4096)
        for (size_t i = 0; i < n; i++) {
            const PairRef& pr = pairs[pos + i];
            Cand& c = cands[pr.q][pr.idx];
            if (rev) c.swr = out[i * 3]; else { c.sw = out[i * 3]; c.qe = out[i * 3 + 1]; c.te = out[i * 3 + 2]; c.swr = 0; }
        }
        pos += n; nb++;
    }
    LOG("SW stage (%s) done: %zu pairs, %.4g cells, %d batches", rev ? "reverse-null" : "forward", pairs.size(), cells, nb);
    cudaFree(dProfT); if (dHE) cudaFree(dHE); if (dT) cudaFree(dT); if (dJobs) { cudaFree(dJobs); cudaFree(dOut); }
}


// ------------------------------------------------------------------ PSSM construction (CPU)
// Banded SW with traceback ending at (qe,te); fills aln[i] = target residue aligned to query position i
// (255 = not aligned, 254 = deletion in target). Returns false if the band could not reproduce the score.
static bool tracebackAlign(const int8_t* prof, int Lq, const uint8_t* t, int Lt, int qe, int te, int score, int go, int ge,
                           int B, std::vector<uint8_t>& tb, std::vector<int>& buf, uint8_t* aln, int& qsOut) {
    const int NEG = -1000000;
    int W = 2 * B + 1, d0 = te - qe;
    size_t need = (size_t)(qe + 1) * W;
    if (tb.size() < need) tb.resize(need);
    if ((int)buf.size() < 4 * (W + 2)) buf.resize(4 * (W + 2));
    int* Hp = buf.data(); int* Fp = Hp + W + 2; int* Hc = Fp + W + 2; int* Fc = Hc + W + 2;
    for (int b = 0; b <= W; b++) { Hp[b] = 0; Fp[b] = NEG; }
    int hEnd = -1;
    for (int i = 0; i <= qe; i++) {
        int jlo = i + d0 - B;
        const int8_t* row = prof + (size_t)i * 32;
        uint8_t* tbr = &tb[(size_t)i * W];
        int E = NEG;
        for (int b = 0; b < W; b++) {
            int j = jlo + b;
            if (j < 0 || j > te) { Hc[b] = 0; Fc[b] = NEG; E = NEG; tbr[b] = 0; continue; }
            int upH = (b + 1 < W) ? Hp[b + 1] : 0, upF = (b + 1 < W) ? Fp[b + 1] : NEG;
            if (b + 1 >= W || i == 0) { upH = 0; upF = NEG; }
            int f1 = upH - go, f2 = upF - ge; int F = f1; uint8_t fl = 0;
            if (f2 > f1) { F = f2; fl |= 8; }
            if (i == 0 || b + 1 >= W) F = NEG;
            int leftH = (b > 0) ? Hc[b - 1] : 0;
            int e1 = leftH - go, e2 = E - ge;
            if (e2 > e1) { E = e2; fl |= 4; } else E = e1;
            if (b == 0) E = NEG;
            int h = ((i > 0) ? Hp[b] : 0) + row[t[j]]; uint8_t src = 1;
            if (E > h) { h = E; src = 2; }
            if (F > h) { h = F; src = 3; }
            if (h <= 0) { h = 0; src = 0; }
            Hc[b] = h; Fc[b] = F; tbr[b] = fl | src;
            if (i == qe && j == te) hEnd = h;
        }
        std::swap(Hp, Hc); std::swap(Fp, Fc);
    }
    if (hEnd != score) return false;
    int i = qe, j = te, state = 0;
    while (i >= 0 && j >= 0) {
        int b = j - (i + d0 - B);
        if (b < 0 || b >= W) break;
        uint8_t f = tb[(size_t)i * W + b];
        if (state == 0) {
            int src = f & 3;
            if (src == 0) break;
            if (src == 1) { aln[i] = t[j]; i--; j--; }
            else if (src == 2) state = 1; else state = 2;
        } else if (state == 1) { bool ext = f & 4; j--; if (!ext) state = 0; }
        else { bool ext = f & 8; aln[i] = 254; i--; if (!ext) state = 0; }
    }
    qsOut = i + 1;
    return true;
}

struct PssmParams { double eIncl = 1e-3; int maxSeqs = 300; double beta = 10.0; int go = 22, ge = 2; double biasKeep = 1.0; };

// Build PSSM rows for all queries from the current round's hits and write them into Snew.prof.
static void buildPSSMs(const Fasta& Q, const Fasta& D, const QSet& S, QSet& Snew, const std::vector<std::vector<Cand>>& cands,
                       const std::vector<std::vector<double>>& bitsAll, const PssmParams& PP, double& avgIncl) {
    int nq = S.nq;
    const double lamU = 0.3176;
    double totIncl = 0;
    #pragma omp parallel
    {
        std::vector<uint8_t> tb; std::vector<int> buf; std::vector<uint8_t> msa; std::vector<int> order;
        std::vector<double> w; double lIncl = 0;
        #pragma omp for schedule(dynamic, 4)
        for (int q = 0; q < nq; q++) {
            int L = S.qLen[q]; if (L == 0) continue;
            const uint8_t* qs = Q.data + Q.off[q];
            const auto& v = cands[q]; const auto& bits = bitsAll[q];
            double space = (double)L * (double)D.nres;
            double bitsMin = log2(space / PP.eIncl);
            order.clear();
            for (size_t i = 0; i < v.size(); i++) if (v[i].sw > 0 && bits[i] >= bitsMin) order.push_back((int)i);
            if (order.empty()) continue;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return bits[a] > bits[b]; });
            int nsel = (int)order.size();
            std::vector<int> sel;
            if (nsel > PP.maxSeqs) { for (int x = 0; x < PP.maxSeqs; x++) sel.push_back(order[(size_t)x * nsel / PP.maxSeqs]); }
            else sel = order;
            msa.assign((size_t)(sel.size() + 1) * L, 255);
            for (int i = 0; i < L; i++) msa[i] = qs[i] < 20 ? qs[i] : 255;
            int nrow = 1;
            const int8_t* prof = &S.prof[(uint64_t)S.qStart[q] * 32];
            for (int idx : sel) {
                const Cand& c = v[idx];
                const uint8_t* t = D.data + D.off[c.tid]; int Lt = D.len[c.tid];
                if (Lt == L && memcmp(t, qs, L) == 0) continue;
                uint8_t* aln = &msa[(size_t)nrow * L];
                bool ok = false; int qsPos = 0;
                for (int B = 48; ; B *= 4) {
                    int Bc = std::min(B, std::max(L, Lt));
                    if ((double)(c.qe + 1) * (2 * Bc + 1) > 3e8) break;
                    memset(aln, 255, L);
                    ok = tracebackAlign(prof, L, t, Lt, c.qe, c.te, c.sw, PP.go, PP.ge, Bc, tb, buf, aln, qsPos);
                    if (ok || Bc >= std::max(L, Lt)) break;
                }
                if (!ok) { memset(aln, 255, L); continue; }
                for (int i = 0; i < L; i++) if (aln[i] == 20) aln[i] = 255;   // X: treat as unaligned
                nrow++;
            }
            if (nrow <= 1) continue;
            lIncl += nrow - 1;
            // Henikoff position-based weights
            w.assign(nrow, 0.0);
            std::vector<int> ncols(nrow, 0);
            std::vector<float> kcol(L, 1.0f);
            for (int i = 0; i < L; i++) {
                int cnt[20] = {0}; int kk = 0;
                for (int s = 0; s < nrow; s++) { uint8_t a = msa[(size_t)s * L + i]; if (a < 20) { if (cnt[a]++ == 0) kk++; } }
                kcol[i] = (float)std::max(1, kk);
                if (kk == 0) continue;
                for (int s = 0; s < nrow; s++) { uint8_t a = msa[(size_t)s * L + i]; if (a < 20) { w[s] += 1.0 / (kk * cnt[a]); ncols[s]++; } }
            }
            for (int s = 0; s < nrow; s++) w[s] = ncols[s] ? w[s] / ncols[s] : 0.0;
            uint32_t g0 = S.qStart[q];
            for (int i = 0; i < L; i++) {
                int8_t* row = &Snew.prof[(uint64_t)(g0 + i) * 32];
                if (qs[i] >= 20) continue;
                double f[20] = {0}; double wsum = 0; int nali = 0;
                for (int s = 0; s < nrow; s++) { uint8_t a = msa[(size_t)s * L + i]; if (a < 20) { f[a] += w[s]; wsum += w[s]; nali++; } }
                if (nali <= 1 || wsum <= 0) continue;   // keep the existing (BLOSUM) row
                for (int a = 0; a < 20; a++) f[a] /= wsum;
                // local average of distinct-residue counts
                int lo = std::max(0, i - 10), hi = std::min(L, i + 11); double nc = 0;
                for (int j = lo; j < hi; j++) nc += kcol[j];
                nc /= (hi - lo);
                double alpha = std::max(0.0, nc - 1.0);
                int bias = (int)lround(PP.biasKeep * S.bias[g0 + i]);
                for (int a = 0; a < 20; a++) {
                    double g = 0; for (int b = 0; b < 20; b++) g += f[b] * COND[b][a];
                    double Qa = (alpha * f[a] + PP.beta * g) / (alpha + PP.beta);
                    double sc = log(Qa / BG[a]) / lamU;
                    row[a] = clamp8((int)lround(SCALE * sc) + bias);
                }
            }
        }
        #pragma omp critical
        totIncl += lIncl;
    }
    avgIncl = totIncl / std::max(1, nq);
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
    T0 = now();
    if (argc < 5) { fprintf(stderr, "usage: %s queries.faa db.faa out.tsv threads\n", argv[0]); return 1; }
    int threads = std::max(1, atoi(argv[4]));
    omp_set_num_threads(threads);
    initTables();
    Fasta Q, D;
    parseFasta(argv[1], Q, threads);
    parseFasta(argv[2], D, threads);
    LOG("parsed %zu queries (%llu res), %zu db seqs (%llu res)", Q.n, (unsigned long long)Q.nres, D.n, (unsigned long long)D.nres);
    FILE* fo = fopen(argv[3], "w");
    if (!fo) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    if (Q.n == 0 || D.n == 0) { fclose(fo); return 0; }
    CK(cudaSetDevice(0));
    Params P; P.threads = threads;
    P.X = (int)envd("SRCH_X", 10) * SCALE;
    // ---- size-dependent policy (all overridable through SRCH_* environment variables)
    double cells = (double)Q.nres * (double)D.nres;
    bool smallDb = cells <= 5e13;
    P.kcand = (int)envd("SRCH_KCAND", smallDb ? 2000 : 4000);
    P.hitBudget = envd("SRCH_HITS", std::max(1e8, std::min(envd("SRCH_HMAX", 6e11), 1e-3 * cells)));
    P.entBudget = envd("SRCH_ENT", std::min(1.0e9, 160.0 * (double)Q.nres + 1e7));
    int defRounds = smallDb ? 4 : 2;
    P.allPairs = envd("SRCH_ALLPAIRS", 0) != 0;
    QSet S; buildQSet(Q, S); buildProfT(S);
    LOG("query profiles built");
    const double lamG = 0.267 / SCALE, lnK = log(0.041);
    double lenAlpha = envd("SRCH_LENALPHA", smallDb ? 2.5 : 1.5);
    double evCut = envd("SRCH_EVALUE", 10);
    int maxHits = (int)envd("SRCH_MAXHITS", 4000);
    int rounds = (int)envd("SRCH_ROUNDS", defRounds);
    bool reseed = envd("SRCH_RESEED", 1) != 0;
    double avgLen = (double)D.nres / D.n;
    int nq = S.nq;
    PssmParams PP; PP.eIncl = envd("SRCH_EINCL", 1e-2); PP.maxSeqs = (int)envd("SRCH_MAXSEQS", 300); PP.beta = envd("SRCH_BETA", 10.0);
    PP.go = P.go; PP.ge = P.ge; PP.biasKeep = envd("SRCH_BIASKEEP", 1.0);
    std::vector<std::vector<Cand>> cands;
    std::vector<std::vector<double>> bitsAll(nq);
    struct Incl { uint32_t tid; int round; float bits; };
    std::vector<std::vector<Incl>> incl(nq);     // per query, sorted by tid: first round in which a hit became significant
    int blockMode = (int)envd("SRCH_BLOCK", 2);   // 0: last-round scores, 1: blocks by inclusion round, 2: score at first inclusion
    bool blockOrder = blockMode != 0;
    double revW = envd("SRCH_REVW", 0.0), revMargin = envd("SRCH_REVMARGIN", 3.0), revE = envd("SRCH_REVE", 100.0);
    auto computeBits = [&]() {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int q = 0; q < nq; q++) {
            auto& v = cands[q]; auto& b = bitsAll[q]; b.resize(v.size());
            for (size_t i = 0; i < v.size(); i++) {
                double Lt = std::max(1.0, (double)D.len[v[i].tid]);
                double bits = (lamG * v[i].sw - lnK) / M_LN2;
                bits -= lenAlpha * log2(Lt / avgLen);
                if (v[i].swr > 0) {
                    double br = (lamG * v[i].swr - lnK) / M_LN2;
                    double b0 = log2(std::max(1.0, (double)S.qLen[q]) * Lt) + revMargin;
                    if (br > b0) bits -= revW * (br - b0);
                }
                b[i] = bits;
            }
        }
    };
    // forward SW for all candidates, then reverse-query (null) SW for the potentially reportable ones
    auto scoreRound = [&]() {
        swStage(D, S, P, cands, false);
        computeBits();
        if (revW > 0) {
            #pragma omp parallel for schedule(dynamic, 16)
            for (int q = 0; q < nq; q++) {
                auto& v = cands[q];
                double bitsMin = log2((double)std::max(1u, S.qLen[q]) * (double)D.nres / revE);
                for (size_t i = 0; i < v.size(); i++) if (v[i].sw > 0 && bitsAll[q][i] >= bitsMin) v[i].swr = -1;
            }
            swStage(D, S, P, cands, true);
            computeBits();
        }
    };
    for (int round = 1; round <= rounds; round++) {
        if (round == 1) {
            seedStage(D, S, P, cands);
        } else {
            std::vector<std::vector<Cand>> prev; prev.swap(cands);
            if (reseed && !P.allPairs) {
                seedStage(D, S, P, cands);
                // union with the previous round's best candidates (top kcand by score)
                #pragma omp parallel for schedule(dynamic, 16)
                for (int q = 0; q < nq; q++) {
                    auto& v = cands[q]; size_t n0 = v.size();
                    std::vector<uint32_t> have(n0); for (size_t i = 0; i < n0; i++) have[i] = v[i].tid;
                    std::sort(have.begin(), have.end());
                    auto& pv = prev[q]; auto& pb = bitsAll[q];
                    std::vector<uint32_t> ord(pv.size()); for (size_t i = 0; i < ord.size(); i++) ord[i] = (uint32_t)i;
                    if ((int)ord.size() > P.kcand) {
                        std::nth_element(ord.begin(), ord.begin() + P.kcand, ord.end(), [&](uint32_t a, uint32_t b) { return pb[a] > pb[b]; });
                        ord.resize(P.kcand);
                    }
                    for (uint32_t i : ord) { const Cand& c = pv[i]; if (c.sw > 0 && !std::binary_search(have.begin(), have.end(), c.tid)) v.push_back(c); }
                }
            } else cands.swap(prev);
        }
        scoreRound();
        if (blockOrder) {
            #pragma omp parallel for schedule(dynamic, 16)
            for (int q = 0; q < nq; q++) {
                auto& v = cands[q]; auto& in = incl[q];
                double bitsMin = log2((double)std::max(1u, S.qLen[q]) * (double)D.nres / PP.eIncl);
                size_t n0 = in.size();
                for (size_t i = 0; i < v.size(); i++) {
                    if (v[i].sw <= 0 || bitsAll[q][i] < bitsMin) continue;
                    uint32_t tid = v[i].tid;
                    auto it = std::lower_bound(in.begin(), in.begin() + n0, tid, [](const Incl& a, uint32_t t) { return a.tid < t; });
                    if (it != in.begin() + n0 && it->tid == tid) continue;
                    in.push_back(Incl{tid, round, (float)bitsAll[q][i]});
                }
                std::sort(in.begin(), in.end(), [](const Incl& a, const Incl& b) { return a.tid < b.tid; });
            }
        }
        LOG("round %d scored", round);
        if (round < rounds) {
            QSet S2 = S; double avgIncl = 0;
            buildPSSMs(Q, D, S, S2, cands, bitsAll, PP, avgIncl);
            S.prof.swap(S2.prof);
            buildProfT(S);
            LOG("PSSMs built (avg %.1f sequences per query)", avgIncl);
        }
    }
    // ---------------- output
    std::vector<std::string> outs(nq);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int q = 0; q < nq; q++) {
        auto& v = cands[q]; auto& in = incl[q];
        struct R { int round; double bits; uint32_t tid; };
        std::vector<R> r; r.reserve(v.size() + in.size());
        for (auto& x : in) r.push_back({x.round, (double)x.bits, x.tid});
        for (size_t i = 0; i < v.size(); i++) {
            if (v[i].sw <= 0) continue;
            uint32_t tid = v[i].tid;
            auto it = std::lower_bound(in.begin(), in.end(), tid, [](const Incl& a, uint32_t t) { return a.tid < t; });
            if (it != in.end() && it->tid == tid) continue;
            r.push_back({rounds + 1, bitsAll[q][i], tid});
        }
        std::sort(r.begin(), r.end(), [&](const R& a, const R& b) {
            if (blockMode == 1 && a.round != b.round) return a.round < b.round;
            return a.bits > b.bits || (a.bits == b.bits && a.tid < b.tid); });
        if ((int)r.size() > maxHits) r.resize(maxHits);
        std::string& o = outs[q];
        std::string qn = Q.id(q);
        char line[256];
        double space = (double)std::max(1u, S.qLen[q]) * (double)D.nres;
        double prev = 1e30;
        for (auto& x : r) {
            if (x.round > rounds && space * pow(2.0, -x.bits) > evCut) break;
            double b = std::min(x.bits, prev - 0.001);   // keep the reported score non-increasing across blocks
            prev = b;
            double ev = space * pow(2.0, -b);
            o += qn; o += '\t'; o.append(D.buf + D.idOff[x.tid], D.idLen[x.tid]);
            int n = snprintf(line, sizeof(line), "\t%.3g\t%.3f\n", ev, b);
            o.append(line, n);
        }
    }
    for (int q = 0; q < nq; q++) fwrite(outs[q].data(), 1, outs[q].size(), fo);
    fclose(fo);
    LOG("done");
    return 0;
}
