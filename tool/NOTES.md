# NeighborSeed-PSSM-SW-GPU

Iterative (profile) protein homology search. Seeding, ungapped x-drop
extension and gapped Smith-Waterman all run on the GPU (CUDA device 0); the
CPU parses FASTA, builds the query-side seed table, builds PSSMs from the
hits of the previous round and writes the output.

Entry point: `run.sh <queries.faa> <db.faa> <out.tsv> <threads>`; `build.sh`
compiles `search.cu` with `nvcc` into `bin/nsearch`. Single source file, no
third-party code, no index files on disk.

## Algorithm

Scores are integers in units of 1/2 BLOSUM62 unit (BLOSUM62 x 2); gap open 11,
extend 1 (first gap position costs 12 BLOSUM units).

1. **FASTA parsing (CPU, multi-threaded, single pass).** Files are mmap'ed
   and split in byte ranges per thread; each thread encodes its range to
   1 byte/residue directly at its own file offsets of the output array
   (encoded data is never longer than the text; gaps become separators), so
   the file is read exactly once and consumed pages are released. Ids are
   copied to a compact pool.
2. **Query profiles (CPU).** Each query position gets a 32-column int8 score
   row: BLOSUM62 row of the residue plus a local composition-bias offset
   (window of +-20 residues, the MMseqs2-style correction: background
   expectation minus mean score to the neighbours; soft-thresholded by 0.25).
   Low-complexity query windows (12-residue window entropy < 2.2 bits) are
   excluded from seeding only.
3. **Query-side neighbourhood seed table (CPU).** For every query k-mer
   position all database k-mers whose profile score reaches a threshold T are
   enumerated (branch-and-bound DFS over the profile rows, BLAST-style
   neighbourhood words, but derived from the position-specific rows so the
   same code serves PSSM rounds). They are stored as a CSR table
   `k-mer code -> list of query positions`. k (3..6) and T are chosen
   automatically from exact per-position score distributions (convolution of
   the k row distributions on a sample of positions) so that the expected
   number of seed hits fits a hit budget (`1e-3 x query residues x db
   residues`, capped at 6e11 per round) and the table fits an entry budget.
4. **Seed + ungapped extension kernel (CUDA, `seedKernel`).** The database
   is streamed through the GPU in chunks of ~1e9 residues. Each thread scans a
   strip of 8 database positions; for every position it looks up the k-mer in
   the seed table and, for every listed query position, runs an ungapped
   x-drop extension (X = 10 BLOSUM units) in both directions directly against
   the int8 profile rows. The loop is flattened into a per-thread state
   machine so all lanes of a warp spend their time in the extension step.
   Extensions scoring above a per-query threshold (Karlin-Altschul ungapped
   statistics, expected ~2 x candidate budget random passes) are inserted
   into a GPU open-addressing hash table keyed by (query, target) with
   `atomicCAS` / `atomicMax`, keeping the best ungapped score and diagonal
   per pair. The table is downloaded after each chunk; the CPU keeps the
   best `kcand` candidates per query (2000 for small searches, 4000
   otherwise) and raises the per-query threshold for the following chunks.
   Hash overflow splits the chunk and retries.
5. **Gapped Smith-Waterman kernel (CUDA, `swKernel`).** Every candidate pair
   gets a full affine-gap local alignment score against the query profile
   (letter-major layout): one GPU thread per pair, H and E packed as two
   unsigned 16-bit halves of one 32-bit word, working memory interleaved per
   warp so loads/stores are coalesced; pairs sorted by (query length, query,
   target length) so warps are balanced. Pairs above 3e6 cells are computed
   in a +-400 band around the seed / previous-round diagonal. Returns score
   and end coordinates.
6. **Scoring.** bits = (lambda S - ln K)/ln 2 with gapped BLOSUM62 11/1
   parameters (lambda 0.267, K 0.041), minus alpha x log2(target length /
   mean target length), so long targets need more score. alpha = 1 is the
   per-target E-value ranking of Karlin-Altschul theory; development data
   preferred a stronger penalty, so alpha = 2.5 for small searches and 1.5
   for large ones (see measurements). E-value = query length x db residues
   x 2^-bits (reported bitscore is this adjusted score).
7. **Profile iteration (CPU + the same GPU kernels).** Hits with
   E <= 1e-2 are aligned to the query with a banded traceback SW on the CPU
   (band around the GPU end point, widened until the GPU score is
   reproduced), up to 300 hits per query (stratified over the score range).
   A PSSM is built PSI-BLAST style: Henikoff position-based sequence weights,
   observed frequencies mixed with BLOSUM62-derived pseudocounts
   (alpha = locally averaged number of distinct residues - 1, beta = 10),
   log-odds in the same integer units, plus the original bias offset. The
   next round repeats seed table -> seed kernel -> SW kernel with the PSSM
   rows (so re-seeding is profile-driven), and re-scores the best candidates
   of the previous round as well. 4 rounds for small searches (query
   residues x db residues <= 5e13), 2 rounds otherwise.
8. **Final ranking.** A hit that became significant (E <= 1e-2) in some
   round keeps the score of the round in which it first became significant,
   i.e. a score from a profile that did not yet contain it (out-of-sample;
   this avoids the inflated scores of sequences already absorbed in the
   profile). All other hits use the last round's score. Output is cut at
   E <= 10 and 4000 hits per query, sorted by bitscore.

An optional reverse-query null correction (SW of the reversed profile
against the target, `SRCH_REVW=1`) is implemented but disabled: it did not
improve AUC1 in development tests.

### What runs on the GPU

* `seedKernel`: k-mer lookup, ungapped x-drop extension, (query,target)
  max-score hash table. This is the database scan; the largest part of the
  run time on big databases.
* `swKernel`: gapped Smith-Waterman scores (full or banded) of all candidate
  pairs, forward (and optionally reversed-query) profile.

CPU: parsing, seed-table construction, candidate selection, traceback of
profile members, PSSM construction, sorting/output. numpy/scipy are not used.

## Commands run during development

```sh
bash search/build.sh
search/run.sh ../dev/mini/queries.faa ../dev/mini/db.faa tmp/mini_out.tsv 8
python - <<'PY'            # official scorer, as in TASK.md
import runpy
from pathlib import Path
score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("tmp/mini_out.tsv"), dev, None))
PY
```

Other runs (same binary; `SRCH_*` variables only for experiments):

```sh
# 2000-query and all-against-all development sets, scored with score.py's score_run
search/run.sh tmp/dev2k/queries.faa tmp/dev2k/db.faa tmp/final2k.tsv 8
search/run.sh tmp/devall/queries.faa tmp/devall/db.faa tmp/devall/out3.tsv 8
SRCH_ALLPAIRS=1 SRCH_ROUNDS=1 search/run.sh tmp/dev2k/queries.faa tmp/dev2k/db.faa tmp/k_r1.tsv 8   # brute-force SW baseline
SRCH_ROUNDS=4 SRCH_EINCL=1e-2 SRCH_HITS=1e9 SRCH_KCAND=2000 search/run.sh ...                      # parameter sweeps
# synthetic scaling sets (python generator: concatenated / reversed mini-db domains)
python3 tmp/gen.py 6700000 tmp/big 6400;  python3 tmp/gen.py 30400000 tmp/huge 6400
/usr/bin/time -v search/run.sh tmp/huge/queries.faa tmp/huge/db.faa tmp/huge/out2.tsv 8
SRCH_HITS=1.5e10 SRCH_ROUNDS=2 search/run.sh tmp/mid/queries.faa tmp/mid/db.faa tmp/mid/m_r2.tsv 8  # 0.5 M subset
# fresh-copy check: cp -r search tmp/fresh/; rm -rf tmp/fresh/search/bin; bash tmp/fresh/search/build.sh; run + score
```

Extra development sets derived only from `../dev/mini` (not shipped):

* `dev2k`: 2000 random db entries as queries against the mini db (same truth
  file, same scorer) for less noisy tuning; `devall`: all 15,177 db entries
  as queries (rehearsal of the all-against-all benchmark set).
* Synthetic scaling databases: 0.5 M / 6.7 M / 30.4 M sequences made of 1-6
  concatenated mini-db domains, 90 % of them reversed (decoys), 6400 queries
  of 1-2 domains. Used for run time, memory and a proxy AUC1 (true positive =
  non-reversed sequence containing a domain of the query's family; false
  positive = reversed sequence or no shared fold).

Parameters were explored through `SRCH_*` environment variables (e.g.
`SRCH_ROUNDS`, `SRCH_EINCL`, `SRCH_HITS`, `SRCH_KCAND`, `SRCH_BIAS`,
`SRCH_ALLPAIRS=1` for brute-force SW of all pairs); the defaults in the
source are the submitted configuration.

## Measured results (development machine: 8 threads, RTX PRO 6000 Blackwell)

Official mini set (200 queries x 15,177 targets), `score.py`:

| configuration | AUC1 family | AUC1 superfamily | AUC1 fold | sens@1%FDR | wall |
|---|---|---|---|---|---|
| brute-force SW of all pairs, 1 round, raw bitscore | 0.461 | 0.299 | 0.190 | 0.229 | 1.5 s |
| + target-length correction (alpha 1) | 0.478 | 0.309 | 0.194 | 0.239 | 1.5 s |
| seeded, 4 rounds, alpha 1 | 0.602 | 0.421 | 0.283 | 0.432 | 4.4 s |
| **submitted configuration** (seeded, 4 rounds, alpha 2.5) | **0.614** | 0.427 | 0.287 | 0.443 | 4.3 s |

(probe_hit_fraction 0.34 for the submitted configuration on this set.)

dev2k (2000 queries x 15,177 targets), family AUC1 / sens@1%FDR:

| configuration | AUC1 family | sens@1%FDR |
|---|---|---|
| all-pairs SW, 1 round | 0.462 | 0.232 |
| all-pairs SW, 2 rounds (E_incl 1e-3 / 1e-2) | 0.552 / 0.566 | 0.359 / 0.373 |
| all-pairs SW, 3 rounds | 0.600 | 0.328 |
| seeded, 3 rounds, hit rate 4e-3 / 9e-4 / 1.6e-4 / 3e-5 per cell | 0.600 / 0.599 / 0.593 / 0.567 | |
| seeded, 4 rounds, last-round scores | 0.613 | 0.176 |
| seeded, 4 rounds, out-of-sample scores (submitted ranking) | 0.611 | 0.375 |
| same, 5 rounds | 0.616 | 0.253 |
| same, no composition-bias correction | 0.615 | 0.145 |
| same, reporting cut E<=1 instead of E<=10 | 0.603 | 0.375 |
| 4 rounds, bias soft-threshold 0.25, length alpha 0.7 / 1.0 / 1.3 / 1.6 / 2.0 / 2.5 / 3.0 | 0.608 / 0.611 / 0.615 / 0.616 / 0.618 / 0.621 / 0.621 | 0.124 / 0.367 / 0.375 / 0.381 / 0.393 / 0.435 / 0.441 |
| **submitted configuration** | **0.621** | 0.435 |

So: profile iteration is worth ~+0.15 family AUC1 over single-pass
Smith-Waterman on this data; seeding costs nothing down to ~1e-3 seed hits
per cell and ~0.03 at 3e-5; larger k is more sensitive at equal hit count
(k=6 > k=5 > k=4) but its table is too large; more rounds keep raising AUC1
slowly while pooled sens@1%FDR degrades (profile drift), which is why the
ranking uses out-of-sample scores and the default stops at 4 rounds.

devall (15,177 x 15,177, rehearsal of the all-against-all set):

| configuration | AUC1 family | superfamily | fold | sens@1%FDR | wall |
|---|---|---|---|---|---|
| 4 rounds, alpha 1.0 | 0.614 | 0.427 | 0.296 | 0.405 | 130-139 s |
| **submitted** (alpha 2.5) | **0.624** | 0.435 | 0.301 | 0.448 | 135 s (112 queries/s) |

probe_hit_fraction is 1.0 there: with 15k queries every probe is hit by at
least one query at E<=10 (0.34 with the 200 official queries). A tighter
report cut-off lowers it but costs AUC1 (table above), so E<=10 was kept.

Throughput measured on the synthetic databases:

* seed kernel: 2.5-3.7e9 seed hits (ungapped extensions) per second,
  ~8e10 extension steps/s; pure k-mer lookup without extension 1.7e10 hits/s.
* SW kernel: ~140 GCUPS (1e11-5e12 cells per call).
* FASTA parsing: 2.7 GB in 0.6 s (page cache warm), 12.5 GB in 17 s.

Synthetic scaling runs (no real truth; proxy AUC1 as defined above):

| database | queries | rounds | wall | peak RSS | notes |
|---|---|---|---|---|---|
| 0.5 M seqs / 2.0e8 res, hit budget forced to 1.5e10 (4e-5 hits/cell, the 30 M regime) | 6400 | 1 / 2 / 3 | 36 / 101 / 157 s | | proxy AUC1 0.475 / 0.524 / 0.526 |
| same, 2 rounds, hit budget 1.5e10 / 3e10 / 6e10 | 6400 | 2 | 103 / 101 / 124 s | | proxy 0.527 / 0.526 / 0.530 (flat) |
| same, 2 rounds, E_incl 1e-3 / 1e-2 / 1e-1 | 6400 | 2 | | | proxy 0.524 / 0.527 / 0.528 |
| same, 1 round, bias scale 0 / 1 / 2 | 6400 | 1 | | | proxy 0.483 / 0.475 / 0.465 |
| same, 2 rounds, length alpha 0 / 1 / 2.5 | 6400 | 2 | | | proxy 0.525 / 0.527 / 0.530 |
| 6.7 M seqs / 2.7e9 res (earlier build, 3 rounds, 6e11 hits/round) | 6400 | 3 | 693 s | 8.7 GB | per round: seed 161 s, SW 29-45 s, PSSM 27 s |
| 6.7 M seqs / 2.7e9 res, **submitted configuration**, fresh build | 6400 | 2 | 430 s (22 s cold parsing) | 8.3 GB | seed 140 s/round (5.3-5.8e11 hits, k=4), SW 30-51 s, PSSM 42 s; proxy AUC1 0.478 (3-round run: 0.478) |
| 30.4 M seqs / 1.2e10 res (12.5 GB FASTA), **submitted configuration** | 6400 | 2 | 410 s warm cache; 489-555 s cold (94-159 s parsing) | 18.5 GB | per round: seed 125-140 s (4.4-5.4e11 hits), SW 27-38 s; PSSM 45 s; valid output, 4000 hits max per query |

The composition-bias correction lowers AUC1 slightly on this clean domain
data (dev and proxy) but protects pooled sens@1%FDR in later rounds (dev2k
0.375 with vs 0.145 without), and real databases contain far more biased
sequence than SCOP domains; it was kept with a small soft threshold.

Robustness checks run: empty / 2-residue / low-complexity / X-containing
queries, CRLF line ends, missing final newline, 3-sequence database, missing
thread argument; build + run from a fresh copy of `search/` without `bin/`.

## Limits / honest caveats

* Only the mini development set (SCOP-like domains) has real truth; the
  behaviour on the large hidden sets (decoys, multi-domain proteins) was only
  checked on synthetic concatenated-domain databases. The reverse-decoy proxy
  showed 2 rounds 0.524 vs 1 round 0.475 (proxy AUC1), a third round +0.002.
* On large databases the seed hit rate is capped (6e11 hits per round), so
  the seed threshold is much stricter than on the small set
  (5-mers scoring >= ~20 BLOSUM units); sensitivity there is below
  brute-force SW.
* The seed kernel is limited by uncoalesced memory accesses (~2 % of the
  GPU's nominal instruction throughput); the SW kernel is a simple
  inter-sequence design, far from the multi-TCUPS of CUDASW++4.
* E-values use fixed Karlin-Altschul parameters, also for PSSM rounds; they
  are conservative (cutting the report at E<=1 instead of 10 already costs
  AUC1).
* Profile iteration can drift onto unrelated proteins (pooled sens@1%FDR
  drops when more rounds are run).
* Alignments of very large pairs (> 3e6 cells) are banded (+-400).
* Queries shorter than the seed length produce no hits. No CPU fallback:
  the tool requires the CUDA device.
* Peak host memory is roughly the FASTA file size plus ~4-6 GB (18.5 GB for
  the 12.5 GB synthetic database); GPU memory use stayed below ~10 GB.
* The length-penalty exponent (2.5 small / 1.5 large) is an empirical
  choice from the development set; only alpha = 1 has a theoretical basis.
* Timing depends on disk speed for the large sets: parsing the 12.5 GB file
  took 17 s from page cache and 94-159 s cold on the development machine.

## References (ideas only, no code copied)

* Altschul et al. 1990/1997, BLAST / PSI-BLAST: neighbourhood words,
  ungapped x-drop extension, Karlin-Altschul statistics, PSSM construction
  with pseudocounts.
* Henikoff & Henikoff 1994, position-based sequence weights.
* Steinegger & Soeding 2017 (MMseqs2): local composition-bias correction,
  the SCOP/reversed-decoy AUC1 benchmark design.
* Kallenborn et al. 2024 (MMseqs2-GPU) and Schmidt et al. 2024 (CUDASW++4):
  motivation for GPU gapless/gapped filters (not reimplemented here).
* Buchfink et al. 2021 (DIAMOND): double-indexing / seed-budget ideas.
* Smith & Waterman 1981; Gotoh 1982 (affine gaps).
