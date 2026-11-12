# NeighborSeed-PSSM-SW-GPU

NeighborSeed-PSSM-SW-GPU searches protein sequences with CUDA seed filtering and local alignment, followed by repeated position-specific scoring matrix (PSSM) updates on the CPU. Claude Fable 5.2 developed version 0.1.0 through Claude Code.

| Fact | Value |
| --- | --- |
| Category | homology |
| Built by | Claude Fable 5.2 (xhigh) |
| Source | CUDA; 997 lines of code |

Rank 2 of 26 in the homology Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 28.0 | 21.9 |
| Quality | 32.7 | 25.1 |
| Speed | 52.1 | 38.5 |

## How it works

![NeighborSeed-PSSM-SW-GPU, homology, 13 stages: Read and encode proteins; Mask low-complexity seeds; Estimate composition offsets; Set initial alignment scores; Index neighbourhood words; Extend seeds without gaps; Retain ranked candidates; Align full matrices; Align within bands; Correct and retain hit scores; Prepare the next search round; Rebuild query profiles; Rank and write hits](docs/flow.svg)

*Figure 1. How NeighborSeed-PSSM-SW-GPU works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*

The CPU reads FASTA records, takes the first word of each header as the identifier and encodes residues.
Initial query profiles use BLOSUM62 scores with a local composition correction.
Low-complexity query windows are excluded from seeding.
The CPU enumerates neighborhood words from query profiles and builds a query-side seed table.
Seed length and threshold respond to estimated hit counts and table size.
The nominal hit budget is an estimate, not a strict count enforced during GPU scanning.
CUDA kernels scan database chunks, extend seed matches without gaps and retain the best score and diagonal per query-target pair.
The CPU prunes candidates.
Gapped scoring assigns one GPU thread to each candidate pair and uses affine-gap Smith-Waterman against the query profile.
Scores use two integer units per BLOSUM62 unit.
The implemented gap recurrence charges 11 BLOSUM62 units for the first gap position and 1 for each extension.
The builder’s notes and code comment instead claim a first-position cost of 12; the code passes the opening cost of 22 integer units directly to the kernel and traceback.
In BLAST notation the implemented costs are gap-open 10 and extension 1.
Pairs above three million cells use a band of 400 diagonals on either side of the selected diagonal; these alignments can miss optima outside the band.
The kernel caps cell scores at 60,000 integer units.
Searches whose query-residue count times database-residue count is at most 5e13 use four rounds and retain 2,000 seed candidates per query.
Larger searches use two rounds and 4,000 candidates.
Later rounds combine new seed candidates with retained candidates from the preceding round.
The CPU builds profiles from up to 300 hits per query whose internal adjusted E-value is at most 0.01 in that round, using banded traceback, position-based sequence weights and BLOSUM62-derived pseudocounts.
When more than 300 hits qualify, the code samples across their score ranking.
Exact copies of the query are skipped; hits whose traceback fails or exceeds its cell budget are dropped from the profile without a warning.
Profile recruitment can amplify false matches; candidate filtering and banded alignment make this a heuristic search.
Bit scores use fixed lambda 0.267 in BLOSUM units and K 0.041, including in profile rounds, followed by a target-length adjustment relative to the mean database length.
This adjustment lowers scores of longer targets and raises scores of shorter ones.
Lambda and K are the [NCBI constants for BLOSUM62 with gap-open 11 and extension 1](https://www.ncbi.nlm.nih.gov/ieb/ToolBox/CPP_DOC/doxyhtml/blast__stat_8c.html), so they do not match the implemented gap costs.
The adjustment exponent is 2.5 for smaller searches and 1.5 for larger searches.
The notes attribute the exponent choices to development tuning and describe synthetic-only tests for large-database settings; the reported synthetic sweep does not test the chosen 1.5 value.
These tuning statements remain builder claims.
The benchmark's FDR calculation ranks hits by the adjusted bit-score column; these scores and E-values do not have an independently demonstrated statistical calibration.
A hit first crossing the profile-inclusion threshold retains its score from that round; other hits use the last round.
The default output has at most 4,000 hits per query.
The E-value cutoff of 10 applies to hits that never crossed the inclusion threshold.
Output scores are also forced to decrease by at least 0.001 between successive rows before E-values are written.
The optional reverse-query correction is disabled by default.
The wrapper builds the binary if absent and passes the requested thread count to the engine and OpenMP.
Nonempty searches require CUDA device 0; no CPU fallback is present.
Short or fully masked queries cannot contribute seed candidates.
Static review also found an unsigned loop bound that can underflow on very small query batches, unchecked 32-bit profile offsets, and an unreported hash-overflow path.
These limits were not stress-tested during review.
The source does not check final write or close return values, so a normal exit alone does not establish that the complete output reached disk.
Environment variables named SRCH_* can change the defaults described here; the retained run descriptors set none.
Each dataset has one measured run, so variation from parallel candidate ordering and tie handling was not measured.

## Design compared with established tools

![NeighborSeed-PSSM-SW-GPU ranks 2 of 26 in homology (Combined 28.0, SOTA baseline 21.9). It uses 12 ontology methods; 2 are outside the reference library (2 published in field).](docs/ontology.svg)

*Figure 2. NeighborSeed-PSSM-SW-GPU beside the established homology tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to NeighborSeed-PSSM-SW-GPU. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for homology.

### Run it on your own data

You need two protein FASTA files: the sequences to search with, and the database to search in.
Work in the directory that holds them, and clone this repository into it.
The steps below prepare the input files that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads two files:

| File | Content |
| --- | --- |
| `queries.faa` | The query proteins as FASTA text, not compressed. Each header line holds only the sequence id, and each id occurs once. |
| `db.faa` | The database proteins in the same format. |

No separate indexing step exists: the tool takes the database as FASTA text and builds its index in each run.
The benchmark searches ranged from about 15,000 proteins against themselves to about 6,400 queries against 30 million proteins.
If the headers of your sequences carry a description after the id, remove it from both files:

```bash
sed '/^>/ s/[[:space:]].*//' my_queries.fasta > queries.faa
sed '/^>/ s/[[:space:]].*//' my_database.fasta > db.faa
```

Build the tool once:

```bash
(cd homology-neighborseed-pssm-sw-gpu/tool && bash build.sh)
```

Run the tool with four arguments: the queries, the database, the output file and the number of threads.

```bash
bash homology-neighborseed-pssm-sw-gpu/tool/run.sh queries.faa db.faa hits.tsv 8
```

`hits.tsv` has four tab-separated columns: query id, target id, E-value and bit score.
The hits of one query form one block, sorted from the highest bit score down.
The tool reports at most 4,000 hits for each query.
To keep the best hit of each query:

```bash
awk '!seen[$1]++' hits.tsv > best_hits.tsv
```

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `91cfe66650d8e7b5db8034e8d61422b65bfbcfc9e73b38e4c198c23e17cad859`.
Catalog key: `homology/agent/claude-fable-5-2/91cfe66650d8e7b5db8034e8d61422b65bfbcfc9e73b38e4c198c23e17cad859`.

Code overlap with established packages: 1.2%.


## License

See [LICENSE](LICENSE).
