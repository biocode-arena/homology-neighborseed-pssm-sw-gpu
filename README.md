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

- Requires CUDA device 0 for nonempty searches, with no CPU fallback
- Builds CPU seed tables from composition-corrected BLOSUM62 query profiles, excluding low-complexity windows
- Uses CUDA affine-gap Smith-Waterman with costs of 11 BLOSUM62 units for the first gap position and 1 per extension
- Rebuilds CPU profiles from up to 300 hits per query with internal adjusted E at most 0.01
- Leaves optional reverse-query correction disabled by default
- Writes at most 4,000 hits per query, exempting hits that passed the profile-inclusion threshold from E-value cutoff 10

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
