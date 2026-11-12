# Design card: neighborseed-pssm-sw-gpu (homology)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| mmseqs-gpu | 0.382 | 0.310 |
| diamond-ultra | 0.386 | 0.381 |
| mmseqs | 0.542 | 0.524 |
| mmseqs-s75 | 0.512 | 0.524 |
| last | 0.253 | 0.190 |
| diamond-fast | 0.339 | 0.310 |
| blastp | 0.523 | 0.548 |

blastp explains the largest share of this tool's components alone (0.548).

## Outside the library

RUS is 0.190: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 2 unmapped items as explained gives RUS 0.167; counting them as unexplained gives 0.292.

The reference tools score 0.000 to 0.312 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: mmseqs-gpu 0.083, diamond-ultra 0.000, mmseqs 0.000, mmseqs-s75 0.000, last 0.250, diamond-fast 0.000, blastp 0.312. Each reference is scored against the other 6 references and this tool against all 7, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.190, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| scoring_system | `scoring_system/profile_scoring/position_specific_score_matrix/iterated_alignment_pssm` | published_in_field | PSI-BLAST combines significant alignments into a position-specific score matrix (abstract), Gribskov et al. introduced profile analysis (abstract), MMseqs2 and MMseqs2-GPU build and align with profiles, and CS-BLAST derives context-specific profiles from a window around each query residue (abstract). | search.cu:969-969; search.cu:970-970; search.cu:819-819; search.cu:827-827; search.cu:837-837; search.cu:838-838; search.cu:839-839; search.cu:840-840 |
| search_strategy | `search_strategy/pass_structure/iterative_profile_search/unlisted` | published_in_field | PSI-BLAST, JackHMMER and HHblits iterate profile searches (abstracts), MMseqs2 iterates with profiles built from earlier results (full text), and a review covers profile-profile methods (abstract). | search.cu:882-882; search.cu:926-926; search.cu:931-931; search.cu:932-932; search.cu:969-969; search.cu:970-970 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| statistics | Hard-coded gapped extreme-value constants convert raw scores to bit scores and E-values, with separate hard-coded constants used for ungapped admission. | No method fits literally: tabulated_gapped_parameters requires stored tables fitted beforehand for named matrix/gap pairs, but the extraction establishes only literal constants and no table or fitting provenance. There is no scheme computation, empirical fitting, or trained prediction, and score_threshold_without_significance is inappropriate because E-values are computed. |
| statistics | Bit scores receive a logarithmic target-length correction relative to mean database length before significance is computed. | No family/method fits this significance correction: effective_length_correction requires reducing lengths by expected alignment length, whereas this code subtracts a target-length term from the bit score. It is neither null-parameter estimation nor a score used without significance. |

Slots in which the mapping found no component: statistics.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 295 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 ab7e79d3de0d.
- Reference library: homology_sota_v1 (mmseqs-gpu, diamond-ultra, mmseqs, mmseqs-s75, last, diamond-fast, blastp).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
