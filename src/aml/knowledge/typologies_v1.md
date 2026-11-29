# AML typology knowledge v1

This file is a retrieval aid for investigation prompts. A graph signature is a
hypothesis that must be corroborated by transaction, time, and provenance
evidence; it is not a fraud label.

## FAN_IN
- Definition: many source accounts send value to one receiving account.
- Graph signature: one destination with multiple distinct incoming counterparties;
  assess inbound count, concentration, amounts, and time window.
- Procedure: inspect the inbound timeline, source-account relationships, repeated
  amounts, and onward movement; cite transaction IDs before escalating.

## FAN_OUT
- Definition: one source account distributes value to multiple destinations.
- Graph signature: one source with multiple distinct outgoing counterparties; a
  single outgoing edge is insufficient evidence.
- Procedure: verify distinct recipients, timing, repeated transfers, and whether
  value is rapidly moved onward.

## CYCLE
- Definition: funds return to an earlier account in a directed loop.
- Graph signature: a directed path whose final destination is an earlier node.
- Procedure: trace the complete path and timestamps, check whether the loop is
  real rather than duplicate-row noise, and cite every edge.

## STACK
- Definition: a layered chain of transfers through sequential intermediary accounts.
- Graph signature: A -> B -> C (and potentially more hops), usually with short
  delays and limited overlap between successive counterparties.
- Procedure: inspect hop order, timing, amount changes, and account reuse; do not
  infer a chain from degree alone.

## SCATTER_GATHER
- Definition: value leaves one source, is scattered across several accounts, and
  later converges into a receiving account.
- Graph signature: source -> multiple intermediaries -> common destination.
- Procedure: verify both the fan-out and later convergence with ordered edges and
  timestamps.

## GATHER_SCATTER
- Definition: value is consolidated into an intermediary and then distributed.
- Graph signature: multiple sources -> hub -> multiple destinations.
- Procedure: verify inbound and outbound counterparties around the hub and compare
  the timing and amounts on both sides.

## BIPARTITE
- Definition: two account groups exchange value primarily across the groups.
- Graph signature: dense cross-group edges with relatively few within-group edges.
- Procedure: inspect both partitions, edge density, repeated counterparties, and
  whether the apparent partition is stable across the time window.

## RANDOM
- Definition: activity does not show a coherent known topology in the available
  evidence.
- Graph signature: sparse or irregular relationships without a supported chain,
  hub, cycle, or two-group structure.
- Procedure: confirm that retrieval is complete enough before using RANDOM; record
  missing-data limitations and avoid treating randomness as fraud.

## EMERGING_UNKNOWN
- Definition: anomalous or suspicious activity that does not yet fit a known
  typology.
- Graph signature: unusual temporal, amount, or relational behavior with no
  sufficiently supported named pattern.
- Procedure: preserve the evidence, widen the historical window, and route for
  analyst review rather than forcing a known label.

## Sources

1. IBM HI-Medium pattern taxonomy and repository artifacts: `data/input/HI-Medium_Patterns.txt`,
   `src/models/04b_louvain_communities.py`, and `scripts/build_integrated_298b_benchmark.py`.
2. Financial Action Task Force, *Money Laundering and Terrorist Financing Methods and Trends*,
   https://www.fatf-gafi.org/en/publications/Methodsandtrends.html
3. FATF, *Professional Money Laundering*,
   https://www.fatf-gafi.org/en/publications/Methodsandtrends/Professional-money-laundering.html

The external sources motivate the investigation concepts; the exact IBM labels
and graph signatures above are project-specific operational definitions.
