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
- Definition: layered transfers in which several sources each pass value through
  their own intermediary to a separate destination at about the same time
  (stacked bipartite layers).
- Graph signature: several parallel two-hop paths (source -> intermediary ->
  destination); each account usually has one incoming and one outgoing edge, and
  the paths share a time window rather than accounts.
- Procedure: group the parallel paths by timing and amount, check that each hop
  follows the previous one in time, and cite every edge; do not infer layering
  from degree alone.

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
- Definition: a group of sending accounts pays a group of receiving accounts
  directly, with no intermediaries.
- Graph signature: several one-to-one transfers from distinct senders to distinct
  receivers in a short window; each account typically appears once, so per-account
  degree stays low even though the group is coordinated.
- Procedure: look for coordination across the pairs (timing, similar amounts,
  shared banks or currencies) rather than for a high-degree hub, and cite each
  pair.

## RANDOM
- Definition: value moves along a random-walk chain of accounts (in the IBM data,
  up to a stated maximum number of hops) without returning to the origin.
- Graph signature: a single directed path, often several hops long (short
  one- or two-hop fragments also occur), where each intermediary receives once and
  sends once; unlike CYCLE the path does not close, and unlike STACK there is one
  path rather than several parallel ones. A short fragment alone is weak evidence.
- Procedure: trace the path hop by hop with timestamps and amounts, note how
  quickly value is passed on, and cite every edge. RANDOM is a laundering
  typology, not a label for unexplained activity; use EMERGING_UNKNOWN for that.

## EMERGING_UNKNOWN
- Definition: anomalous or suspicious activity that does not yet fit a known
  typology.
- Graph signature: unusual temporal, amount, or relational behavior with no
  sufficiently supported named pattern.
- Procedure: preserve the evidence, widen the historical window, and route for
  analyst review rather than forcing a known label.

## Sources

1. E. Altman, J. Blanusa, L. von Niederhausern, B. Egressy, A. Anghel and
   K. Atasu, "Realistic Synthetic Financial Transactions for Anti-Money
   Laundering Models", NeurIPS 2023 Datasets and Benchmarks Track. Defines the
   eight laundering patterns used in the IBM AML dataset.
2. IBM Transactions for Anti-Money Laundering dataset, pattern file
   `HI-Medium_Patterns.txt`; the graph signatures above were checked against the
   attempts in this file.
3. Financial Action Task Force, *Money Laundering and Terrorist Financing Methods and Trends*,
   https://www.fatf-gafi.org/en/publications/Methodsandtrends.html
4. FATF, *Professional Money Laundering*,
   https://www.fatf-gafi.org/en/publications/Methodsandtrends/Professional-money-laundering.html

The IBM paper and pattern file define the labels; the FATF reports motivate the
investigation procedures. The graph signatures are project operational
definitions and are hypotheses to corroborate, not proof.
