# Opus14 disposition

The original review is retained unchanged. B1 was reproduced with three actual
worker processes that stripped, reordered or substituted few-shot examples, then
rebuilt trace hashes, context/metric evidence and bundle identities. Protocol v2
now requires its exact rendered input at adapter import and replay. Legacy v1
rendering semantics remain supported. S1 also rejects an exact target prompt and
reference copied into a demonstration under a different row or source identity.
Shared demonstrations across other questions remain valid. The focused suite
passed 181 tests; the provenance module and new validation branch are covered.

S2: Gemini's human-guide edits were adopted. Current capability descriptions
distinguish retained CPU capture from unqualified upstream measurements. A short
new-table paragraph is rendered only for report schema 3; the ten historical
v1/v2 compatibility cases passed with original bytes unchanged.

S3: context and preparation now use the same tokenizer serialization digest.
The regression performs actual preparation and joins exported context rows to
its receipt, failing before the correction and passing afterward. All 68 focused
context checks passed with full statement/branch coverage.

Three independently tested changes followed the Opus14 source snapshot: malformed
scan-sidecar rejection (including an actual review.prepare forgery test), refusing
context generator requests under protocol v1, and separating fixture-generation
seeds from decoding sample seeds. Opus15 reviews this explicit delta before the
next frozen full qualification and live matrix. None of these fixes relabels any
original failed live trial or authenticates an upstream producer.
