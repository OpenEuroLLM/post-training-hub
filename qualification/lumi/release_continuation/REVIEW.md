# Evidence review

Opus 5.5 high reviewed the ledger and its derivation twice. The first review
required explicit joins from the selected data to the handoff, assertions over
parsed authored and resolved science, direct hashing of archive members, and a
narrower readback description. The second review confirmed those corrections and
required two remaining handoff-file joins and a corrected run link. Those checks
now pass, including every pinned handoff file and all collected rank traces.

The readback compares only the last position of a 64-token input. It loads the
HF weights inside the trainer checkpoint, whose bytes also match the final
inference export and roundtrip output; it does not restore ZeRO optimizer shards.
The source helpers match the declared Git revision. Their retained file pins do
not constitute independent attestation of Python import execution.

The private archive was rebuilt to include three omitted text controls. Both
versions remain retained; the final packet contains 405 files, including all
72 collected controls and 104 nonbinary run controls. All archive-member bytes,
extracted copies and relevant collection/handoff pins were checked independently.
The 54 omitted binary run artifacts remain identified in the original collection.

Gemini 4 Neon high wrote the human-readable results page. Edits corrected the
BF16-cast wording, the last-position readback scope, final control counts and a
relative link. Private review responses, derivation scripts and restricted source
rows remain outside Git. No additional training or release claim follows from
this review.
