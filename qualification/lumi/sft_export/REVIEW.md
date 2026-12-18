# Evidence review

Opus 5.5 high reviewed this ledger twice. The first review required five changes:
bind the evaluation by artifact hashes, distinguish reconstructed-weight
consistency from forward-pass agreement, label the readback artifact correctly,
close audit-source/report references, and leave tokenizer equivalence unknown.
All five are reflected in the receipt and results page.

The second review accepted those changes but found one remaining provenance gap:
helper-source pins came from the later checkpoint readback, while the export
audit did not independently capture its imported helpers. The receipt now says
so explicitly. Retained files are available for inspection; they do not prove
which helper bytes an earlier process imported.

Additional corrections label the Slurm step separately from optimizer steps,
bind evaluation scores as well as model identity, and describe the likelihood
screen as completed, with no promotion. Restricted inputs and runtime paths
remain private. Original review responses and the ledger builder are retained
with the private control evidence.
