# Prelude architecture source

`prelude-base.config.json` is the unmodified public native model configuration from
[`openeurollm/prelude-base@d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6`](https://huggingface.co/openeurollm/prelude-base/blob/d179f87eaad5cb96ac74d94fb9ef1ce40de5cee6/config.json).
Its SHA-256 is `78144856440cc3df776f7375f281161e8c64edd407d39acae64fc8145e33dc33`.

The target list explicitly calls this architecture `Prelude-9B`; the checker does
not infer that name from a checkpoint repository. It retains every native config
field in the structural comparison. Actual GPU evidence must verify that its
loaded model corresponds to this definition. A downloaded config alone does not
verify the loaded weights, architecture or runtime.
