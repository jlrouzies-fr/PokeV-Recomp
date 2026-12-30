# Experimental water replay archive

This branch preserves the 4090 high-resolution sky lookup experiment on
the earlier Painted PT baseline. The gameplay branch is
**feature/painted-pt-4090-refine**. Keep the two separate.

The study uses a 1536 by 256 angular lookup with a one-column guard on
each side. It filters the reflected sky on miss rays. The two measured
regions showed 59.6% and 44% fewer rapid changes above 12 display
levels. Fine contrast decreased by 6.9% and 6.0%. The samples also
include actual wave motion. Moving shorelines still need review.

This is instrumented replay source. It can write paired diagnostic
captures during frames 2073–2102 and 2144–2173. Use a disposable data
root. Do not ship this branch as a gameplay build. The experiment
predates the evening meadow changes and uses its own post-image slots.
