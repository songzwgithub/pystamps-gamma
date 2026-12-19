# Independent temporal overlap candidate

S40's single per-point coherent sum was not accepted on Hengshui real data.
This alternative retains several real SLCs per spatial tile and ties new window
EMI solutions to the already published overlap phases by circular least squares.
Weak ties are marked, never treated as proof of integer reliability. No compressed
SLC is counted as a real acquisition. State is bounded by the overlap length;
fixed SHP support and identity must be maintained externally. The pilot uses all
15 real epochs to select the same complete-case SHP mask for all methods, and
compares full, S40, and overlap on the same numerical common points, separately
reporting the tie-reliable subset. Cross-window pairs are omitted from the overlap
estimation but share acquisitions with training pairs, and are not independent
validation. Full EMI is an internal reference, not ground truth. The pilot loads
the entire 15-epoch tile; advance() allows bounded temporal windows but full-stack
SHP statistics, scene streaming, durable restart and long-time accuracy remain
future work. The state-byte comparison excludes support inventory (common to all).
No other InSAR software is required. No default production change.
