"""Round 26 check: fragment files vs the 5' end position files used by the tornados."""
import numpy as np
from r26_common import load
from r14_variants import INP
for t in ("ADNP", "CTCF", "ZIC2"):
    F, _ = load(t); z = np.load(INP / "five" / f"{t}.npz"); a = {c: len(F[c][0]) for c in F}
    print(t, "fragment", sum(a.values()), "five", sum(len(z[c]) for c in z.files), "not in five", {c: n for c, n in a.items() if c not in z.files},
          "unequal", [c for c in z.files if c in F and not np.array_equal(np.sort(z[c]), F[c][0])], flush=True)
