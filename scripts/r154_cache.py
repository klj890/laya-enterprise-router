"""Pre-encode only the frozen old development archive; no fitting or labels."""

from time import perf_counter
import numpy as np
from r143_data import D as PREV, ROOT, dev, verify, sha, write
from r146_fit import encode_states

D = PREV.parent / "r162"
K = ROOT / "checkpoints/r162"


def main():
    from r107_models import init, Reader

    verify()
    init()
    reader = Reader("B", "mps")
    states = [r["state"] for r in dev()]
    t = perf_counter()
    x = encode_states(reader, states)
    elapsed = perf_counter() - t
    np.save(K / "previous.npy", x)
    write(
        D / "cache.json",
        dict(
            sha=sha(K / "previous.npy"),
            prior=sha(PREV / "lock.json"),
            dtype=reader.dtype,
            n=len(x),
            seconds=elapsed,
        ),
    )
    print(x.shape, elapsed)


if __name__ == "__main__":
    main()
