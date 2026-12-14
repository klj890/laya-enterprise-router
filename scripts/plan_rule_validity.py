"""R41–46 design arithmetic only. No corpus, model or observed scores."""

import json
from math import comb, fsum, isclose


def binomial_row(n, p):
    """Probability vector by stable recursion from its mode."""
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("invalid binomial parameters")
    mass = [0.0] * (n + 1)
    mode = min(n, int((n + 1) * p))
    mass[mode] = 1.0
    for j in range(mode, 0, -1):
        mass[j - 1] = mass[j] * j * (1 - p) / ((n - j + 1) * p)
    for j in range(mode, n):
        mass[j + 1] = mass[j] * (n - j) * p / ((j + 1) * (1 - p))
    total = fsum(mass)
    return [x / total for x in mass]


def cutoffs(n):
    """Largest lower-tail count rejected at two-sided alpha .05, or -1."""
    out = []
    for d in range(n + 1):
        tail = 0
        for a in range(d // 2 + 1):
            tail += comb(d, a)
            if 40 * tail > (1 << d):
                out.append(a - 1)
                break
    return out


def positive_rejection(n, rho, delta, cuts):
    """P(two-sided exact McNemar rejects AND candidate wins), iid families."""
    if not (0 < rho <= 1 and abs(delta) <= rho):
        raise ValueError("discordance must support the proposed effect")
    theta = (1 + delta / rho) / 2
    return fsum(
        mass * fsum(binomial_row(d, theta)[d - cuts[d] :])
        for d, mass in enumerate(binomial_row(n, rho))
        if mass and cuts[d] >= 0
    )


def plan():
    sizes = [32, 128, 256, 512]
    cuts = cutoffs(max(sizes))
    assert cuts[:7] == [-1] * 6 + [0]
    assert isclose(positive_rejection(6, 1, 0, cuts), 1 / 64)
    assert positive_rejection(6, 1, 1, cuts) == 1
    assert positive_rejection(6, 1, -1, cuts) == 0
    rows = []
    for rho in (0.2, 0.35, 0.5):
        for delta in (0.0, 0.05, 0.08, 0.10):
            probs = [positive_rejection(n, rho, delta, cuts) for n in sizes]
            assert all(0 <= v <= 1 for v in probs)
            if not delta:
                assert max(probs) <= 0.025
            rows.append(dict(discordance=rho, effect=delta, probabilities=probs))
    return dict(
        scope="Design only. One prespecified binary pair-success per independent family.",
        assumptions="IID paired outcomes, constant discordance and effect. No simultaneous guardrails.",
        criterion="Two-sided exact conditional McNemar p <= 0.05 and positive effect",
        family_counts=sizes,
        scenarios=rows,
    )


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
