"""Exact laboratory for local Dold congruences of the balancing and
Lucas-balancing sequences.

Definitions (standard in the local-realizability literature): for a prime
``p`` the *p-part* of an integer sequence ``a = (a_n)_{n>=1}`` is the
sequence ``[a]_p = (p^{v_p(a_n)})_{n>=1}``.  The sequence ``a`` is *Dold
at p* when ``[a]_p`` satisfies the Dold congruence
``L_n := sum_{d|n} mu(n/d) b_d == 0 (mod n)`` for every ``n >= 1``, and
*realizable at p* when in addition ``L_n >= 0`` for every ``n``.  The
least positive multiplier repairing the Dold congruence of a sequence
``b`` is ``Fail(b) = lcm`` of the denominators of ``L_n / n`` (when that
lcm is finite); a census over ``n <= N`` gives the partial value.

Balancing numbers ``B_n`` and Lucas-balancing numbers ``C_n`` obey
``x_{n+1} = 6 x_n - x_{n-1}`` with ``(B_0, B_1) = (0, 1)`` and
``(C_0, C_1) = (1, 3)``; equivalently, with ``eps = 3 + 2 sqrt(2)``,
``eps^n = C_n + 2 B_n sqrt(2)`` and ``C_n^2 - 8 B_n^2 = 1``.

Everything is exact integer arithmetic, standard library only.
"""

from math import gcd


# ---------------------------------------------------------------- sequences

def recurrence(a0, a1, P, Q, N):
    """[a_0, ..., a_N] for a_{n+1} = P a_n - Q a_{n-1}."""
    a = [a0, a1]
    for _ in range(2, N + 1):
        a.append(P * a[-1] - Q * a[-2])
    return a[: N + 1]


def balancing(N):
    """B_0..B_N exact."""
    return recurrence(0, 1, 6, 1, N)


def lucas_balancing(N):
    """C_0..C_N exact."""
    return recurrence(1, 3, 6, 1, N)


def ring_mul(u, v, p=None):
    """Multiply u0+u1 sqrt(2) by v0+v1 sqrt(2), optionally mod p."""
    r = (u[0] * v[0] + 2 * u[1] * v[1], u[0] * v[1] + u[1] * v[0])
    if p is not None:
        r = (r[0] % p, r[1] % p)
    return r


def ring_pow(u, e, p=None):
    r = (1, 0)
    while e:
        if e & 1:
            r = ring_mul(r, u, p)
        u = ring_mul(u, u, p)
        e >>= 1
    return r


def balancing_pair(n):
    """(B_n, C_n) from eps^n = C_n + 2 B_n sqrt(2), eps = 3 + 2 sqrt(2)."""
    c, two_b = ring_pow((3, 2), n)
    assert two_b % 2 == 0
    return two_b // 2, c


# ------------------------------------------------------------------ sieves

def primes_upto(N):
    sieve = [True] * (N + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(N ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, N + 1, i):
                sieve[j] = False
    return [i for i in range(N + 1) if sieve[i]]


def mobius_sieve(N):
    mu = [0] * (N + 1)
    mu[1] = 1
    primes = []
    composite = [False] * (N + 1)
    for i in range(2, N + 1):
        if not composite[i]:
            primes.append(i)
            mu[i] = -1
        for q in primes:
            if i * q > N:
                break
            composite[i * q] = True
            if i % q == 0:
                mu[i * q] = 0
                break
            mu[i * q] = -mu[i]
    return mu


def divisors_list(N):
    divs = [[] for _ in range(N + 1)]
    for d in range(1, N + 1):
        for m in range(d, N + 1, d):
            divs[m].append(d)
    return divs


# ------------------------------------------------------------- local Dold

def vp_int(x, p):
    """p-adic valuation of a nonzero integer."""
    assert x != 0
    v = 0
    while x % p == 0:
        x //= p
        v += 1
    return v


def p_part_sequence(a, p, N):
    """b_n = p^{v_p(a_n)} for n = 1..N (b_0 placeholder 0)."""
    return [0] + [p ** vp_int(a[n], p) for n in range(1, N + 1)]


def dold_L(b, mu, divs, N):
    """L_n = sum_{d|n} mu(n/d) b_d for n = 1..N (L_0 placeholder 0)."""
    return [0] + [
        sum(mu[n // d] * b[d] for d in divs[n]) for n in range(1, N + 1)
    ]


def analyse_local(a, p, N, mu, divs):
    """Census of the p-part of ``a`` over n <= N.

    Returns dict with first Dold witness (n, L_n) or None, first sign
    witness or None, and the partial repair multiplier Fail_N (lcm of
    denominators of L_n/n over n <= N).
    """
    b = p_part_sequence(a, p, N)
    L = dold_L(b, mu, divs, N)
    dold_witness = None
    sign_witness = None
    fail = 1
    for n in range(1, N + 1):
        if L[n] % n != 0 and dold_witness is None:
            dold_witness = (n, L[n])
        if L[n] < 0 and sign_witness is None:
            sign_witness = (n, L[n])
        den = n // gcd(L[n], n)
        fail = fail * den // gcd(fail, den)
    return {
        "dold_witness": dold_witness,
        "sign_witness": sign_witness,
        "fail": fail,
        "b": b,
        "L": L,
    }


# ------------------------------------------------------------------- ranks

def rank_of_apparition(a0, a1, p, bound=None):
    """Least n >= 1 with p | a_n for the balancing recurrence, else None
    when none is found up to ``bound`` (default 4p + 10)."""
    if bound is None:
        bound = 4 * p + 10
    x, y = a0 % p, a1 % p
    for n in range(1, bound + 1):
        if y == 0:
            return n
        x, y = y, (6 * y - x) % p
    return None


def order_eps(p):
    """Multiplicative order of eps = 3 + 2 sqrt(2) in (Z[sqrt(2)]/p)^x.

    eps has norm 1, so its order divides p - (2/p): p-1 for
    p == +-1 (mod 8), p+1 for p == +-3 (mod 8), for odd p.
    """
    if p == 2:
        # eps = 1 mod 2 in the ring quotient sense used here is degenerate;
        # return the order of (3,2) mod 2 = (1,0).
        return 1
    m = p - 1 if p % 8 in (1, 7) else p + 1
    assert ring_pow((3, 2), m, p) == (1, 0), (p, m)
    order = m
    # factor m by trial division
    fac = {}
    t = m
    d = 2
    while d * d <= t:
        while t % d == 0:
            fac[d] = fac.get(d, 0) + 1
            t //= d
        d += 1 if d == 2 else 2
    if t > 1:
        fac[t] = 1
    for q in fac:
        while order % q == 0 and ring_pow((3, 2), order // q, p) == (1, 0):
            order //= q
    return order


def v2(n):
    v = 0
    while n % 2 == 0:
        n //= 2
        v += 1
    return v


# ------------------------------------------------- predicted classifications
# Rules read off the census (and matching the densities stated in the
# abstract of arXiv:2612.41151); the census functions above are the
# evidence, these predicates are the compact form of what was observed.

def balancing_good(p):
    """B is Dold (equivalently realizable) at p: p = 3 or p == +-1 mod 8."""
    return p == 3 or p % 8 in (1, 7)


def lucas_dold_good(p):
    """C is Dold at p: every prime except p == 3 (mod 8), p > 3."""
    return p == 3 or p % 8 != 3


def lucas_realizable_pred(p):
    """C realizable at p: classes 5, 7 (mod 8) trivially (p never divides
    C_n, so [C]_p is the constant 1 sequence), p = 2, and class 1 (mod 8)
    exactly when v2(order of eps mod p) < 2 (equivalently p divides no
    C_n).  Class 3 (mod 8) and p = 3 fail the sign condition."""
    if p == 2:
        return True
    if p % 8 in (5, 7):
        return True
    if p % 8 == 1:
        return v2(order_eps(p)) < 2
    return False


def fail_balancing_pred(p):
    """Observed repair multiplier for [B]_p: 1 at good primes, 2 at p = 2,
    z_p (rank of apparition) for p == 5 (mod 8), z_p/2 for p == 3 (mod 8)
    (including p = 3, where z_3 = 2 gives 1)."""
    if p == 2:
        return 2
    if balancing_good(p) and p % 8 != 3:
        return 1
    z = rank_of_apparition(0, 1, p)
    return z // 2 if p % 8 == 3 else z


def fail_lucas_pred(p):
    """Observed repair multiplier for [C]_p: w_p (least n with p | C_n)
    for p == 3 (mod 8) (w_3 = 1), else 1."""
    if p % 8 == 3:
        return rank_of_apparition(1, 3, p)
    return 1


# ---------------------------------------------------------------- ablations

def ablation_sequences(N):
    """Comparison sequences (index 0 placeholder where needed)."""
    B = balancing(N)
    C = lucas_balancing(N)
    return {
        "Pell P_n": recurrence(0, 1, 2, -1, N),
        "Pell half-companion": recurrence(1, 3, 2, -1, N),
        "Fibonacci": recurrence(0, 1, 1, -1, N),
        "Lucas": recurrence(2, 1, 1, -1, N),
        "Mersenne 2^n-1": [0] + [2 ** n - 1 for n in range(1, N + 1)],
        "a_n = n": list(range(N + 1)),
        "B shifted B_{n+1}": recurrence(1, 6, 6, 1, N),
        "2 B_n": [2 * x for x in B],
        "C_n + 1": [x + 1 for x in C],
    }
