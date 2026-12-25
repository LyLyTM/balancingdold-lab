"""Benchmark / census tables for balancingdold-lab.  Run: python3 -m benchmarks.bench"""
import time
from collections import Counter
from fractions import Fraction
from math import gcd

from balancingdold.core import (
    ablation_sequences, analyse_local, balancing, balancing_good,
    balancing_pair, divisors_list, dold_L, fail_balancing_pred,
    fail_lucas_pred, lucas_balancing, lucas_dold_good,
    lucas_realizable_pred, mobius_sieve, order_eps, primes_upto,
    rank_of_apparition, recurrence, v2, vp_int,
)

N = 4000
MU = mobius_sieve(N)
DIVS = divisors_list(N)
B = balancing(N)
C = lucas_balancing(N)
PRIMES_2000 = primes_upto(2000)


def table1_identities():
    print("== 1. Sequences and identities ==")
    print("B_0..B_7 =", B[:8])
    print("C_0..C_7 =", C[:8])
    assert all(C[n] ** 2 - 8 * B[n] ** 2 == 1 for n in range(200))
    assert all(balancing_pair(n) == (B[n], C[n]) for n in range(100))
    pell = recurrence(0, 1, 2, -1, 2 * 200)
    assert all(2 * B[n] == pell[2 * n] for n in range(200))
    assert all(gcd(B[m], B[n]) == B[gcd(m, n)]
               for m in range(1, 40) for n in range(1, 40))
    print("C_n^2-8B_n^2=1 (n<200); eps^n=C_n+2B_n sqrt2; 2B_n=P_{2n} (Pell);")
    print("gcd(B_m,B_n)=B_gcd(m,n) (m,n<40): all exact")


def census(a, primes):
    return {p: analyse_local(a, p, N, MU, DIVS) for p in primes}


def table2_balancing_census(res):
    print("\n== 2. Balancing: local Dold census, p<=2000, n<=4000 ==")
    good = [p for p in PRIMES_2000 if res[p]["dold_witness"] is None]
    real = [p for p in PRIMES_2000
            if res[p]["dold_witness"] is None and res[p]["sign_witness"] is None]
    assert good == [p for p in PRIMES_2000 if balancing_good(p)]
    assert real == good
    assert all(res[p]["sign_witness"] is None for p in PRIMES_2000)
    print(f"primes {len(PRIMES_2000)}; Dold-good {len(good)}; realizable {len(real)}")
    print("good set = {3} u {p == +-1 mod 8} exactly; sign never fails")
    bad = [(p, res[p]["dold_witness"]) for p in PRIMES_2000
           if res[p]["dold_witness"]][:10]
    print("first bad (p, witness n, L_n):", [(p, w[0], w[1]) for p, w in bad])


def table3_lucas_census(res):
    print("\n== 3. Lucas-balancing: local Dold census, p<=2000, n<=4000 ==")
    dold = [p for p in PRIMES_2000 if res[p]["dold_witness"] is None]
    real = [p for p in PRIMES_2000
            if res[p]["dold_witness"] is None and res[p]["sign_witness"] is None]
    assert dold == [p for p in PRIMES_2000 if lucas_dold_good(p)]
    assert real == [p for p in PRIMES_2000 if lucas_realizable_pred(p)]
    print(f"Dold-good {len(dold)} = all except p==3 mod 8 (p>3)")
    print(f"realizable {len(real)}; by class mod 8:",
          dict(sorted(Counter(p % 8 for p in real if p > 2).items())))
    print("class 1 mod 8 realizable share:",
          sum(1 for p in PRIMES_2000 if p % 8 == 1 and p in real), "/",
          sum(1 for p in PRIMES_2000 if p % 8 == 1))


def table4_fail(resB, resC):
    print("\n== 4. Repair multipliers Fail([a]_p), census n<=4000 ==")
    assert all(resB[p]["fail"] == fail_balancing_pred(p) for p in PRIMES_2000)
    assert all(resC[p]["fail"] == fail_lucas_pred(p) for p in PRIMES_2000)
    print("Fail([B]_p) = 1 good, 2 at p=2, z_p if p==5 mod 8, z_p/2 if p==3 mod 8")
    print("Fail([C]_p) = w_p if p==3 mod 8, else 1   (z,w = ranks of apparition)")
    print("examples B:", [(p, resB[p]["fail"]) for p in [2, 5, 11, 13, 19, 29, 37, 43]])
    print("examples C:", [(p, resC[p]["fail"]) for p in [11, 19, 43, 59, 67, 83]])


def table5_ranks():
    print("\n== 5. Ranks of apparition by class mod 8, p<=2000 ==")
    for cls in (1, 3, 5, 7):
        ps = [p for p in PRIMES_2000 if p % 8 == cls]
        zs = [rank_of_apparition(0, 1, p) for p in ps]
        ws = [rank_of_apparition(1, 3, p) for p in ps]
        if cls in (1, 7):
            assert all((p - 1) % z == 0 for p, z in zip(ps, zs))
        else:
            assert all((p + 1) % z == 0 for p, z in zip(ps, zs))
        print(f"class {cls}: z_B | p{'-1' if cls in (1,7) else '+1'} always; "
              f"z parity {dict(Counter(z % 2 for z in zs))}; "
              f"w_C exists {sum(1 for w in ws if w)}/{len(ps)}")
    # C_n never 0 mod p for classes 5,7: C^2-8B^2=1 would force (-2/p)=1
    for p in [p for p in PRIMES_2000 if p % 8 in (5, 7)][:50]:
        res = analyse_local(C, p, 500, MU, DIVS)
        assert all(res["b"][n] == 1 for n in range(1, 501))
    print("classes 5,7: [C]_p is constant 1 (checked n<=500), so L_1=1, L_n=0")


def table6_class1_mechanism(resC):
    print("\n== 6. Lucas class 1 mod 8: sign mechanism ==")
    rows = []
    for p in PRIMES_2000:
        if p % 8 != 1:
            continue
        w = rank_of_apparition(1, 3, p)
        assert (w is not None) == (v2(order_eps(p)) >= 2)
        assert (resC[p]["sign_witness"] is not None) == (w is not None)
        if w is not None:
            assert resC[p]["sign_witness"] == (2 * w, 1 - p)
        rows.append(p)
    print(f"{len(rows)} primes ==1 mod 8: sign fails iff p | some C_n "
          f"iff v2(ord(eps mod p))>=2; witness always n=2w, L_n=1-p")
    print("examples (p,w):", [(p, rank_of_apparition(1, 3, p))
                                for p in [17, 41, 73, 89, 97, 113, 137]])


def table7_lte():
    print("\n== 7. LTE valuations and exceptional primes ==")
    excB = [(p, rank_of_apparition(0, 1, p))
            for p in PRIMES_2000
            if vp_int(B[rank_of_apparition(0, 1, p)], p) > 1]
    excC = [(p, rank_of_apparition(1, 3, p)) for p in PRIMES_2000
            if rank_of_apparition(1, 3, p)
            and vp_int(C[rank_of_apparition(1, 3, p)], p) > 1]
    print("v_p(B_{z_p})>1 (p<=2000):", excB, " v_p(C_{w_p})>1:", excC)
    bad = tot = 0
    for p in primes_upto(200):
        z = rank_of_apparition(0, 1, p)
        for m in range(1, 50):
            if z * m <= N:
                tot += 1
                bad += vp_int(B[z * m], p) != vp_int(B[z], p) + vp_int(m, p)
    print(f"v_p(B_{{z m}})=v_p(B_z)+v_p(m): {bad} violations / {tot}")
    bad = tot = 0
    for p in primes_upto(200):
        w = rank_of_apparition(1, 3, p)
        if not w:
            continue
        for m in range(25):
            n = w * (2 * m + 1)
            if n <= N:
                tot += 1
                bad += vp_int(C[n], p) != vp_int(C[w], p) + vp_int(2 * m + 1, p)
    print(f"v_p(C_{{w(2m+1)}})=v_p(C_w)+v_p(2m+1): {bad} violations / {tot}")


def table8_densities():
    print("\n== 8. Empirical densities from the derived rules, p<=100000 ==")
    ps = primes_upto(100000)
    b_ok = [p for p in ps if balancing_good(p)]
    c_dold = [p for p in ps if lucas_dold_good(p)]
    c_real = [p for p in ps if lucas_realizable_pred(p)]
    for name, s, target in [("B Dold=realizable", b_ok, Fraction(1, 2)),
                            ("C Dold", c_dold, Fraction(3, 4)),
                            ("C realizable", c_real, Fraction(7, 12))]:
        frac = Fraction(len(s), len(ps))
        print(f"{name}: {len(s)}/{len(ps)} = {float(frac):.6f} "
              f"(abstract density {target} = {float(target):.6f})")
    c1 = [p for p in ps if p % 8 == 1]
    share = sum(1 for p in c1 if lucas_realizable_pred(p))
    print(f"class 1 mod 8 C-realizable share: {share}/{len(c1)} "
          f"= {share/len(c1):.6f} (1/3 = {1/3:.6f})")


def table9_ablations():
    print("\n== 9. Ablations, p<=200, n<=1500 ==")
    n2 = 1500
    mu2, divs2 = mobius_sieve(n2), divisors_list(n2)
    for name, a in ablation_sequences(n2).items():
        okD, okR = [], []
        for p in primes_upto(200):
            r = analyse_local(a, p, n2, mu2, divs2)
            if r["dold_witness"] is None:
                okD.append(p)
                if r["sign_witness"] is None:
                    okR.append(p)
        print(f"{name:24s} Dold {len(okD):2d}/46  realizable {len(okR):2d}/46  "
              f"Dold classes mod8 {dict(sorted(Counter(p % 8 for p in okD if p > 2).items()))}")


def table10_global():
    print("\n== 10. Global Dold defects (not local) ==")
    n2 = 500
    mu2, divs2 = mobius_sieve(n2), divisors_list(n2)
    for name, a in [("B", B), ("C", C)]:
        L = dold_L(a, mu2, divs2, n2)
        bad = [n for n in range(1, n2 + 1) if L[n] % n != 0]
        print(f"{name}: L_n mod n != 0 at {len(bad)}/{n2} n<=500; "
              f"first {bad[:8]}; min L_n = {min(L[1:])}")


def main():
    t0 = time.time()
    table1_identities()
    resB = census(B, PRIMES_2000)
    resC = census(C, PRIMES_2000)
    table2_balancing_census(resB)
    table3_lucas_census(resC)
    table4_fail(resB, resC)
    table5_ranks()
    table6_class1_mechanism(resC)
    table7_lte()
    table8_densities()
    table9_ablations()
    table10_global()
    print(f"\nTotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
