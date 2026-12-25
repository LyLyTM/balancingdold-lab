import unittest
from math import gcd

from balancingdold.core import (
    ablation_sequences, analyse_local, balancing, balancing_good,
    balancing_pair, divisors_list, dold_L, fail_balancing_pred,
    fail_lucas_pred, lucas_balancing, lucas_dold_good,
    lucas_realizable_pred, mobius_sieve, order_eps, primes_upto,
    rank_of_apparition, recurrence, ring_pow, v2, vp_int,
)

N = 4000
MU = mobius_sieve(N)
DIVS = divisors_list(N)
B = balancing(N)
C = lucas_balancing(N)
PRIMES = primes_upto(2000)


class TestSequences(unittest.TestCase):
    def test_first_terms(self):
        self.assertEqual(B[:8], [0, 1, 6, 35, 204, 1189, 6930, 40391])
        self.assertEqual(C[:8], [1, 3, 17, 99, 577, 3363, 19601, 114243])

    def test_pell_equation(self):
        for n in range(200):
            self.assertEqual(C[n] ** 2 - 8 * B[n] ** 2, 1)

    def test_ring_closed_form(self):
        for n in range(100):
            self.assertEqual(balancing_pair(n), (B[n], C[n]))

    def test_pell_relation(self):
        pell = recurrence(0, 1, 2, -1, 400)
        for n in range(200):
            self.assertEqual(2 * B[n], pell[2 * n])

    def test_gcd_law(self):
        for m in range(1, 40):
            for n in range(1, 40):
                self.assertEqual(gcd(B[m], B[n]), B[gcd(m, n)])

    def test_mobius(self):
        self.assertEqual([MU[n] for n in range(1, 11)],
                         [1, -1, -1, 0, -1, 1, -1, 0, 0, 1])


class TestBalancingCensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = {p: analyse_local(B, p, N, MU, DIVS) for p in PRIMES}

    def test_good_set(self):
        good = [p for p in PRIMES if self.res[p]["dold_witness"] is None]
        self.assertEqual(good, [p for p in PRIMES if balancing_good(p)])
        self.assertEqual(len(good), 147)

    def test_sign_never_fails(self):
        for p in PRIMES:
            self.assertIsNone(self.res[p]["sign_witness"], p)

    def test_realizable_equals_dold(self):
        real = [p for p in PRIMES
                if self.res[p]["dold_witness"] is None
                and self.res[p]["sign_witness"] is None]
        self.assertEqual(len(real), 147)

    def test_witness_examples(self):
        self.assertEqual(self.res[2]["dold_witness"], (2, 1))
        self.assertEqual(self.res[5]["dold_witness"], (3, 4))
        # p=13 is exceptional: v_13(B_7)=2 makes L_7=168 divisible by 7,
        # so the first witness is delayed to n=91.
        self.assertEqual(self.res[13]["dold_witness"], (91, 2028))

    def test_fail_multiplier(self):
        for p in PRIMES:
            self.assertEqual(self.res[p]["fail"], fail_balancing_pred(p), p)


class TestLucasCensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = {p: analyse_local(C, p, N, MU, DIVS) for p in PRIMES}

    def test_dold_set(self):
        dold = [p for p in PRIMES if self.res[p]["dold_witness"] is None]
        self.assertEqual(dold, [p for p in PRIMES if lucas_dold_good(p)])
        self.assertEqual(len(dold), 227)

    def test_realizable_set(self):
        real = [p for p in PRIMES
                if self.res[p]["dold_witness"] is None
                and self.res[p]["sign_witness"] is None]
        self.assertEqual(real, [p for p in PRIMES if lucas_realizable_pred(p)])
        self.assertEqual(len(real), 177)

    def test_fail_multiplier(self):
        for p in PRIMES:
            self.assertEqual(self.res[p]["fail"], fail_lucas_pred(p), p)

    def test_classes_5_7_trivial(self):
        for p in [p for p in PRIMES if p % 8 in (5, 7)][:30]:
            r = analyse_local(C, p, 500, MU, DIVS)
            self.assertTrue(all(r["b"][n] == 1 for n in range(1, 501)), p)
            self.assertEqual(r["L"][1], 1)
            self.assertTrue(all(r["L"][n] == 0 for n in range(2, 501)), p)

    def test_class1_sign_mechanism(self):
        for p in PRIMES:
            if p % 8 != 1:
                continue
            w = rank_of_apparition(1, 3, p)
            self.assertEqual(w is not None, v2(order_eps(p)) >= 2, p)
            self.assertEqual(self.res[p]["sign_witness"] is not None,
                             w is not None, p)
            if w is not None:
                self.assertEqual(self.res[p]["sign_witness"], (2 * w, 1 - p), p)

    def test_p3_sign_witness(self):
        self.assertEqual(self.res[3]["sign_witness"], (2, -2))
        self.assertIsNone(self.res[3]["dold_witness"])


class TestRanksAndLTE(unittest.TestCase):
    def test_rank_divisibility_and_parity(self):
        for p in PRIMES:
            if p == 2:
                continue
            z = rank_of_apparition(0, 1, p)
            if p % 8 in (1, 7):
                self.assertEqual((p - 1) % z, 0, p)
            else:
                self.assertEqual((p + 1) % z, 0, p)
            if p % 8 == 3:
                self.assertEqual(z % 2, 0, p)
            if p % 8 in (5, 7):
                self.assertEqual(z % 2, 1, p)

    def test_lucas_rank_existence_by_class(self):
        for p in PRIMES:
            if p % 8 in (5, 7):
                self.assertIsNone(rank_of_apparition(1, 3, p), p)
            if p % 8 == 3:
                self.assertIsNotNone(rank_of_apparition(1, 3, p), p)

    def test_exceptional_valuations(self):
        exc = [p for p in PRIMES
               if vp_int(B[rank_of_apparition(0, 1, p)], p) > 1]
        self.assertEqual(exc, [13, 31])
        exc_c = [p for p in PRIMES
                 if rank_of_apparition(1, 3, p)
                 and vp_int(C[rank_of_apparition(1, 3, p)], p) > 1]
        self.assertEqual(exc_c, [])

    def test_lte_balancing(self):
        for p in primes_upto(200):
            z = rank_of_apparition(0, 1, p)
            for m in range(1, 50):
                if z * m <= N:
                    self.assertEqual(vp_int(B[z * m], p),
                                     vp_int(B[z], p) + vp_int(m, p), (p, m))

    def test_lte_lucas(self):
        for p in primes_upto(200):
            w = rank_of_apparition(1, 3, p)
            if not w:
                continue
            for m in range(25):
                n = w * (2 * m + 1)
                if n <= N:
                    self.assertEqual(vp_int(C[n], p),
                                     vp_int(C[w], p) + vp_int(2 * m + 1, p),
                                     (p, m))

    def test_order_eps_examples(self):
        self.assertEqual(order_eps(7), 3)
        self.assertEqual(ring_pow((3, 2), order_eps(17), 17), (1, 0))
        self.assertGreaterEqual(v2(order_eps(17)), 2)
        self.assertLess(v2(order_eps(41)), 2)


class TestGlobalAndAblations(unittest.TestCase):
    def test_global_defects(self):
        n2 = 500
        mu2, divs2 = mobius_sieve(n2), divisors_list(n2)
        lb = dold_L(B, mu2, divs2, n2)
        lc = dold_L(C, mu2, divs2, n2)
        self.assertEqual(sum(1 for n in range(1, n2 + 1) if lb[n] % n), 298)
        self.assertTrue(all(lc[n] % n == 0 for n in range(1, n2 + 1)))
        self.assertGreaterEqual(min(lc[1:]), 3)

    def test_ablation_counts(self):
        n2 = 1500
        mu2, divs2 = mobius_sieve(n2), divisors_list(n2)
        expected = {
            "Pell P_n": (20, 20),
            "Pell half-companion": (15, 15),
            "Fibonacci": (20, 20),
            "Lucas": (33, 17),
            "Mersenne 2^n-1": (46, 46),
            "a_n = n": (0, 0),
            "B shifted B_{n+1}": (0, 0),
            "2 B_n": (22, 22),
            "C_n + 1": (46, 13),
        }
        for name, a in ablation_sequences(n2).items():
            ok_d = ok_r = 0
            for p in primes_upto(200):
                r = analyse_local(a, p, n2, mu2, divs2)
                if r["dold_witness"] is None:
                    ok_d += 1
                    if r["sign_witness"] is None:
                        ok_r += 1
            self.assertEqual((ok_d, ok_r), expected[name], name)


if __name__ == "__main__":
    unittest.main()
