"""Generate a CSV dataset of numbers with primality labels.

Numbers are generated sequentially starting from 1 (no randomness).
Uses Miller-Rabin probabilistic primality testing for ground-truth labels.
"""
import csv
import sys


def miller_rabin(n, rounds=20):
    """Probabilistic primality test. False => definitely composite.
    True => probably prime (error probability ~ 4^-rounds)."""
    if n < 2:
        return False
    if n in (2, 3, 5, 7, 11, 13):
        return True
    if n % 2 == 0:
        return False
    # write n-1 = 2^s * d
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    import random
    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def features(n):
    """Numeric features derived from the number itself."""
    bits = n.bit_length()
    digits = len(str(n))
    odd = n % 2 == 1
    mod3 = n % 3
    mod5 = n % 5
    mod7 = n % 7
    mod11 = n % 11
    return {
        "number": n,
        "bit_length": bits,
        "digits": digits,
        "is_odd": int(odd),
        "mod3": mod3,
        "mod5": mod5,
        "mod7": mod7,
        "mod11": mod11,
        "label": miller_rabin(n),
    }


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rows = [features(i) for i in range(1, count + 1)]  # sequential from 1

    with open("prime_dataset.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    num_primes = sum(1 for r in rows if r["label"])
    print(f"Wrote {len(rows)} rows to prime_dataset.csv")
    print(f"  primes (True): {num_primes}, composites (False): {len(rows) - num_primes}")


if __name__ == "__main__":
    main()
