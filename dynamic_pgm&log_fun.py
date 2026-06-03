import csv
import math
import sys
import os


# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_fico_data(filepath: str) -> tuple[list[int], list[int]]:
    """Return parallel lists of (fico_scores, defaults)."""
    scores, defaults = [], []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                scores.append(int(float(row["fico_score"])))
                defaults.append(int(row["default"]))
            except (ValueError, KeyError):
                continue
    return scores, defaults


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PRECOMPUTE CUMULATIVE STATISTICS  (over sorted unique FICO values)
# ─────────────────────────────────────────────────────────────────────────────

def build_sorted_stats(scores: list[int], defaults: list[int]):
    """
    Sort unique FICO scores and compute:
      - cum_n[i]  : cumulative count up to and including index i
      - cum_k[i]  : cumulative defaults up to and including index i
      - cum_sq[i] : cumulative sum-of-squares of scores up to index i
    Returns (sorted_scores, cum_n, cum_k, cum_sq)
    """
    from collections import defaultdict
    bucket: dict[int, list] = defaultdict(lambda: [0, 0])  # score -> [count, defaults]
    for s, d in zip(scores, defaults):
        bucket[s][0] += 1
        bucket[s][1] += d

    sorted_scores = sorted(bucket.keys())
    n = len(sorted_scores)

    cum_n  = [0] * n
    cum_k  = [0] * n
    cum_sq = [0.0] * n

    for i, sc in enumerate(sorted_scores):
        cnt, def_ = bucket[sc]
        cum_n[i]  = (cum_n[i-1]  if i > 0 else 0) + cnt
        cum_k[i]  = (cum_k[i-1]  if i > 0 else 0) + def_
        cum_sq[i] = (cum_sq[i-1] if i > 0 else 0.0) + cnt * sc * sc

    return sorted_scores, cum_n, cum_k, cum_sq


def range_stats(cum_n, cum_k, cum_sq, lo: int, hi: int):
    """
    O(1) stats for the slice [lo, hi] (inclusive indices into sorted_scores).
    Returns (n, k, sum_sq) for that range.
    """
    n   = cum_n[hi]  - (cum_n[lo-1]  if lo > 0 else 0)
    k   = cum_k[hi]  - (cum_k[lo-1]  if lo > 0 else 0)
    sq  = cum_sq[hi] - (cum_sq[lo-1] if lo > 0 else 0.0)
    return n, k, sq


# ─────────────────────────────────────────────────────────────────────────────
# 3.  COST FUNCTIONS FOR A SINGLE BUCKET  [lo..hi]
# ─────────────────────────────────────────────────────────────────────────────

def mse_cost(sorted_scores, cum_n, cum_k, cum_sq, lo: int, hi: int) -> float:
    """
    MSE contribution of bucket [lo..hi]:
      sum_i (score_i - mean)^2  =  sum_sq - n * mean^2
    """
    n, k, sq = range_stats(cum_n, cum_k, cum_sq, lo, hi)
    if n == 0:
        return 0.0
    # sum of scores in range (need separate cumulative sum)
    # We'll pass it in via a closure — handled in wrapper below
    return None   # placeholder; see mse_cost_full below


def _build_cum_s(sorted_scores, cum_n):
    """Cumulative weighted score sum."""
    from collections import defaultdict
    # already have cum_n; rebuild cum_s
    return None


def ll_cost(cum_n, cum_k, lo: int, hi: int) -> float:
    """
    Log-likelihood contribution of bucket [lo..hi] (negated for minimization).
    LL = k*ln(p) + (n-k)*ln(1-p)  where p = k/n
    Returns -LL  (so we minimize this cost).
    """
    n, k, _ = range_stats(cum_n, cum_k, None, lo, hi)
    if n == 0:
        return 0.0
    p = k / n
    # Edge cases: pure bucket (all default or all non-default)
    if p <= 0.0 or p >= 1.0:
        return 0.0    # log-likelihood is 0 for a pure bucket
    return -(k * math.log(p) + (n - k) * math.log(1 - p))


def range_stats_simple(cum_n, cum_k, lo, hi):
    n = cum_n[hi] - (cum_n[lo-1] if lo > 0 else 0)
    k = cum_k[hi] - (cum_k[lo-1] if lo > 0 else 0)
    return n, k


# ─────────────────────────────────────────────────────────────────────────────
# 4.  DYNAMIC PROGRAMMING SOLVER  (works for both MSE and LL)
# ─────────────────────────────────────────────────────────────────────────────

def dp_quantize(sorted_scores: list[int],
                cum_n: list[int],
                cum_k: list[int],
                cum_sq: list[float],
                cum_s: list[float],
                n_buckets: int,
                method: str = "ll") -> list[int]:
    """
    Dynamic programming quantization.

    State:  dp[i][b] = minimum cost to partition sorted_scores[0..i]
                       into exactly b buckets.
    Transition:
            dp[i][b] = min over j<i of  dp[j-1][b-1] + cost(j, i)

    Returns list of boundary indices (into sorted_scores) of length n_buckets-1.
    The boundaries are the LAST index of each bucket (except the final one).
    """
    m = len(sorted_scores)
    INF = float("inf")

    # cost(lo, hi) for a single bucket
    def cost(lo, hi):
        if method == "mse":
            n, k, sq = range_stats(cum_n, cum_k, cum_sq, lo, hi)
            if n == 0:
                return 0.0
            s = cum_s[hi] - (cum_s[lo-1] if lo > 0 else 0.0)
            mean = s / n
            return sq - n * mean * mean      # = sum (xi - mean)^2
        else:   # log-likelihood
            n, k = range_stats_simple(cum_n, cum_k, lo, hi)
            if n == 0:
                return 0.0
            p = k / n
            if p <= 0.0 or p >= 1.0:
                return 0.0
            return -(k * math.log(p) + (n - k) * math.log(1 - p))

    # dp[i][b] = best cost for indices 0..i with b buckets
    # back[i][b] = j such that the last bucket is [j..i]
    dp   = [[INF] * (n_buckets + 1) for _ in range(m)]
    back = [[0]   * (n_buckets + 1) for _ in range(m)]

    # Base: 1 bucket covers [0..i]
    for i in range(m):
        dp[i][1]   = cost(0, i)
        back[i][1] = 0

    # Fill
    for b in range(2, n_buckets + 1):
        for i in range(b - 1, m):
            for j in range(b - 1, i + 1):
                c = dp[j-1][b-1] + cost(j, i) if j > 0 else (INF if b > 1 else cost(0, i))
                if j == b - 1:
                    prev = dp[j-1][b-1] if j > 0 else 0.0
                    c = prev + cost(j, i)
                if c < dp[i][b]:
                    dp[i][b]   = c
                    back[i][b] = j

    # Traceback boundary indices
    boundaries = []
    i, b = m - 1, n_buckets
    while b > 1:
        j = back[i][b]
        boundaries.append(j - 1)   # last index of the previous bucket
        i = j - 1
        b -= 1
    boundaries.reverse()

    return boundaries, dp[m-1][n_buckets]


# ─────────────────────────────────────────────────────────────────────────────
# 5.  BUILD RATING MAP
# ─────────────────────────────────────────────────────────────────────────────

def build_rating_map(sorted_scores: list[int],
                     boundary_indices: list[int],
                     n_buckets: int) -> list[tuple[int, int, int]]:
    """
    Convert boundary indices into (fico_low, fico_high, rating) triples.
    Rating 1 = highest FICO (best credit), Rating N = lowest FICO (worst).
    """
    # boundary_indices: last index of each bucket except the last
    splits = boundary_indices + [len(sorted_scores) - 1]
    buckets = []
    prev = 0
    for idx in splits:
        buckets.append((sorted_scores[prev], sorted_scores[idx]))
        prev = idx + 1

    # Assign ratings: lowest FICO range = highest rating number (worst credit)
    rated = []
    n = len(buckets)
    for i, (lo, hi) in enumerate(buckets):
        rating = n - i        # bucket 0 (lowest FICO) → rating N (worst)
        rated.append((lo, hi, rating))
    return rated


def score_to_rating(fico: int, rating_map: list[tuple[int, int, int]]) -> int:
    """Look up the rating for a given FICO score."""
    for lo, hi, rating in rating_map:
        if lo <= fico <= hi:
            return rating
    # Extrapolate to nearest boundary
    if fico < rating_map[0][0]:
        return rating_map[0][2]
    return rating_map[-1][2]


# ─────────────────────────────────────────────────────────────────────────────
# 6.  BUCKET STATISTICS FOR DISPLAY
# ─────────────────────────────────────────────────────────────────────────────

def bucket_stats(scores, defaults, rating_map):
    from collections import defaultdict
    buckets = {r: {"lo": lo, "hi": hi, "n": 0, "k": 0}
               for lo, hi, r in rating_map}
    for s, d in zip(scores, defaults):
        r = score_to_rating(s, rating_map)
        buckets[r]["n"] += 1
        buckets[r]["k"] += d
    return buckets


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def bar(val, max_val, width=20):
    filled = int(round(val / max_val * width)) if max_val > 0 else 0
    return "█" * filled + "░" * (width - filled)


def main():
    filepath  = sys.argv[1] if len(sys.argv) > 1 else "Task_3_and_4_Loan_Data.csv"
    n_buckets = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    if not os.path.exists(filepath):
        print(f"[Error] File not found: {filepath}")
        sys.exit(1)

    print(f"\nLoading data from : {filepath}")
    scores, defaults = load_fico_data(filepath)
    print(f"Records           : {len(scores)}")
    print(f"Defaults          : {sum(defaults)} ({sum(defaults)/len(defaults):.1%})")
    print(f"FICO range        : {min(scores)} – {max(scores)}")
    print(f"Number of buckets : {n_buckets}")

    # Build cumulative stats
    sorted_scores, cum_n, cum_k, cum_sq = build_sorted_stats(scores, defaults)

    # Cumulative score sum (for MSE mean calculation)
    cum_s = [0.0] * len(sorted_scores)
    from collections import defaultdict
    sc_cnt: dict = defaultdict(int)
    for s in scores:
        sc_cnt[s] += 1
    for i, sc in enumerate(sorted_scores):
        cum_s[i] = (cum_s[i-1] if i > 0 else 0.0) + sc_cnt[sc] * sc

    W = 68

    # ── METHOD 1: MSE ────────────────────────────────────────────────────────
    print(f"\n{'═'*W}")
    print("  METHOD 1: MSE Minimization (Dynamic Programming)")
    print(f"{'═'*W}")
    print("  Finding optimal bucket boundaries that minimize squared error...")

    mse_bounds, mse_cost_val = dp_quantize(
        sorted_scores, cum_n, cum_k, cum_sq, cum_s, n_buckets, method="mse")
    mse_map = build_rating_map(sorted_scores, mse_bounds, n_buckets)
    mse_stats = bucket_stats(scores, defaults, mse_map)

    print(f"\n  Total MSE cost : {mse_cost_val:,.2f}")
    print(f"\n  {'Rating':<8} {'FICO Range':<16} {'Count':>7} {'Defaults':>9} {'Default Rate':>13}  {'Distribution'}")
    print(f"  {'─'*8} {'─'*16} {'─'*7} {'─'*9} {'─'*13}  {'─'*22}")
    max_n = max(v["n"] for v in mse_stats.values())
    for rating in sorted(mse_stats.keys()):
        v = mse_stats[rating]
        dr = v["k"] / v["n"] if v["n"] > 0 else 0
        print(f"  {rating:<8} {v['lo']:>4} – {v['hi']:>4}      "
              f"{v['n']:>7,} {v['k']:>9,} {dr:>12.2%}  {bar(v['n'], max_n)}")

    # ── METHOD 2: LOG-LIKELIHOOD ─────────────────────────────────────────────
    print(f"\n{'═'*W}")
    print("  METHOD 2: Log-Likelihood Maximization (Dynamic Programming)")
    print(f"{'═'*W}")
    print("  Finding optimal bucket boundaries that maximize log-likelihood...")

    ll_bounds, ll_cost_val = dp_quantize(
        sorted_scores, cum_n, cum_k, cum_sq, cum_s, n_buckets, method="ll")
    ll_map = build_rating_map(sorted_scores, ll_bounds, n_buckets)
    ll_stats = bucket_stats(scores, defaults, ll_map)

    print(f"\n  Total -LL cost : {ll_cost_val:,.4f}  (maximized LL = {-ll_cost_val:,.4f})")
    print(f"\n  {'Rating':<8} {'FICO Range':<16} {'Count':>7} {'Defaults':>9} {'Default Rate':>13}  {'Distribution'}")
    print(f"  {'─'*8} {'─'*16} {'─'*7} {'─'*9} {'─'*13}  {'─'*22}")
    max_n2 = max(v["n"] for v in ll_stats.values())
    for rating in sorted(ll_stats.keys()):
        v = ll_stats[rating]
        dr = v["k"] / v["n"] if v["n"] > 0 else 0
        print(f"  {rating:<8} {v['lo']:>4} – {v['hi']:>4}      "
              f"{v['n']:>7,} {v['k']:>9,} {dr:>12.2%}  {bar(v['n'], max_n2)}")

    # ── COMPARISON ───────────────────────────────────────────────────────────
    print(f"\n{'═'*W}")
    print("  COMPARISON: MSE vs LOG-LIKELIHOOD BOUNDARIES")
    print(f"{'═'*W}")
    print(f"\n  {'Rating':<8} {'MSE Boundary':>14} {'LL Boundary':>14}")
    print(f"  {'─'*8} {'─'*14} {'─'*14}")
    for i, (mse_row, ll_row) in enumerate(zip(mse_map, ll_map)):
        print(f"  {mse_row[2]:<8} {mse_row[0]:>4}–{mse_row[1]:<4}        "
              f"{ll_row[0]:>4}–{ll_row[1]:<4}")

    # ── USAGE DEMO ───────────────────────────────────────────────────────────
    print(f"\n{'═'*W}")
    print("  RATING MAP USAGE — Sample FICO Lookups (Log-Likelihood map)")
    print(f"{'═'*W}")
    sample_ficos = [450, 510, 560, 610, 650, 680, 720, 760, 800]
    print(f"\n  {'FICO Score':>12}  {'Rating':>8}  {'Interpretation'}")
    print(f"  {'─'*12}  {'─'*8}  {'─'*30}")
    interp = {1: "Lowest risk",2: "Low risk",3: "Medium risk",
               4: "High risk", 5: "Highest risk"}
    for fico in sample_ficos:
        r = score_to_rating(fico, ll_map)
        print(f"  {fico:>12}  {r:>8}  {interp.get(r, f'Risk tier {r}')}")

    # ── EXPORTED FUNCTION DEMO ───────────────────────────────────────────────
    print(f"\n{'═'*W}")
    print("  HOW TO USE  score_to_rating()  IN YOUR OWN CODE")
    print(f"{'═'*W}")
    print("""
  from fico_rating_map import load_fico_data, build_sorted_stats
  from fico_rating_map import dp_quantize, build_rating_map, score_to_rating

  scores, defaults = load_fico_data("Task_3_and_4_Loan_Data.csv")
  sorted_scores, cum_n, cum_k, cum_sq = build_sorted_stats(scores, defaults)
  # ... build cum_s as in main() ...
  bounds, _ = dp_quantize(sorted_scores, cum_n, cum_k, cum_sq, cum_s,
                           n_buckets=5, method="ll")
  rating_map = build_rating_map(sorted_scores, bounds, n_buckets=5)

  rating = score_to_rating(fico=685, rating_map=rating_map)
  # rating 1 = best credit, 5 = worst credit
""")

    print(f"{'═'*W}\n")
    return ll_map   # return the LL map as the primary output


if __name__ == "__main__":
    main()