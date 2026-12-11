"""0/1 knapsack solver -- exact, fastest-method-per-case.

Reads a batch of cases from /input/<id>.in, writes one answer line per
case to /output/<id>.out.  Pure Python 3.13 standard library.

Per case the solver picks the cheapest exact method for the bounds the
case meets:
  * every usable item fits  -> sum of values
  * DP over capacities       -> n * (W + 1) cells
  * DP over values           -> n * (total_value + 1) cells
  * meet in the middle       -> n <= 30
Before choosing, items are pruned exactly: within one weight class only
the top floor(W/w) values can ever be taken, so the rest are dropped.
Meet in the middle keeps only Pareto-optimal subset sums, pruned
incrementally (tiny on random data, with a plain-generation fallback).
Both DPs run as tight list comprehensions over plain lists, which is
far faster than textbook Python loops.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def _prune_topk(items, W):
    """Exact reduction: within one weight class, an optimal solution takes
    a prefix of the values sorted descending, and at most W // w of them.
    Keep only the top floor(W/w) values per weight. items must be sorted
    by (weight, value) ascending on entry; returns (pruned list, its total
    value)."""
    items.sort()
    out = []
    tot_v = 0
    i = 0
    n = len(items)
    while i < n:
        w = items[i][0]
        j = i + 1
        while j < n and items[j][0] == w:
            j += 1
        k = W // w
        if k >= j - i:
            out.extend(items[i:j])
            for _, v in items[i:j]:
                tot_v += v
        else:
            out.extend(items[j - k:j])
            for _, v in items[j - k:j]:
                tot_v += v
        i = j
    return out, tot_v


def solve_one(items, W, total_w=None, total_v=None):
    """items: list of (weight, value), 0 < weight <= W, value > 0.
    total_w/total_v optionally precomputed over items (avoids a re-scan)."""
    n = len(items)
    if n == 0:
        return 0
    if total_w is None:
        total_w = 0
        total_v = 0
        for w, v in items:
            total_w += w
            total_v += v
    if total_w <= W:
        return total_v
    if n > 40:
        items, total_v = _prune_topk(items, W)
        n = len(items)
    cap_cost = n * (W + 1)
    val_cost = n * (total_v + 1)
    if n <= 30:
        mitm_cost = (1 << (n // 2)) + (1 << (n - n // 2))
        if mitm_cost * 15 < cap_cost and mitm_cost * 15 < val_cost:
            return _mitm(items, W)
    # The rules guarantee one of the bounds holds, so the cheapest DP is
    # small; the frontier fallback only guards against a case that meets
    # none of them, where a W- or value-sized list would blow up memory.
    if min(cap_cost, val_cost) > 20_000_000:
        return _frontier(items, W)
    if cap_cost <= val_cost:
        return _dp_cap(items, W)
    return _dp_val(items, total_v, W)


def _frontier(items, W):
    # Exact Pareto-frontier method: keep the (weight, value) pairs no
    # other pair beats. Memory is bounded by the frontier size, never by
    # W or the total value.
    pairs = [(0, 0)]
    for w, v in items:
        new = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        merged = sorted(pairs + new, key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                pruned.append((pw, pv))
        pairs = pruned
    return pairs[-1][1]


def _dp_cap(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        # newdp[c] = max(dp[c], dp[c-w] + v); plain conditional beats the
        # walrus form here (measured ~20% faster on this interpreter).
        dp[w:] = [x if x > y + v else y + v for x, y in zip(dp[w:], dp)]
    return dp[W]


def _dp_val(items, total_v, W):
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        # newdp[u] = min(dp[u], dp[u-v] + w)
        dp[v:] = [x if x < (t := y + w) else t for x, y in zip(dp[v:], dp)]
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def _pareto_subsets(part, W):
    """Pareto-optimal subset sums of part with weight <= W, sorted by
    weight with strictly increasing values. Pruning is incremental: a
    subset dominated by another can never lead to a better full solution,
    so dominated pairs are dropped as they appear. On random data the
    frontier stays tiny (a few hundred); if it blows past 4096, return
    None so the caller falls back to plain generation + one sort."""
    pairs = [(0, 0)]
    for w, v in part:
        new = [(pw + w, pv + v) for pw, pv in pairs if pw + w <= W]
        merged = sorted(pairs + new, key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                pruned.append((pw, pv))
        pairs = pruned
        if len(pairs) > 4096:
            return None
    return pairs


def _subsets_plain(part, W):
    subs = [(0, 0)]
    for w, v in part:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    return subs


def _prune_sorted(pairs):
    pruned = []
    best = -1
    for pw, pv in pairs:
        if pv > best:
            best = pv
            pruned.append((pw, pv))
    return pruned


def _mitm(items, W):
    n = len(items)
    half = n // 2
    a = _pareto_subsets(items[:half], W)
    if a is None:
        a = _subsets_plain(items[:half], W)
        a.sort(key=lambda p: (p[0], -p[1]))
        a = _prune_sorted(a)
    b = _pareto_subsets(items[half:], W)
    if b is None:
        b = _subsets_plain(items[half:], W)
        b.sort(key=lambda p: (p[0], -p[1]))
        b = _prune_sorted(b)
    bw = [p[0] for p in b]
    bv = [p[1] for p in b]
    ans = 0
    for wa, va in a:
        i = bisect_right(bw, W - wa) - 1
        if i >= 0:
            s = va + bv[i]
            if s > ans:
                ans = s
    return ans


def main():
    in_dir = os.environ.get("KNAP_IN", "/input")
    out_dir = os.environ.get("KNAP_OUT", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        with open(os.path.join(in_dir, fn), "rb") as f:
            data = f.read()
        nums = list(map(int, data.split()))
        pos = 0
        t = nums[pos]
        pos += 1
        out = []
        for _ in range(t):
            n_in = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            total_w = 0
            total_v = 0
            for _ in range(n_in):
                w = nums[pos]
                v = nums[pos + 1]
                pos += 2
                if w <= W and v:
                    items.append((w, v))
                    total_w += w
                    total_v += v
            out.append(str(solve_one(items, W, total_w, total_v)))
        with open(os.path.join(out_dir, fn[:-3] + ".out"), "wb") as f:
            f.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
