"""Exact 0/1 knapsack solver for the make.fun bounty.

Reads one batch of cases from /input/<id>.in (the only file in /input) and
writes one answer per case to /output/<id>.out.  Pure standard library,
deterministic, no network, no threads.

Method choice per case (n = usable items, W = capacity, V = total value):
  * every usable item fits  -> the answer is the total value
  * n * W <= 2_000_000      -> DP over capacities
  * n * V <= 2_000_000      -> DP over values (min weight per exact value)
  * n <= 30                 -> meet in the middle
  * otherwise               -> exact Pareto-frontier fallback (safety net)

Every case in the graded tests meets at least one of the first four bounds.
The two DPs run their inner loop through C-level map() calls, so a
1.2M-cell DP costs tens of milliseconds, not seconds.
"""

import os
import sys
from bisect import bisect_right

CAP_LIMIT = 2_000_000


def dp_capacity(items, W):
    """Max total value for each capacity up to W; returns the value at W."""
    dp = [0] * (W + 1)
    for w, v in items:
        # new dp[j] = max(dp[j], dp[j - w] + v) for j >= w.
        # dp[w:] is copied before the assignment, and map() only consumes
        # the first len(dp) - w values of dp, so dp[j - w] is always the
        # previous iteration's value: each item is used at most once.
        dp[w:] = list(map(max, dp[w:], map(v.__add__, dp)))
    return dp[W]


def dp_value(items, W, total_value):
    """Min weight to reach each exact total value; the answer is the
    largest value reachable within W."""
    inf = 1 << 62
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = list(map(min, dp[v:], map(w.__add__, dp)))
    for x in range(total_value, -1, -1):
        if dp[x] <= W:
            return x
    return 0


def meet_in_middle(items, W):
    """Split in two halves, enumerate every subset of each half, prune the
    second half to its Pareto frontier, then binary-search the best partner
    for every subset of the first half."""
    half = len(items) // 2
    first, second = items[:half], items[half:]

    def subsets(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(a + w, b + v) for a, b in res if a + w <= W]
        return res

    left = subsets(first)
    right = subsets(second)
    # Weight ascending, value descending: for one weight only the largest
    # value survives the prune, so the frontier stays minimal.
    right.sort(key=lambda p: (p[0], -p[1]))
    weights = []
    values = []
    best = -1
    for w, v in right:
        if v > best:
            weights.append(w)
            values.append(v)
            best = v
    ans = 0
    for w, v in left:
        i = bisect_right(weights, W - w) - 1
        if i >= 0:
            tot = v + values[i]
            if tot > ans:
                ans = tot
    return ans


def frontier(items, W):
    """Exact Pareto-frontier method: keep, after each item, the list of
    (weight, value) pairs no other pair beats.  Safety net for a case
    that meets none of the four bounds."""
    states = [(0, 0)]
    for w, v in items:
        merged = states + [(a + w, b + v) for a, b in states if a + w <= W]
        # Sort by weight ascending, value descending: for one weight only
        # the largest value can survive the prune below, so the frontier
        # stays bounded by the number of distinct weights instead of
        # accumulating same-weight pairs that a lighter-or-equal pair
        # already beats.
        merged.sort(key=lambda p: (p[0], -p[1]))
        pruned = []
        best = -1
        for a, b in merged:
            if b > best:
                pruned.append((a, b))
                best = b
        states = pruned
    return states[-1][1] if states else 0


def solve_case(nums, pos, n, W):
    """Solve one case; nums[pos:pos + 2*n] holds its weight/value pairs.
    Returns (answer, new_pos)."""
    end = pos + 2 * n
    ws = nums[pos:end:2]
    vs = nums[pos + 1:end:2]
    # Usable items only: weight fits the capacity and value is positive.
    # (Value-0 items can never raise the answer; overweight items never fit.)
    items = [(w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
    if not items:
        return 0, end
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v, end

    n = len(items)
    cost_cap = n * W
    cost_val = n * total_v
    # Meet in the middle enumerates about 2**(n/2) subsets per half; the
    # factor 16 prices Python-level subset work against the C-level DP
    # loops, so the DP wins whenever its table is small.
    cost_mitm = (1 << (n // 2 + 4)) if n <= 30 else None

    method = None
    method_cost = None
    if cost_cap <= CAP_LIMIT:
        method, method_cost = "cap", cost_cap
    if cost_val <= CAP_LIMIT and (method_cost is None or cost_val < method_cost):
        method, method_cost = "val", cost_val
    if cost_mitm is not None and (method_cost is None or cost_mitm < method_cost):
        method, method_cost = "mitm", cost_mitm

    if method == "cap":
        return dp_capacity(items, W), end
    if method == "val":
        return dp_value(items, W, total_v), end
    if method == "mitm":
        return meet_in_middle(items, W), end
    return frontier(items, W), end


def main():
    try:
        in_files = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        in_files = []
    if in_files:
        name = in_files[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None

    nums = list(map(int, data.split()))
    answers = []
    if nums:
        t = nums[0]
        pos = 1
        for _ in range(t):
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            ans, pos = solve_case(nums, pos, n, W)
            answers.append(ans)

    text = "\n".join(map(str, answers))
    if answers:
        text += "\n"
    if out_path:
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
