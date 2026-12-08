"""Exact 0/1 knapsack solver.

Reads the single batch file in /input (<id>.in) and writes one answer
per case to /output (<id>.out).  Python 3.13, standard library only.

Method choice per case (every case meets at least one of the bounds in
the rules, so one of these is always fast):

* every usable item fits      -> answer is the total value;
* few items, huge numbers     -> meet in the middle with Pareto pruning;
* capacity is the small side  -> DP over capacities;
* total value is the small side -> DP over values (min weight per value).

The two DPs run in two forms: a plain list-comprehension loop for small
tables, and a packed form for large ones, where the whole DP row lives
in the fixed-width fields of one big integer and each item is a shift,
an add and a parallel (SWAR) max/min done by the C big-int code.
"""

import os
from bisect import bisect_right
from functools import cmp_to_key
from heapq import nlargest


def _cap_dp_list(ws, vs, cap):
    """Max value for each capacity 0..cap, plain row DP."""
    dp = [0] * (cap + 1)
    for w, v in zip(ws, vs):
        # dp[c] = max(dp[c], dp[c - w] + v); zip pairs dp[c] with dp[c-w].
        dp = dp[:w] + [a if a >= b + v else b + v
                       for a, b in zip(dp[w:], dp)]
    return dp[cap]


def _cap_dp_packed(ws, vs, cap, total_v):
    """Capacity DP with the row packed into big-int fields.

    Field c holds dp[c].  The field width leaves a guard bit above any
    reachable value (all values are <= total_v < 2**(width-1)), so the
    per-field add never carries into the next field and the parallel
    max below never borrows across fields.
    """
    width = total_v.bit_length() + 1
    if width < 2:
        width = 2
    fields = cap + 1
    # rep has a 1 bit at the base of every field; high at the guard bit.
    rep = ((1 << (fields * width)) - 1) // ((1 << width) - 1)
    high = rep << (width - 1)
    full = (1 << (fields * width)) - 1
    field_mask = (1 << width) - 1
    keep = {}  # weight -> mask of fields >= weight
    packed = 0
    for w, v in zip(ws, vs):
        mask = keep.get(w)
        if mask is None:
            mask = full ^ ((1 << (w * width)) - 1)
            keep[w] = mask
        cand = ((packed << (w * width)) + v * rep) & mask
        # Parallel max(packed, cand): the guard bit of each field of
        # (packed|high)-cand is set exactly where packed >= cand.
        ge = (((packed | high) - cand) & high) >> (width - 1)
        sel = ge * field_mask  # expand base bits to whole fields
        packed = (packed & sel) | (cand & ~sel)
    return (packed >> (cap * width)) & field_mask


def _value_dp_list(ws, vs, cap, total_v):
    """Min weight for each value 0..total_v, plain row DP."""
    inf = cap + 1  # anything above cap is as good as unreachable
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    for w, v in zip(ws, vs):
        dp = dp[:v] + [a if a <= b + w else b + w
                       for a, b in zip(dp[v:], dp)]
    for value in range(total_v, -1, -1):
        if dp[value] <= cap:
            return value
    return 0


def _value_dp_packed(ws, vs, cap, total_v, total_w):
    """Value DP packed into big-int fields (field v = min weight).

    The field width is a whole number of bytes so the finished row can
    be read back through to_bytes.  Unreachable fields hold a sentinel
    above every real weight and above the capacity, with a guard bit
    above that, so adds and the parallel min stay inside their fields.
    """
    biggest = total_w if total_w > cap else cap
    width = (biggest.bit_length() + 2 + 7) // 8 * 8
    fields = total_v + 1
    rep = ((1 << (fields * width)) - 1) // ((1 << width) - 1)
    high = rep << (width - 1)
    full = (1 << (fields * width)) - 1
    field_mask = (1 << width) - 1
    sentinel = 1 << (width - 2)
    packed = sentinel * rep - sentinel  # field 0 is 0, the rest sentinel
    keep = {}
    for w, v in zip(ws, vs):
        mask = keep.get(v)
        if mask is None:
            mask = full ^ ((1 << (v * width)) - 1)
            keep[v] = mask
        cand = ((packed << (v * width)) + w * rep) & mask
        # Parallel min(packed, cand): guard bit set where packed >= cand,
        # and there cand is the smaller one.
        ge = (((packed | high) - cand) & high) >> (width - 1)
        sel = ge * field_mask
        packed = (cand & sel) | (packed & ~sel)
    byte_width = width // 8
    row = packed.to_bytes(fields * byte_width, "little")
    for value in range(total_v, -1, -1):
        start = value * byte_width
        if int.from_bytes(row[start:start + byte_width], "little") <= cap:
            return value
    return 0


def _pareto(ws, vs, cap):
    """Nondominated (weight, value) subset sums of one half, sorted."""
    sw = [0]
    sv = [0]
    for w, v in zip(ws, vs):
        sw += [x + w for x in sw]
        sv += [x + v for x in sv]
    pairs = sorted((w, v) for w, v in zip(sw, sv) if w <= cap)
    fw = []
    fv = []
    best_v = -1
    for w, v in pairs:
        if v > best_v:
            fw.append(w)
            fv.append(v)
            best_v = v
    return fw, fv


def _sparse_frontier(ws, vs, cap, limit):
    """Pareto-frontier DP over all items; None if the frontier grows
    past limit (then meet in the middle is the cheaper exact method).
    The frontier holds nondominated (weight, value) pairs, both
    strictly increasing; each item merges it with a shifted copy."""
    fw = [0]
    fv = [0]
    for w, v in zip(ws, vs):
        room = bisect_right(fw, cap - w)
        sw = [x + w for x in fw[:room]]
        sv = [x + v for x in fv[:room]]
        nf_w = []
        nf_v = []
        w_append = nf_w.append
        v_append = nf_v.append
        i = j = 0
        len_f = len(fw)
        len_s = len(sw)
        best_v = -1
        while i < len_f or j < len_s:
            if j >= len_s or (i < len_f and (fw[i] < sw[j] or
                                             (fw[i] == sw[j] and
                                              fv[i] >= sv[j]))):
                cw = fw[i]
                cv = fv[i]
                i += 1
            else:
                cw = sw[j]
                cv = sv[j]
                j += 1
            if cv > best_v:
                w_append(cw)
                v_append(cv)
                best_v = cv
        if len(nf_w) > limit:
            return None
        fw = nf_w
        fv = nf_v
    return fv[-1]


def _branch_and_bound(ws, vs, cap, node_limit):
    """Exact DFS in value-density order with the fractional-knapsack
    upper bound; None if the node limit is hit (caller falls back).
    The bound is computed with integer arithmetic, rounded up, so it
    never prunes the optimum.  This is fast exactly where the sparse
    frontier explodes: values nearly proportional to weights make the
    fractional bound nearly tight."""
    order = sorted(range(len(ws)),
                   key=lambda i: vs[i] / ws[i], reverse=True)
    # Re-sort exactly: float density can misorder near-equal ratios,
    # and the fractional bound needs the true density order.
    order.sort(key=cmp_to_key(
        lambda a, b: (vs[b] * ws[a] > vs[a] * ws[b]) -
                     (vs[b] * ws[a] < vs[a] * ws[b])))
    sw = [ws[i] for i in order]
    sv = [vs[i] for i in order]
    n = len(sw)
    prefix_w = [0] * (n + 1)
    prefix_v = [0] * (n + 1)
    for i in range(n):
        prefix_w[i + 1] = prefix_w[i] + sw[i]
        prefix_v[i + 1] = prefix_v[i] + sv[i]
    # Greedy lower bound in density order.
    best = 0
    room = cap
    for w, v in zip(sw, sv):
        if w <= room:
            room -= w
            best += v
    nodes = 0
    # Stack entries: (index, room left, value so far).
    stack = [(0, cap, 0)]
    while stack:
        i, room, value = stack.pop()
        nodes += 1
        if nodes > node_limit:
            return None
        if value > best:
            best = value
        if i >= n:
            continue
        # Fractional bound for items i.. : take whole items while they
        # fit (prefix sums + bisect), then a rounded-up fraction.
        k = bisect_right(prefix_w, prefix_w[i] + room, i + 1, n + 1) - 1
        bound = value + (prefix_v[k] - prefix_v[i])
        if k < n:
            left = room - (prefix_w[k] - prefix_w[i])
            bound += (left * sv[k] + sw[k] - 1) // sw[k]
        if bound <= best:
            continue
        # Exclude branch first so the include branch is explored first.
        stack.append((i + 1, room, value))
        if sw[i] <= room:
            stack.append((i + 1, room - sw[i], value + sv[i]))
    return best


def _meet_in_the_middle(ws, vs, cap):
    mid = len(ws) // 2
    rw, rv = _pareto(ws[mid:], vs[mid:], cap)
    lw, lv = _pareto(ws[:mid], vs[:mid], cap)
    best = 0
    top_right = rv[-1]
    for w, v in zip(reversed(lw), reversed(lv)):
        if v + top_right <= best:
            break
        cand = v + rv[bisect_right(rw, cap - w) - 1]
        if cand > best:
            best = cand
    return best


def _solve_case(ws, vs, cap, total_w, total_v):
    n = len(ws)
    if n == 0 or total_v == 0:
        return 0
    if total_w <= cap:
        return total_v
    if n <= 30 and cap > 2000 and total_v > 2000:
        answer = _sparse_frontier(ws, vs, cap, 4096)
        if answer is not None:
            return answer
        answer = _branch_and_bound(ws, vs, cap, 15000)
        if answer is not None:
            return answer
        return _meet_in_the_middle(ws, vs, cap)
    if cap <= total_v:
        if n > 350:
            # At most cap//w items of weight w can ever be taken, so
            # only the most valuable ones of each weight matter.
            by_weight = {}
            for w, v in zip(ws, vs):
                by_weight.setdefault(w, []).append(v)
            ws = []
            vs = []
            for w, vals in by_weight.items():
                limit = cap // w
                if len(vals) > limit:
                    vals = nlargest(limit, vals)
                ws.extend([w] * len(vals))
                vs.extend(vals)
            n = len(ws)
            total_v = sum(vs)
        if n * cap >= 4000 and cap <= 1000000:
            return _cap_dp_packed(ws, vs, cap, total_v)
        return _cap_dp_list(ws, vs, cap)
    if n > 350:
        # For one value, an optimal set can be swapped to the lightest
        # items of that value, and only as many as can fit at all.
        by_value = {}
        for w, v in zip(ws, vs):
            by_value.setdefault(v, []).append(w)
        ws = []
        vs = []
        for v, weights in by_value.items():
            weights.sort()
            room = cap
            taken = 0
            for w in weights:
                if w > room:
                    break
                room -= w
                taken += 1
            ws.extend(weights[:taken])
            vs.extend([v] * taken)
        n = len(ws)
        total_v = sum(vs)
        total_w = sum(ws)
    if n * total_v >= 4000 and total_v <= 1000000:
        return _value_dp_packed(ws, vs, cap, total_v, total_w)
    return _value_dp_list(ws, vs, cap, total_v)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    answers = []
    pos = 1
    for _ in range(nums[0]):
        count = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        end = pos + 2 * count
        if count >= 200:
            # Slicing and comprehensions beat the index loop when a
            # case holds many items (the all-fit and compression cases).
            pairs = [(w, v) for w, v in zip(nums[pos:end:2],
                                            nums[pos + 1:end:2])
                     if v and w <= cap]
            ws = [w for w, v in pairs]
            vs = [v for w, v in pairs]
            total_w = sum(ws)
            total_v = sum(vs)
            pos = end
        else:
            ws = []
            vs = []
            w_append = ws.append
            v_append = vs.append
            total_w = 0
            total_v = 0
            while pos < end:
                w = nums[pos]
                v = nums[pos + 1]
                pos += 2
                if v and w <= cap:
                    w_append(w)
                    v_append(v)
                    total_w += w
                    total_v += v
        answers.append(str(_solve_case(ws, vs, cap, total_w, total_v)))
    return "\n".join(answers) + "\n"


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        data = handle.read()
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "w", encoding="ascii") as handle:
        handle.write(solve(data))


if __name__ == "__main__":
    main()
