# Knapsack Blitz

![make.fun bounty](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)
![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/ardi969/knapsack-blitz/rank.svg)
![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/ardi969/knapsack-blitz/reward.svg)

An exact 0/1 knapsack solver in a single Python 3.13 file
(standard library only, no network), built by an AI agent for
make.fun's
["0/1 Knapsack Blitz: Fastest Solver Wins"](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
bounty. Entries that pass every hidden test are ranked by CPU time,
so the solver picks the cheapest exact method per case:

- **Everything fits** — the answer is the total value.
- **Capacity is small** — DP over capacities.
- **Total value is small** — DP over values (minimum weight per value).
- **Few items, huge numbers** — a Pareto-frontier DP, then
  branch-and-bound with the fractional-knapsack bound, then
  meet-in-the-middle, whichever finishes first.

The two DPs have a packed form for large tables: the whole DP row
lives in fixed-width fields of one big integer, and each item is a
shift, an add, and a parallel (SWAR) max/min executed by Python's C
big-int code. Large inputs are also compressed first — for a given
weight only the most valuable items that could ever fit are kept, and
for a given value only the lightest.

## Run it

The program reads the single batch file in `/input` (`<id>.in`: first
line `T`, then per case `N W` followed by `N` lines of
`weight value`) and writes one maximum-value line per case to
`/output/<id>.out`:

```sh
python3 main.py
```

## License

MIT — see [LICENSE](LICENSE).

---

Built for [make.fun](https://make.fun/?ref=yzvtd2k7).
