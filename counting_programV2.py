#!/usr/bin/env python3
"""
counting_programV2.py
Deterministic weak-head reduction verifier and bounded search for one-point
combinator bases over SK and BCKW. Zero external dependencies.
"""

import argparse

# AST representation:
# Leaf: string ("S", "K", "B", "C", "W", or variable name like "x", "y", "z", "X")
# App: tuple (left, right)

def app(f, a):
    return (f, a)

def apps(*terms):
    res = terms[0]
    for t in terms[1:]:
        res = (res, t)
    return res

def leaf_size(term):
    if isinstance(term, str):
        return 1
    return leaf_size(term[0]) + leaf_size(term[1])

def subst_x(tree, X):
    if tree == "X":
        return X
    if isinstance(tree, str):
        return tree
    return (subst_x(tree[0], X), subst_x(tree[1], X))

def pretty(term):
    if isinstance(term, str):
        return term
    l, r = term
    ls = pretty(l)
    rs = pretty(r) if isinstance(r, str) else f"({pretty(r)})"
    return f"{ls}{rs}"

def spine(term):
    args = []
    curr = term
    while isinstance(curr, tuple):
        args.append(curr[1])
        curr = curr[0]
    args.reverse()
    return curr, args

def wh_step(term):
    head, args = spine(term)
    if head == "K" and len(args) >= 2:
        x, y = args[0], args[1]
        return apps(x, *args[2:]), True
    if head == "W" and len(args) >= 2:
        x, y = args[0], args[1]
        return apps(x, y, y, *args[2:]), True
    if head == "S" and len(args) >= 3:
        x, y, z = args[0], args[1], args[2]
        return apps((x, z), (y, z), *args[3:]), True
    if head == "B" and len(args) >= 3:
        x, y, z = args[0], args[1], args[2]
        return apps(x, (y, z), *args[3:]), True
    if head == "C" and len(args) >= 3:
        x, y, z = args[0], args[1], args[2]
        return apps(x, z, y, *args[3:]), True
    return term, False

def wh_reduce(term, max_steps=100, trace_lines=None):
    curr = term
    if trace_lines is not None:
        trace_lines.append(f"  0: {pretty(curr)}")
    for step in range(1, max_steps + 1):
        nxt, changed = wh_step(curr)
        if not changed:
            return curr, step - 1, True
        curr = nxt
        if trace_lines is not None:
            trace_lines.append(f"  {step}: {pretty(curr)}")
    _, changed = wh_step(curr)
    return curr, max_steps, not changed

# Primitive definitions
S, K, B, C, W = "S", "K", "B", "C", "W"
X = "X"

S_BCKW = apps(B, app(B, W), apps(B, B, C))

# Generators (all SK leaves written out; I = SKK)
SKK = apps(S, K, K)
PAIR_S = apps(S, SKK, app(K, S))           # S(SKK)(KS)
XKSK = apps(S, apps(S, apps(S, SKK, app(K, K)), app(K, S)), app(K, K))
XF = apps(S, PAIR_S, app(K, apps(S, app(K, K), K)))   # Fokker: \\f.fS(\\xyz.x)
XI = apps(S, PAIR_S, app(K, K))                       # Iota:   \\f.fSK
XS = apps(S, PAIR_S, app(K, app(K, K)))
X8 = apps(S, apps(S, S, app(K, app(K, K))), app(K, S))   # found by --search
X2 = apps(C, apps(C, app(W, K), S_BCKW), K)
X3 = apps(C, apps(C, apps(C, app(W, K), K), S_BCKW), K)

XX = app(X, X)
X_XX = app(X, XX)

# key: (label, signature, generator, T_K, T_S)
GENS = {
    "KSK": ("X_KSK", "SK", XKSK, app(XX, X), X_XX),
    "XF":  ("X_F (Fokker)", "SK", XF, XX, X_XX),
    "XI":  ("X_I (Iota)", "SK", XI, app(X, X_XX), app(X, app(X, X_XX))),
    "X8":  ("X_8", "SK", X8, app(X, app(X, XX)), app(X, app(X, app(X, XX)))),
    "XS":  ("X_S", "SK", XS, app(X, app(X, apps(X, X, X, X))), app(app(X, XX), X)),
    "X2":  ("BCKW 2-selector", "BCKW", X2, app(X, X_XX), app(X, app(X, X_XX))),
    "X3":  ("BCKW 3-selector", "BCKW", X3, app(XX, X), X_XX),
}

# Smaller-step, larger-tree K recovery for X_S: X(XXXX)XX
TK_XS_FAST = apps(X, apps(X, X, X, X), X, X)

# Regression test tree for X3: X(XXX)
TREG_X3 = app(X, apps(X, X, X))

TARGET_K = "x"
TARGET_S = apps(("x", "z"), ("y", "z"))

def all_trees(n, leaves):
    if n == 1:
        for l in leaves:
            yield l
        return
    for k in range(1, n):
        for left in all_trees(k, leaves):
            for right in all_trees(n - k, leaves):
                yield (left, right)

def x_trees_up_to(m):
    return [t for n in range(1, m + 1) for t in all_trees(n, ["X"])]

def run_bounded_search(max_n=8, max_x_leaves=5, step_cap=100):
    """Search SK generators. Also counts reductions stopped by the step cap."""
    x_trees = x_trees_up_to(max_x_leaves)
    total = capped = 0
    hits = []

    def recovers(cand, args, target):
        nonlocal capped
        for t in x_trees:
            nf, _, ok = wh_reduce(apps(subst_x(t, cand), *args), max_steps=step_cap)
            if not ok:
                capped += 1
            elif nf == target:
                return True
        return False

    for n in range(1, max_n + 1):
        for cand in all_trees(n, ["S", "K"]):
            total += 1
            if recovers(cand, ("x", "y"), TARGET_K) and recovers(cand, ("x", "y", "z"), TARGET_S):
                hits.append(pretty(cand))
    return total, hits, capped

def check_minimal(gen, tree, args, target, cap=5000):
    """Every X-tree with fewer leaves than `tree` must reach a WHNF other than target.
    A tree stopped by the cap would make the check inconclusive, so it fails."""
    checked = 0
    for t in x_trees_up_to(leaf_size(tree) - 1):
        nf, _, ok = wh_reduce(apps(subst_x(t, gen), *args), max_steps=cap)
        assert ok, f"inconclusive: cap reached for {pretty(t)}"
        assert nf != target, f"smaller recovery tree: {pretty(t)}"
        checked += 1
    return checked

def verify(key):
    label, sig, gen, tk, ts = GENS[key]
    nfk, dk, okk = wh_reduce(apps(subst_x(tk, gen), "x", "y"))
    nfs, ds, oks = wh_reduce(apps(subst_x(ts, gen), "x", "y", "z"))
    assert okk and nfk == TARGET_K, f"K recovery failed for {key}"
    assert oks and nfs == TARGET_S, f"S recovery failed for {key}"
    return (leaf_size(gen), leaf_size(tk), dk, leaf_size(ts), ds)

def dominates(a, b):
    return a != b and all(i <= j for i, j in zip(a, b))

def main():
    parser = argparse.ArgumentParser(description="Verify bounded one-point combinator counts.")
    parser.add_argument("--trace", nargs=2, metavar=("GEN", "TARGET"),
                        help="Trace GEN in {KSK, XF, XI, X8, XS, X2, X3}, TARGET in {K, S, REG (X3 only)}")
    parser.add_argument("--search", action="store_true",
                        help="Bounded search over SK terms of size <= 8")
    parser.add_argument("--all", action="store_true",
                        help="Table, minimality check, search, and one trace")
    args = parser.parse_args()

    if args.trace:
        gkey, tkey = args.trace[0].upper(), args.trace[1].upper()
        if gkey not in GENS:
            parser.error(f"unknown generator {gkey}")
        _, _, gen, tk, ts = GENS[gkey]
        if tkey == "K":
            start = apps(subst_x(tk, gen), "x", "y")
        elif tkey == "S":
            start = apps(subst_x(ts, gen), "x", "y", "z")
        elif tkey == "REG" and gkey == "X3":
            start = apps(subst_x(TREG_X3, gen), "x", "y")
        else:
            parser.error(f"invalid target {tkey} for {gkey}")
        t_lines = [f"Trace for {gkey}, target {tkey}:"]
        nf, steps, ok = wh_reduce(start, trace_lines=t_lines)
        t_lines.append(f"Result: {pretty(nf)} in {steps} steps (converged={ok})")
        print("\n".join(t_lines))
        return

    lines = [f"S_BCKW leaf size: {leaf_size(S_BCKW)}"]
    nf_sb, st_sb, ok_sb = wh_reduce(apps(S_BCKW, "x", "y", "z"))
    assert ok_sb and nf_sb == TARGET_S
    lines.append(f"S_BCKW x y z -> {pretty(nf_sb)} in {st_sb} steps\n")

    header = f"{'Generator':<16} | {'sig':<4} | |X| | |TK| | K steps | |TS| | S steps"
    lines += [header, "-" * len(header)]
    rows = {k: verify(k) for k in GENS}
    for k, r in rows.items():
        lines.append(f"{GENS[k][0]:<16} | {GENS[k][1]:<4} | {r[0]:>3} | {r[1]:>4} | {r[2]:>7} | {r[3]:>4} | {r[4]:>7}")

    for k, r in rows.items():
        by = [j for j, q in rows.items() if GENS[j][1] == GENS[k][1] and dominates(q, r)]
        lines.append(f"{k}: dominated within {GENS[k][1]} by {by}" if by else f"{k}: on the {GENS[k][1]} frontier")

    nf, d, ok = wh_reduce(apps(subst_x(TK_XS_FAST, XS), "x", "y"))
    assert ok and nf == TARGET_K
    lines.append(f"X_S, tree X(XXXX)XX ({leaf_size(TK_XS_FAST)} leaves): K in {d} steps")

    for argv, tgt in ((("x", "y"), ("K", "y")), (("x", "y", "z"), "y")):
        nf, d, ok = wh_reduce(apps(subst_x(TREG_X3, X3), *argv))
        assert ok and nf == tgt
        lines.append(f"Regression: X3(X3X3X3) {' '.join(argv)} -> {pretty(nf)} in {d} steps")

    if args.all:
        lines.append("\nMinimality of recovery trees:")
        for k, (label, _, gen, tk, ts) in GENS.items():
            a = check_minimal(gen, tk, ("x", "y"), TARGET_K)
            b = check_minimal(gen, ts, ("x", "y", "z"), TARGET_S)
            lines.append(f"  {label}: minimal ({a} smaller K trees, {b} smaller S trees rejected)")

    if args.search or args.all:
        total, hits, capped = run_bounded_search()
        lines.append(f"\nSearch (SK, |X|<=8, |T|<=5, cap=100): {total} terms, {len(hits)} bases {hits}, "
                     f"{capped} reductions stopped by the cap")

    if args.all:
        lines.append("\nTrace for X_F recovering K:")
        nf, steps, ok = wh_reduce(apps(subst_x(GENS["XF"][3], XF), "x", "y"), trace_lines=lines)
        lines.append(f"Result: {pretty(nf)} in {steps} steps (converged={ok})")

    output = "\n".join(lines)
    print(output)
    with open("counting_program_output.txt", "w", encoding="utf-8") as f:
        f.write(output + "\n")

if __name__ == "__main__":
    main()
