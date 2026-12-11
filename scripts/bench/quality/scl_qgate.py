#!/usr/bin/env python3
"""Q-gate for the optional SCL decoding lever (stdlib only, CPU only).

Arms are compared on the same labelled rows (paired):
  base  plain greedy decode
  null  lever on with a threshold that never triggers (ids must equal base)
  scl   lever on

Subcommands: build, extract, reduce, selftest (see README.md).

Results contract, one JSON object per line, any order, extra keys ignored:
  {"id", "text", "ids_sha", "decode_tokens", "decode_ms", "prefill_ms", "wall_ms"}
"""
import argparse
import json
import math
import random
import re
import sys

FAMILIES = ["arith", "time", "list", "algebra", "units", "string"]
STRATA = {"plain": ("none", 160), "think": ("low", 1024)}
WORDS = ("river stone cloud maple orange window garden silver pocket candle "
         "forest anchor bridge copper dragon engine feather ground harbor island "
         "jungle kettle ladder meadow needle ocean planet quartz rabbit saddle "
         "tunnel violet wagon yellow zephyr basket cactus donkey eagle falcon "
         "glacier hammer insect jacket kitten lemon mirror nutmeg olive pepper "
         "radish spider turtle umbrella valley walnut").split()
TAIL = (" End your reply with a final line exactly `Answer: <value>`, "
        "where <value> is {form}.")


# ---------------------------------------------------------------- generators

def _expr(rng, ops):
    """Random expression with `ops` operations; None if a value leaves |v| < 1000."""
    if ops == 0:
        v = rng.randint(2, 30)
        return str(v), v, False
    left_ops = rng.randint(0, ops - 1)
    ls, lv, lc = _expr(rng, left_ops)
    rs, rv, rc = _expr(rng, ops - 1 - left_ops)
    if ls is None or rs is None:
        return None, 0, False
    op = rng.choice("+-*")
    val = lv + rv if op == "+" else lv - rv if op == "-" else lv * rv
    if abs(val) >= 1000:
        return None, 0, False
    ls = "(%s)" % ls if lc else ls
    rs = "(%s)" % rs if rc else rs
    return "%s %s %s" % (ls, op, rs), val, True


def gen_arith(rng):
    while True:
        s, v, _ = _expr(rng, rng.randint(3, 5))
        if s is not None:
            break
    p = "Compute the value of %s. Work it out carefully." % s
    return p + TAIL.format(form="an integer"), str(v)


def _clock(minutes):
    minutes %= 1440
    h, m = divmod(minutes, 60)
    return "%02d:%02d %s" % ((h % 12) or 12, m, "am" if h < 12 else "pm")


def _dur(m):
    return "%d h %d min" % divmod(m, 60)


def gen_time(rng):
    h, m = rng.randint(1, 12), rng.randint(0, 59)
    ap = rng.choice(["am", "pm"])
    start = "%02d:%02d %s" % (h, m, ap)
    start_min = ((h % 12) + (12 if ap == "pm" else 0)) * 60 + m
    d1 = rng.randint(30, 400)
    total = d1
    text = "A trip starts at %s. The outbound leg takes %s." % (start, _dur(d1))
    if rng.random() < 0.6:
        w = rng.randint(10, 120)
        total += w
        text += " Then there is a wait of %s." % _dur(w)
    if rng.random() < 0.6:
        d3 = rng.randint(30, 400)
        total += d3
        text += " The return trip takes %s." % _dur(d3)
    text += " What time is it when the trip ends?"
    return text + TAIL.format(form="a time of the form hh:mm am or hh:mm pm"), \
        _clock(start_min + total)


def gen_list(rng):
    kind = rng.choice(["sum", "second", "above", "median"])
    n = rng.choice([9, 11, 13]) if kind == "median" else rng.randint(8, 14)
    xs = rng.sample(range(-50, 100), n)
    q = {"sum": "What is the sum of the even numbers in the list?",
         "second": "What is the second largest number in the list?",
         "median": "What is the median of the list?"}.get(kind)
    if kind == "above":
        t = rng.randint(-20, 60)
        q = "How many numbers in the list are strictly greater than %d?" % t
        ans = sum(1 for x in xs if x > t)
    elif kind == "sum":
        ans = sum(x for x in xs if x % 2 == 0)
    elif kind == "second":
        ans = sorted(xs)[-2]
    else:
        ans = sorted(xs)[n // 2]
    p = "Here is a list of integers: %s. %s" % (", ".join(map(str, xs)), q)
    return p + TAIL.format(form="an integer"), str(ans)


def gen_algebra(rng):
    a = rng.choice([v for v in range(-9, 10) if v])
    x = rng.randint(-20, 20)
    b = rng.choice([v for v in range(-50, 51) if v])
    c = a * x + b
    coef = {1: "", -1: "-"}.get(a, str(a))
    eq = "%sx %s %d = %d" % (coef, "+" if b > 0 else "-", abs(b), c)
    return "Solve %s for the integer x." % eq + TAIL.format(form="the integer x"), str(x)


def gen_units(rng):
    kind = rng.randrange(6)
    big, small = rng.randint(1, 40), rng.randint(1, 59)
    if kind in (0, 2, 4):  # compound -> single unit
        names = [("h", "min", 60, "minutes"), ("m", "cm", 100, "centimetres"),
                 ("kg", "g", 1000, "grams")][kind // 2]
        if names[2] == 100 or names[2] == 1000:
            small = rng.randint(1, names[2] - 1)
        p = "Convert %d %s %d %s to %s." % (big, names[0], small, names[1], names[3])
        return p + TAIL.format(form="an integer"), str(big * names[2] + small)
    names = [("minutes", "h", "min", 60), ("centimetres", "m", "cm", 100),
             ("grams", "kg", "g", 1000)][kind // 2]
    small = rng.randint(1, names[3] - 1)
    total = big * names[3] + small
    p = "Convert %d %s to %s and %s." % (total, names[0], names[1], names[2])
    form = "of the form `N %s M %s` with both numbers written out" % (names[1], names[2])
    return p + TAIL.format(form=form), "%d %s %d %s" % (big, names[1], small, names[2])


def gen_string(rng):
    if rng.random() < 0.5:
        ws = [rng.choice(WORDS) for _ in range(rng.randint(5, 8))]
        letter = rng.choice("aeiorst")
        p = "Count how many times the letter '%s' appears in these words: %s." % (
            letter, " ".join(ws))
        return p + TAIL.format(form="an integer"), str(sum(w.count(letter) for w in ws))
    ws = rng.sample(WORDS, rng.randint(4, 7))
    p = "Reverse the order of these words: %s." % " ".join(ws)
    return p + TAIL.format(form="the words separated by single spaces"), \
        " ".join(reversed(ws))


GEN = {"arith": gen_arith, "time": gen_time, "list": gen_list,
       "algebra": gen_algebra, "units": gen_units, "string": gen_string}


def build_rows(seed=1, per_cell=70):
    if len(FAMILIES) * len(STRATA) * per_cell < 800:
        raise SystemExit("error: per-cell %d gives fewer than 800 rows" % per_cell)
    rows = []
    for fam in FAMILIES:
        for stratum, (effort, max_tokens) in STRATA.items():
            rng = random.Random("scl-qgate:%s:%s:%s" % (seed, fam, stratum))
            for i in range(per_cell):
                prompt, ans = GEN[fam](rng)
                rows.append({"id": "%s-%s-%03d" % (fam, stratum, i), "family": fam,
                             "stratum": stratum, "reasoning_effort": effort,
                             "messages": [{"role": "user", "content": prompt}],
                             "answer": ans, "max_tokens": max_tokens})
    return rows


def rows_text(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# ------------------------------------------------------------------- extract

_ANS = re.compile(r"^[\s*_`>#-]*answer\s*\**\s*:(.*)$", re.I)


def canon(s):
    s = re.sub(r"\s+", " ", s.replace("*", "").replace("`", "")).strip().lower()
    s = s.rstrip(".").strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return str(int(s))
    m = re.fullmatch(r"(\d{1,2}):(\d{2}) ?(am|pm)", s)
    if m:
        return "%02d:%s %s" % (int(m.group(1)), m.group(2), m.group(3))
    return s


def extract(text):
    found = None
    for line in text.splitlines():
        m = _ANS.match(line)
        if m:
            found = m.group(1)
    if found is None:
        return None
    c = canon(found)
    return c or None


# -------------------------------------------------------------------- reduce

def mcnemar_p(b, c):
    n = b + c
    if n > 2000:
        raise SystemExit("error: b+c = %d exceeds the exact limit of 2000" % n)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def _stats(items):
    n = len(items)
    cor = sum(1 for _, _, ok in items if ok)
    tok = sum(r["decode_tokens"] for _, r, _ in items)
    dms = sum(r["decode_ms"] for _, r, _ in items)
    wall = sum(r["wall_ms"] for _, r, _ in items)
    return {"n": n, "correct": cor, "accuracy": cor / n if n else 0.0,
            "mean_decode_tokens": tok / n if n else 0.0,
            "mean_wall_ms": wall / n if n else 0.0,
            "tokens_per_s": tok / (dms / 1000.0) if dms else 0.0,
            "wall_per_task_ms": wall / n if n else 0.0,
            "wall_per_correct_ms": wall / cor if cor else None}


def _paired(rows, ok_base, ok_arm, wall_base, wall_arm, pick):
    ids = [r["id"] for r in rows if pick(r)]
    b = sum(1 for i in ids if ok_base[i] and not ok_arm[i])
    c = sum(1 for i in ids if not ok_base[i] and ok_arm[i])
    n = len(ids)
    wb = sum(wall_base[i] for i in ids)
    wa = sum(wall_arm[i] for i in ids)
    return {"n": n, "b": b, "c": c, "delta": (c - b) / n if n else 0.0,
            "p": mcnemar_p(b, c), "wall_ratio": wa / wb if wb else None}


def reduce_data(rows, arms, base="base", null="null", budget_ms=None):
    """rows: list of row dicts; arms: {name: [result dicts]}. Returns the report."""
    if base not in arms:
        raise SystemExit("error: base arm '%s' not given" % base)
    by_id = {}
    for name, res in arms.items():
        d = {r["id"]: r for r in res}
        missing = [r["id"] for r in rows if r["id"] not in d]
        if missing:
            raise SystemExit("error: arm %s misses %d rows, e.g. %s"
                             % (name, len(missing), ", ".join(missing[:5])))
        by_id[name] = d
    ok = {name: {r["id"]: extract(by_id[name][r["id"]]["text"]) == canon(r["answer"])
                 for r in rows} for name in arms}
    wall = {name: {i: by_id[name][i]["wall_ms"] for i in by_id[name]} for name in arms}
    rep = {"rows": len(rows), "base": base, "arms": {}, "null_identity": None,
           "paired": {}, "verdict": {}}
    for name in arms:
        items = [(r, by_id[name][r["id"]], ok[name][r["id"]]) for r in rows]
        a = {"overall": _stats(items), "stratum": {}, "family": {}}
        for s in STRATA:
            a["stratum"][s] = _stats([t for t in items if t[0]["stratum"] == s])
        for f in FAMILIES:
            a["family"][f] = _stats([t for t in items if t[0]["family"] == f])
        rep["arms"][name] = a
    invalid = False
    if null in arms:
        diff = sum(1 for r in rows
                   if by_id[null][r["id"]]["ids_sha"] != by_id[base][r["id"]]["ids_sha"])
        rep["null_identity"] = {"arm": null, "differing_rows": diff}
        invalid = diff != 0
    for name in arms:
        if name == base:
            continue
        scopes = {"overall": lambda r: True}
        for s in STRATA:
            scopes[s] = (lambda s: lambda r: r["stratum"] == s)(s)
        pc = {k: _paired(rows, ok[base], ok[name], wall[base], wall[name], f)
              for k, f in scopes.items()}
        rep["paired"][name] = pc
        loss = [s for s in STRATA if pc[s]["delta"] < 0 and pc[s]["p"] < 0.05]
        o = pc["overall"]
        if invalid:
            v, label = "INVALID", "null identity failed"
        elif loss:
            v, label = "FAIL", "significant loss in " + ",".join(loss)
        elif o["delta"] < 0:
            v, label = "FAIL", "negative overall delta"
        elif o["delta"] > 0 and o["p"] < 0.05:
            v, label = "PASS", "gain"
        else:
            v, label = "PASS", "neutral"
        flags = []
        if budget_ms is not None and rep["arms"][name]["overall"]["mean_wall_ms"] > budget_ms:
            flags.append("OVER-BUDGET")
        rep["verdict"][name] = {"verdict": v, "label": label, "flags": flags}
    rep["valid"] = not invalid
    return rep


def summary(rep):
    out = ["Q-gate: %d rows, base=%s, run %s" % (
        rep["rows"], rep["base"], "VALID" if rep["valid"] else "INVALID")]
    ni = rep["null_identity"]
    out.append("null identity: %s" % ("n/a" if ni is None else
               "%d rows differ from base" % ni["differing_rows"]))
    for name, a in rep["arms"].items():
        for scope, st in [("all", a["overall"])] + [(s, a["stratum"][s]) for s in STRATA]:
            out.append("%-8s %-6s n=%-4d ok=%-4d acc=%.3f tok=%.1f wall=%.0fms tok/s=%.1f"
                       % (name, scope, st["n"], st["correct"], st["accuracy"],
                          st["mean_decode_tokens"], st["mean_wall_ms"], st["tokens_per_s"]))
    for name, pc in rep["paired"].items():
        for scope, p in pc.items():
            wr = "n/a" if p["wall_ratio"] is None else "%.3f" % p["wall_ratio"]
            out.append("%-8s %-6s b=%-3d c=%-3d delta=%+.4f p=%.3g wall x%s"
                       % (name, scope, p["b"], p["c"], p["delta"], p["p"], wr))
    for name, v in rep["verdict"].items():
        out.append("verdict %s: %s (%s)%s" % (name, v["verdict"], v["label"],
                   "".join(" " + f for f in v["flags"])))
    return "\n".join(out)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_reduce(a):
    rows = read_jsonl(a.rows)
    arms = {}
    for spec in a.arm:
        if "=" not in spec:
            raise SystemExit("error: --arm expects NAME=RESULTS.jsonl")
        name, path = spec.split("=", 1)
        arms[name] = read_jsonl(path)
    rep = reduce_data(rows, arms, a.base, a.null, a.budget_ms)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=1)
        f.write("\n")
    print(summary(rep))
    return 0


# ------------------------------------------------------------------ selftest
# Independent solvers: they work from the prompt text only.

def _nums(s):
    return [int(x) for x in re.findall(r"-?\d+", s)]


def solve_arith(p):
    e = re.search(r"Compute the value of (.+?)\. Work", p).group(1)
    assert re.fullmatch(r"[0-9+\-*() ]+", e)
    return str(eval(e, {"__builtins__": {}}))


def solve_time(p):
    h, m, ap = re.search(r"starts at (\d\d):(\d\d) (am|pm)", p).groups()
    t = (int(h) % 12 + (12 if ap == "pm" else 0)) * 60 + int(m)
    for dh, dm in re.findall(r"(\d+) h (\d+) min", p):
        t += 60 * int(dh) + int(dm)
    t %= 1440
    hh = (t // 60) % 12 or 12
    return "%02d:%02d %s" % (hh, t % 60, "am" if t < 720 else "pm")


def solve_list(p):
    xs = _nums(re.search(r"integers: (.+?)\. ", p).group(1))
    if "sum of the even" in p:
        return str(sum(x for x in xs if x % 2 == 0))
    if "second largest" in p:
        return str(sorted(set(xs), reverse=True)[1])
    if "median" in p:
        return str(sorted(xs)[len(xs) // 2])
    t = int(re.search(r"strictly greater than (-?\d+)", p).group(1))
    return str(len([x for x in xs if x > t]))


def solve_algebra(p):
    a, sg, b, c = re.search(r"Solve (-?\d*)x ([+-]) (\d+) = (-?\d+) for", p).groups()
    a = {"": 1, "-": -1}.get(a) or int(a)
    b = int(b) if sg == "+" else -int(b)
    return str((int(c) - b) // a)


def solve_units(p):
    m = re.search(r"Convert (\d+) h (\d+) min to", p)
    if m:
        return str(int(m.group(1)) * 60 + int(m.group(2)))
    m = re.search(r"Convert (\d+) m (\d+) cm to", p)
    if m:
        return str(int(m.group(1)) * 100 + int(m.group(2)))
    m = re.search(r"Convert (\d+) kg (\d+) g to", p)
    if m:
        return str(int(m.group(1)) * 1000 + int(m.group(2)))
    for unit, big, small, k in [("minutes", "h", "min", 60), ("centimetres", "m", "cm", 100),
                                ("grams", "kg", "g", 1000)]:
        m = re.search(r"Convert (\d+) %s to" % unit, p)
        if m:
            q, r = divmod(int(m.group(1)), k)
            return "%d %s %d %s" % (q, big, r, small)
    raise AssertionError(p)


def solve_string(p):
    m = re.search(r"letter '(.)' appears in these words: (.+?)\.", p)
    if m:
        return str(m.group(2).count(m.group(1)))
    ws = re.search(r"these words: (.+?)\.", p).group(1).split()
    return " ".join(ws[::-1])


SOLVE = {f: globals()["solve_" + f] for f in FAMILIES}


def _synthetic(rows, extra_right, extra_wrong, break_null):
    base_ok = [i % 5 < 3 for i in range(len(rows))]
    scl_ok = list(base_ok)
    wrong_idx = [i for i, v in enumerate(base_ok) if not v]
    right_idx = [i for i, v in enumerate(base_ok) if v]
    for i in wrong_idx[::7][:extra_right]:
        scl_ok[i] = True
    for i in right_idx[::11][:extra_wrong]:
        scl_ok[i] = False

    def res(oks, tag, sha_tag):
        out = []
        for r, ok in zip(rows, oks):
            text = "work\nAnswer: %s" % (r["answer"] if ok else "nope")
            out.append({"id": r["id"], "text": text, "ids_sha": "%s%s" % (sha_tag, r["id"]),
                        "decode_tokens": 100, "decode_ms": 2000.0, "prefill_ms": 50.0,
                        "wall_ms": 2100.0 if tag != "scl" else 2200.0})
        return out
    arms = {"base": res(base_ok, "base", ""), "null": res(base_ok, "null", ""),
            "scl": res(scl_ok, "scl", "x")}
    if break_null:
        arms["null"][3]["ids_sha"] = "different"
    return arms


def selftest():
    rows = build_rows()
    assert len(rows) >= 800, len(rows)
    assert len({r["id"] for r in rows}) == len(rows)
    assert rows_text(rows) == rows_text(build_rows()), "build is not deterministic"
    keys = ["id", "family", "stratum", "reasoning_effort", "messages", "answer", "max_tokens"]
    for r in rows:
        assert list(r) == keys
        assert SOLVE[r["family"]](r["messages"][0]["content"]) == r["answer"], r["id"]
        assert r["max_tokens"] == (160 if r["stratum"] == "plain" else 1024)
        assert extract("x\nAnswer: %s" % r["answer"]) == canon(r["answer"]) == r["answer"]
    cases = [("Answer: 42", "42"), ("foo\nanswer:  +007.", "7"), ("Answer: 1\nAnswer: 2", "2"),
             ("no answer line", None), ("Answer: 9:05 PM", "09:05 pm"), ("Answer: -0", "0"),
             ("Answer: c  b   a.", "c b a"), ("**Answer: 12**", "12"),
             ("ANSWER: 3 h 05 min", "3 h 05 min"), ("Answer:\nAnswer: -15", "-15")]
    for text, want in cases:
        assert extract(text) == want, (text, extract(text), want)
    rep = reduce_data(rows, _synthetic(rows, 30, 5, False))
    p = rep["paired"]["scl"]["overall"]
    assert (p["b"], p["c"]) == (5, 30), p
    assert abs(p["p"] - 2 * 384168 / 2 ** 35) < 1e-12 and p["p"] < 1e-4, p["p"]
    assert abs(mcnemar_p(5, 30) - 2.24e-5) < 1e-7
    assert rep["null_identity"]["differing_rows"] == 0 and rep["valid"]
    assert rep["verdict"]["scl"]["verdict"] == "PASS" and rep["verdict"]["scl"]["label"] == "gain"
    assert abs(rep["arms"]["base"]["overall"]["accuracy"] - 0.6) < 0.01
    assert reduce_data(rows, _synthetic(rows, 30, 5, False),
                       budget_ms=2000)["verdict"]["scl"]["flags"] == ["OVER-BUDGET"]
    bad = reduce_data(rows, _synthetic(rows, 30, 5, True))
    assert bad["null_identity"]["differing_rows"] == 1 and not bad["valid"]
    assert bad["verdict"]["scl"]["verdict"] == "INVALID"
    worse = reduce_data(rows, _synthetic(rows, 0, 40, False))
    assert worse["verdict"]["scl"]["verdict"] == "FAIL"
    assert mcnemar_p(0, 0) == 1.0 and mcnemar_p(10, 10) == 1.0
    print("scl qgate selftest: PASS")
    return 0


# ----------------------------------------------------------------------- cli

def cmd_build(a):
    text = rows_text(build_rows(a.seed, a.per_cell))
    if a.check:
        try:
            with open(a.check, "rb") as f:
                same = f.read() == text.encode("utf-8")
        except OSError:
            same = False
        print("build --check: %s" % ("OK" if same else "DIFFERS"))
        return 0 if same else 1
    if not a.out:
        raise SystemExit("error: build needs --out ROWS.jsonl or --check ROWS.jsonl")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote %d rows to %s" % (text.count("\n"), a.out))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="SCL quality gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out")
    b.add_argument("--check")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--per-cell", type=int, default=70)
    e = sub.add_parser("extract")
    e.add_argument("text")
    r = sub.add_parser("reduce")
    r.add_argument("--rows", required=True)
    r.add_argument("--arm", action="append", required=True)
    r.add_argument("--base", default="base")
    r.add_argument("--null", default="null")
    r.add_argument("--budget-ms", type=float)
    r.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        return cmd_build(a)
    if a.cmd == "extract":
        v = extract(a.text.replace("\\n", "\n"))
        print("None" if v is None else v)
        return 0 if v is not None else 1
    if a.cmd == "reduce":
        return cmd_reduce(a)
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
