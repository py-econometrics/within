# ruff: noqa
import json, statistics as st, collections, sys

g = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l)
    g[(r["panel"], r["build"])].append(r)
panels = sorted({p for p, _ in g}, key=lambda p: (p.split("_")[1], p))
print(
    f"{'panel':46} {'it base→cand':>14} {'solve base [min,max]':>24} {'solve cand [min,max]':>24} {'d%':>5} {'peak b→c MB':>14} {'d%':>5} warn cert bits"
)
for p in panels:
    b, c = g.get((p, "base"), []), g.get((p, "cand"), [])
    if not b or not c:
        continue
    m = lambda rs, k: st.median(x[k][0] if isinstance(x[k], list) else x[k] for x in rs)
    rng = (
        lambda rs: f"{m(rs, 'solve'):.3f} [{min(x['solve'] for x in rs):.2f},{max(x['solve'] for x in rs):.2f}]"
    )
    ds = 100 * (m(c, "solve") / m(b, "solve") - 1)
    dp = 100 * (m(c, "rss_end_mb") / m(b, "rss_end_mb") - 1)
    its = lambda rs: "/".join(map(str, sorted({x["iterations"][0] for x in rs})))
    cert = all(all(x["certified"] or [True]) and all(x["converged"]) for x in b + c)
    same = {x["x_sha"] for x in b} == {x["x_sha"] for x in c}
    w = max(sum("signed" in s for s in x["warning_sample"]) for x in c)
    print(
        f"{p[4:50]:46} {its(b) + '→' + its(c):>14} {rng(b):>24} {rng(c):>24} {ds:>+5.0f} {m(b, 'rss_end_mb'):>6.0f}→{m(c, 'rss_end_mb'):<6.0f} {dp:>+5.1f} {w:>4} {str(cert):>4} {'same' if same else ''} n={len(b)}/{len(c)}"
    )
