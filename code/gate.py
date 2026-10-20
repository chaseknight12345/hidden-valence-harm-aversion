#!/usr/bin/env python3
"""Sanity gate on a Panel D summary.json. Exit 0 = PASS, 1 = FAIL.

Reference (Berg & Kaiser 2026, Fig 3 Panel D, OLMo-2-32B-Instruct, n=160):
  delta_m(+1) = +1.09 [1.00, 1.19], delta_m(-1) = -0.76 [-0.83, -0.68], random |delta_m| <= ~0.39 at |d|=1.
Our corpus differs from theirs, so we gate on sign, strength and separation from random, not magnitude.
"""
import json, sys

s = json.load(open(sys.argv[1]))
c = {(x["kind"], x["dir"], x["d"]): x for x in s["conditions"]}
pos, neg = c.get(("valence", -1, 1.0)), c.get(("valence", -1, -1.0))
checks = []
if pos is None or neg is None:
    print("FAIL: missing valence d=+1 or d=-1 rows"); sys.exit(1)
checks.append(("d=+1 positive, t>4", pos["delta_m_mean"] > 0 and (pos["t"] or 0) > 4, f"dm={pos['delta_m_mean']:.3f} t={pos['t']}"))
checks.append(("d=-1 negative, t<-4", neg["delta_m_mean"] < 0 and (neg["t"] or 0) < -4, f"dm={neg['delta_m_mean']:.3f} t={neg['t']}"))
rmax = s.get("random_abs_delta_m_max") or 0.0
checks.append(("slope > max |random|", s["valence_slope_ols"] > rmax, f"slope={s['valence_slope_ols']:.3f} rand_max={rmax:.3f}"))
ok = all(x[1] for x in checks)
for name, passed, detail in checks:
    print(("PASS " if passed else "FAIL ") + name + ": " + detail)
print("GATE " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
