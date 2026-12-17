"""Подбор одинакового числа удалений на блок по X_stop."""


def bisect_curve(width, limits, measure):
    points = {0: measure(0)}
    for limit in limits.values():
        lo, hi = 0, width + 1
        while hi - lo > 1:
            k = (lo + hi) // 2
            if k not in points:
                points[k] = measure(k)
            if points[k]["merge32"]["L"] <= limit:
                lo = k
            else:
                hi = k
    return points


def summarize(points, limits):
    order = sorted(points)
    best = {}
    for name in ("merge32", "merge16", "drop"):
        best[name] = {}
        for eps, limit in limits.items():
            k = max(i for i in order if points[i][name]["L"] <= limit)
            best[name][eps] = {"k": k, "S": points[k]["sizes"]["S"]}
    curve = [{"k": k, "S": points[k]["sizes"]["S"],
              **{name: points[k][name]["ppl"] for name in best}} for k in order]
    worse = [k for k in order if points[k]["merge32"]["L"] > points[k]["drop"]["L"]]
    decreases = [(i, j) for i, j in zip(order, order[1:])
                 if points[i]["merge32"]["L"] > points[j]["merge32"]["L"]]
    return dict(kind="summary", scope="merge32_bisection_points_only", best_measured=best, curve=curve,
                worse_than_drop=worse, decreases=decreases)
