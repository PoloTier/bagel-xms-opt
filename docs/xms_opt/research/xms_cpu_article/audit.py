#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Article-specific reanalysis of the 2026-12-22 archive. Python 3.10+."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def subset(tables):
    result = []
    for g in ('teams','conf'):
        with (tables/g/'cases.csv').open() as f:
            data = list(csv.DictReader(f))
        for task in ('energy','force'):
            rows = [r for r in data if r['kind']==task]
            require(len(set(r['case'] for r in rows))==len(rows)==14, 'unexpected case count')
            for drop in (False, True):
                group = [r for r in rows if not drop or r['family']!='tpe']
                by_family = defaultdict(list)
                ratios = []
                for r in group:
                    x = float(r['a_time_s'])/float(r['c_time_s'])
                    require(isclose(x,float(r['speed'])), 'invalid ratio')
                    ratios.append(x)
                    by_family[r['family']].append(x)
                result.append(dict(protocol=g, task=task, omit='tpe' if drop else 'none',
                                   cases=len(group), families=len(by_family),
                                   median=median(ratios),family_median=median(map(median,by_family.values())),
                                   minimum=min(ratios),maximum=max(ratios),
                                   ratio_of_sums=sum(float(r['a_time_s']) for r in group) /
                                     sum(float(r['c_time_s']) for r in group),
                                   passed=sum(int(r['all_ok']) for r in group)))
    return result


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    computed = subset(here.parent / "xms_recycle")
    with (here / "sensitivity.csv").open(newline="", encoding="utf-8") as handle:
        expected = list(csv.DictReader(handle))
    require(len(computed) == len(expected), "missing protocol")
    for row, summary in zip(computed, expected):
        for k, v in row.items():
            if isinstance(v, str):
                require(v == summary[k], (row, k))
            else:
                require(isclose(v, float(summary[k])), (row, k))
        print(row["protocol"], row["task"], "excluded", row["omit"],
              "median", round(row["median"], 4), "passed", row["passed"], "/", row["cases"])
