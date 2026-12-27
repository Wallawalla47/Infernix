#!/usr/bin/env python3
"""Where a decode round's time goes: an Nsight Systems trace read by CUDA graph, by layer and by kernel, for every model alike.

    py -3.11 tools/bench/round_timeline.py TRACE.sqlite [--against OTHER.sqlite] [--graphs N] [--kernels N] [--min-launches N]

A trace with one entry a graph node is needed (it adds a few percent to a round, evenly):

    nsys profile --trace=cuda --cuda-graph-trace=node -o trace -- infernix_bench ...
    nsys export --type sqlite trace.nsys-rep

For each captured graph (a round width has its own: its verification, its commit, its draft), the medians over its launches:
  span      from its first kernel to its last one's end.
  layer     the stretch that repeats: found by itself, as the first kernel among those that occur equally often, eight times or more.
  path      what a kernel adds to the critical path: its end less the latest end before it. The rows add up to about the layer (or
            the span; each is a median), so a kernel that runs beside a longer one shows as nothing: making it faster gains nothing.
  own       its running time.
Then the time in which no kernel ran between two graph launches: the host's, for a round that waits for it.

--against: the same graph in another trace (matched by its kernels), and what each kernel's path changed by."""
import argparse
import collections
import re
import sqlite3
import statistics
import sys
from pathlib import Path


def load(path: Path) -> list[tuple]:
    """The graph kernels of a trace: (launch, graph, start, end, label), in the order of their starts."""
    if not path.is_file():
        sys.exit(f"{path}: no such file")
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        rows = db.execute("select k.correlationId, k.graphId, k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k "
                          "join StringIds s on s.id = k.shortName where k.graphNodeId is not null and k.graphNodeId != 0 order by k.start").fetchall()
    except sqlite3.OperationalError as error:
        sys.exit(f"{path}: not an Nsight Systems export with CUDA kernels ({error})")
    if not rows:
        sys.exit(f"{path}: no kernel of a CUDA graph (trace with --cuda-graph-trace=node)")
    return [(launch, graph, start, end, f"{re.sub('_kernel$', '', name)} {'x'.join(str(n) for n in (gx, gy, gz) if n > 1) or '1'}")
            for launch, graph, start, end, name, gx, gy, gz in rows]


def critical(rows: list[tuple]) -> dict[str, float]:
    """What each kernel adds, in microseconds: its end less the latest end before it, in the order of ends."""
    added, latest = collections.defaultdict(float), rows[0][2]
    for _, _, _, end, label in sorted(rows, key=lambda r: r[3]):
        added[label] += max(0, end - latest) / 1e3
        latest = max(latest, end)
    return added


def layer_marker(rows: list[tuple]) -> tuple[str, int] | None:
    """The kernel that begins the repeated stretch and how often it occurs: of the count that the most kernels share (eight or more), the first."""
    counts = collections.Counter(r[4] for r in rows)
    shared = collections.Counter(n for n in counts.values() if n >= 8)
    if not shared:
        return None
    times = max(shared, key=lambda n: (shared[n] * n, n))
    return next((r[4], times) for r in rows if counts[r[4]] == times)


class Graph:
    """One captured graph: its launches, each a list of kernels."""

    def __init__(self, number: int, launches: list[list[tuple]]):
        self.number, self.launches = number, launches
        self.kernels = collections.Counter(r[4] for r in launches[0])
        self.span = statistics.median((max(r[3] for r in x) - x[0][2]) / 1e3 for x in launches)
        self.marker = layer_marker(launches[0])
        self.layers = []  # (microseconds, rows)
        if self.marker:
            for rows in launches:
                marks = [i for i, r in enumerate(rows) if r[4] == self.marker[0]]
                self.layers += [((rows[b][2] - rows[a][2]) / 1e3, rows[a:b]) for a, b in zip(marks, marks[1:])]
        parts = [rows for _, rows in self.layers] or launches
        self.length = statistics.median(t for t, _ in self.layers) if self.layers else self.span
        each = [critical(rows) for rows in parts]
        own, many = collections.defaultdict(list), collections.defaultdict(list)
        for rows in parts:
            count = collections.Counter(r[4] for r in rows)
            for label in count:
                own[label].append(sum(r[3] - r[2] for r in rows if r[4] == label) / 1e3)
                many[label].append(count[label])
        self.path = {k: statistics.median(e.get(k, 0.0) for e in each) for k in own}
        self.own = {k: statistics.median(v) for k, v in own.items()}
        self.many = {k: statistics.median(v) for k, v in many.items()}

    def title(self) -> str:
        repeated = f", {self.marker[1]} layers of {self.length:.1f} us" if self.layers else ""
        return f"graph {self.number}: {len(self.launches)} launches of {sum(self.kernels.values())} kernels, span {self.span:.0f} us{repeated}"


def graphs(rows: list[tuple], least: int) -> list[Graph]:
    by_launch = collections.OrderedDict()
    for row in rows:
        by_launch.setdefault((row[1], row[0]), []).append(row)
    by_graph = collections.defaultdict(list)
    for (graph, _), launch in by_launch.items():
        by_graph[graph].append(launch)
    found = [Graph(number, launches) for number, launches in by_graph.items() if len(launches) >= least]
    return sorted(found, key=lambda g: -g.span * len(g.launches))


def between(rows: list[tuple]) -> tuple[int, float, float]:
    """The gaps between two graph launches in which nothing ran, up to 20 ms (a longer one is a pause): how many, their median, their sum in ms."""
    gaps, latest, launch = [], rows[0][3], rows[0][0]
    for number, _, start, end, _ in rows:
        if number != launch and 0 < start - latest < 2e7:
            gaps.append((start - latest) / 1e3)
        launch, latest = number, max(latest, end)
    return len(gaps), statistics.median(gaps) if gaps else 0.0, sum(gaps) / 1e3


def show(graph: Graph, other: Graph | None, most: int) -> None:
    print(f"\n{graph.title()}" + (f"\n   against {other.title()}" if other else ""))
    labels = sorted(set(graph.path) | set(other.path if other else ()), key=lambda k: -max(graph.path.get(k, 0.0), other.path.get(k, 0.0) if other else 0.0))
    if other:
        labels.sort(key=lambda k: -abs(other.path.get(k, 0.0) - graph.path.get(k, 0.0)))
    print(f"   {'kernel, blocks':58}{'times':>6}{'path us':>9}{'own us':>9}" + (f"{'path there':>12}{'change':>9}" if other else ""))
    for label in labels[:most]:
        there = f"{other.path.get(label, 0.0):12.2f}{other.path.get(label, 0.0) - graph.path.get(label, 0.0):+9.2f}" if other else ""
        print(f"   {label[:57]:58}{graph.many.get(label, 0):6.0f}{graph.path.get(label, 0.0):9.2f}{graph.own.get(label, 0.0):9.2f}{there}")
    rest = sum(graph.path.get(label, 0.0) for label in labels[most:])
    if rest > 0.005:
        print(f"   {len(labels) - most} more{'':52}{rest:9.2f}")
    if other:
        print(f"   {'the whole ' + ('layer' if graph.layers else 'graph'):58}{'':6}{graph.length:9.2f}{'':9}{other.length:12.2f}{other.length - graph.length:+9.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--graphs", type=int, default=4, help="the graphs shown, the most time first (default %(default)s)")
    parser.add_argument("--kernels", type=int, default=16, help="the kernels shown of each (default %(default)s)")
    parser.add_argument("--min-launches", type=int, default=3, help="graphs launched less often are left out (default %(default)s)")
    args = parser.parse_args()
    rows = load(args.trace)
    here = graphs(rows, args.min_launches)
    there = graphs(load(args.against), args.min_launches) if args.against else []
    if not here:
        sys.exit(f"{args.trace}: no graph was launched {args.min_launches} times (--min-launches)")
    count, median, total = between(rows)
    print(f"{args.trace.name}: {len(here)} graphs, {(rows[-1][3] - rows[0][2]) / 1e6:.1f} ms; no kernel between two graph launches: {count} times, median {median:.1f} us, {total:.1f} ms in all")
    for graph in here[:args.graphs]:
        # The same graph there: the same kernels, or as many of them in common as any has (a changed kernel has another name or grid).
        other = max(there, key=lambda g: (sum((g.kernels & graph.kernels).values()), -abs(sum(g.kernels.values()) - sum(graph.kernels.values()))), default=None)
        if other is not None and sum((other.kernels & graph.kernels).values()) * 2 < sum(graph.kernels.values()):
            other = None
        if there and other is None:
            print(f"\n{graph.title()}\n   nothing like it in {args.against.name}")
            continue
        show(graph, other, args.kernels)


if __name__ == "__main__":
    main()
