#!/usr/bin/env python3
"""Where a decode round's time goes: an Nsight Systems trace read by CUDA graph, by layer and by kernel, for every model alike.

    python3.11 tools/bench/round_timeline.py TRACE.sqlite [--against OTHER.sqlite] [--graphs N] [--kernels N] [--min-launches N]

A trace with one entry a graph node is needed (it adds a few percent to a round, evenly):

    nsys profile --trace=cuda --cuda-graph-trace=node -o trace -- infernix_bench ...
    nsys export --type sqlite trace.nsys-rep

For each captured graph (a round width has its own: its verification, its commit, its draft), the medians over its launches:
  span      from its first kernel to its last one's end.
  layer     the stretch that repeats: found by itself, as the first kernel among those that occur equally often, eight times or more.
  alone     the time in which a kernel ran and no other did. With "several at once" and "none" it adds up to about the layer (or the
            span; each is a median). A kernel that always runs beside another has none: making it faster may gain nothing. A trace
            does not say which kernel waits for which, so this is not a critical path.
  own       its running time.
Then the time between two graph launches in which no kernel ran, of a graph or outside one. The host's part of it cannot be told from
the kernels' times alone.

--against: the same graph in another trace (matched by its kernels), and what each kernel's time alone changed by; layer against layer
where both traces repeat the same stretch as often, else launch against launch."""
import argparse
import collections
import re
import sqlite3
import statistics
import sys
from pathlib import Path


MANY, NONE = "(several at once)", "(none)"


def load(path: Path) -> tuple[list[tuple], list[tuple]]:
    """The graph kernels of a trace: (launch, graph, start, end, label), in the order of their starts; and the others' (start, end)."""
    if not path.is_file():
        sys.exit(f"{path}: no such file")
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        rows = db.execute("select k.correlationId, k.graphId, k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k "
                          "join StringIds s on s.id = k.shortName where k.graphNodeId is not null and k.graphNodeId != 0 order by k.start").fetchall()
        others = db.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL where graphNodeId is null or graphNodeId = 0 order by start").fetchall()
    except sqlite3.OperationalError as error:
        sys.exit(f"{path}: not an Nsight Systems export with CUDA kernels ({error})")
    if not rows:
        sys.exit(f"{path}: no kernel of a CUDA graph (trace with --cuda-graph-trace=node)")
    return [(launch, graph, start, end, f"{re.sub('_kernel$', '', name)} {'x'.join(str(n) for n in (gx, gy, gz) if n > 1) or '1'}")
            for launch, graph, start, end, name, gx, gy, gz in rows], others


def alone(rows: list[tuple]) -> dict[str, float]:
    """The span of these kernels in microseconds, divided: to the kernel that ran alone, to MANY, to NONE."""
    edges = sorted([(r[2], 1, i) for i, r in enumerate(rows)] + [(r[3], 0, i) for i, r in enumerate(rows)]) # an end before a start at the same time
    shares, running, last = collections.defaultdict(float), set(), edges[0][0]
    for at, begins, i in edges:
        if at > last:
            shares[rows[next(iter(running))][4] if len(running) == 1 else MANY if running else NONE] += (at - last) / 1e3
            last = at
        (running.add if begins else running.discard)(i)
    return shares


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
        self.measure(bool(self.layers))

    def measure(self, by_layer: bool) -> None:
        """The kernels' figures: of a layer, or of a whole launch."""
        self.by_layer = by_layer
        parts = [rows for _, rows in self.layers] if by_layer else self.launches
        self.length = statistics.median(t for t, _ in self.layers) if by_layer else self.span
        each = [alone(rows) for rows in parts]
        own, many = collections.defaultdict(list), collections.defaultdict(list)
        for rows in parts:
            count = collections.Counter(r[4] for r in rows)
            for label in count:
                own[label].append(sum(r[3] - r[2] for r in rows if r[4] == label) / 1e3)
                many[label].append(count[label])
        self.alone = {k: statistics.median(e.get(k, 0.0) for e in each) for k in (*own, MANY, NONE)}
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


def between(rows: list[tuple], others: list[tuple]) -> tuple[int, float, float, float]:
    """The gaps between two graph launches, up to 20 ms (a longer one is a pause): how many, the median and the sum (ms) of what no kernel
    filled, and the sum of what the kernels outside graphs did."""
    empty, filled, latest, launch, first = [], 0.0, rows[0][3], rows[0][0], 0
    for number, _, start, end, _ in rows:
        if number != launch and 0 < start - latest < 2e7:
            while first < len(others) and others[first][1] <= latest and others[first][0] <= latest:
                first += 1
            covered, at = 0, latest
            for begin, stop in others[first:]:
                if begin >= start:
                    break
                covered += max(0, min(stop, start) - max(begin, at))
                at = max(at, min(stop, start))
            empty.append((start - latest - covered) / 1e3)
            filled += covered / 1e6
        launch, latest = number, max(latest, end)
    return len(empty), statistics.median(empty) if empty else 0.0, sum(empty) / 1e3, filled


def comparable(a: Graph, b: Graph) -> bool:
    """Whether a layer of one is a layer of the other: both repeat, as often, from the same kernel on."""
    return bool(a.layers and b.layers) and a.marker == b.marker


def show(graph: Graph, other: Graph | None, most: int) -> None:
    if other:
        both = comparable(graph, other)
        graph.measure(both)
        other.measure(both)
    print(f"\n{graph.title()}" + (f"\n   against {other.title()}" if other else ""))
    here, there = graph.alone, other.alone if other else {}
    labels = sorted(set(here) | set(there), key=lambda k: -max(here.get(k, 0.0), there.get(k, 0.0)))
    if other:
        labels.sort(key=lambda k: -abs(there.get(k, 0.0) - here.get(k, 0.0)))
    print(f"   {'kernel, blocks':58}{'times':>6}{'alone us':>9}{'own us':>9}" + (f"{'alone there':>12}{'change':>9}" if other else ""))
    for label in labels[:most]:
        change = f"{there.get(label, 0.0):12.2f}{there.get(label, 0.0) - here.get(label, 0.0):+9.2f}" if other else ""
        print(f"   {label[:57]:58}{graph.many.get(label, 0):6.0f}{here.get(label, 0.0):9.2f}{graph.own.get(label, 0.0):9.2f}{change}")
    rest = sum(here.get(label, 0.0) for label in labels[most:])
    if rest > 0.005:
        print(f"   {len(labels) - most} more{'':52}{rest:9.2f}")
    if other:
        for name, a, b in ([("the whole layer", graph.length, other.length)] if graph.by_layer else []) + [("the whole graph", graph.span, other.span)]:
            print(f"   {name:58}{'':6}{a:9.2f}{'':9}{b:12.2f}{b - a:+9.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--graphs", type=int, default=4, help="the graphs shown, the most time first (default %(default)s)")
    parser.add_argument("--kernels", type=int, default=16, help="the kernels shown of each (default %(default)s)")
    parser.add_argument("--min-launches", type=int, default=3, help="graphs launched less often are left out (default %(default)s)")
    args = parser.parse_args()
    rows, others = load(args.trace)
    here = graphs(rows, args.min_launches)
    there = graphs(load(args.against)[0], args.min_launches) if args.against else []
    if not here:
        sys.exit(f"{args.trace}: no graph was launched {args.min_launches} times (--min-launches)")
    count, median, total, outside = between(rows, others)
    print(f"{args.trace.name}: {len(here)} graphs, {(rows[-1][3] - rows[0][2]) / 1e6:.1f} ms; between two graph launches {count} times, without any kernel "
          f"median {median:.1f} us, {total:.1f} ms in all, beside {outside:.1f} ms of kernels outside graphs")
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
