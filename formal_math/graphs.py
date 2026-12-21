"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.11: Graph Theory Analyzer.

Analisis teori graf, inti murni Python (tanpa dependensi):
- Penelusuran: BFS, DFS; jalur terpendek: Dijkstra (heap) dan Bellman-Ford (deteksi siklus negatif);
  A* dengan heuristik admissible + penghitungan node yang diekspansi.
- Aliran maksimum Edmonds-Karp (BFS augmentasi pada graf residual).
- Centralitas: betweenness Brandes (unweighted BFS) dan PageRank power-iteration
  (redistribusi massa dangling node).
- Struktur: penghitungan segitiga, clique maksimal Bron-Kerbosch (ber-pivot).
- Ekspor/impor networkx lazy (hint: "pip install networkx"); kembalikan None bila absen.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Any, Callable, Deque, Dict, FrozenSet, List, Optional, Set, Tuple

__all__ = ["add_edge", "neighbors", "bfs", "dfs", "dijkstra", "bellman_ford", "a_star",
           "edmonds_karp", "betweenness_centrality", "pagerank", "count_triangles",
           "maximal_cliques", "to_networkx", "from_networkx"]

Graph = Dict[Any, Dict[Any, float]]
_NX_HINT = "pip install networkx"


def add_edge(g: Graph, u: Any, v: Any, w: float = 1.0, directed: bool = False) -> None:
    """Tambah sisi ber-bobot; default tak berarah (dua arah)."""
    g.setdefault(u, {})[v] = w
    if not directed:
        g.setdefault(v, {})[u] = w


def bfs(g: Graph, src: Any) -> Tuple[List[Any], Dict[Any, int], Dict[Any, Any]]:
    """BFS: kembalikan (urutan kunjungan, jarak, parent)."""
    dist, parent, order = {src: 0}, {src: None}, []
    q: Deque[Any] = deque([src])
    while q:
        u = q.popleft()
        order.append(u)
        for v in g.get(u, {}):
            if v not in dist:
                dist[v] = dist[u] + 1
                parent[v] = u
                q.append(v)
    return order, dist, parent


def dfs(g: Graph, src: Any) -> List[Any]:
    """DFS iteratif (urutan masukan tetap untuk determinisme)."""
    seen: Set[Any] = set()
    order: List[Any] = []
    stack = [src]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        stack.extend(sorted((v for v in g.get(u, {}) if v not in seen), reverse=True))
    return order


def dijkstra(g: Graph, src: Any) -> Dict[Any, float]:
    """Jarak terpendek Dijkstra (heap binomial stdlib); bobot tak negatif."""
    dist = {src: 0.0}
    pq: List[Tuple[float, Any]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue  # entri usang
        for v, w in g.get(u, {}).items():
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def bellman_ford(n_nodes: int, edges: List[Tuple[Any, Any, float]],
                 src: Any) -> Optional[Dict[Any, float]]:
    """Bellman-Ford dengan deteksi siklus negatif; kembalikan None bila ada siklus negatif."""
    nodes = {src} | {u for u, _, _ in edges} | {v for _, v, _ in edges}
    dist = {v: math.inf for v in nodes}
    dist[src] = 0.0
    for _ in range(max(1, len(nodes) - 1)):
        changed = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    for u, v, w in edges:  # masih bisa relaksasi -> siklus negatif
        if dist[u] + w < dist[v]:
            return None
    return dist


def a_star(g: Graph, start: Any, goal: Any,
           h: Optional[Callable[[Any], float]] = None) -> Tuple[Optional[List[Any]], float, int]:
    """A* dengan heuristik admissible; return (jalur, biaya, jumlah ekspansi).
    h=None ekuivalen Dijkstra (heuristik nol)."""
    h = h or (lambda v: 0.0)
    best_g = {start: 0.0}
    parent: Dict[Any, Any] = {start: None}
    pq: List[Tuple[float, float, Any]] = [(h(start), 0.0, start)]
    expanded = 0
    while pq:
        _, gu, u = heapq.heappop(pq)
        if u == goal:
            path: List[Any] = []
            while u is not None:
                path.append(u)
                u = parent[u]
            return path[::-1], gu, expanded
        if gu > best_g.get(u, math.inf):
            continue
        expanded += 1
        for v, w in g.get(u, {}).items():
            ng = gu + w
            if ng < best_g.get(v, math.inf):
                best_g[v] = ng
                parent[v] = u
                heapq.heappush(pq, (ng + h(v), ng, v))
    return None, math.inf, expanded


def edmonds_karp(cap: Dict[Any, Dict[Any, float]], s: Any, t: Any) -> Tuple[float, Dict[Any, Dict[Any, float]]]:
    """Aliran maksimum Edmonds-Karp (BFS jalur augmentasi). Return (flow, residual)."""
    residual: Dict[Any, Dict[Any, float]] = {u: dict(vs) for u, vs in cap.items()}
    nodes = set(residual) | {v for vs in residual.values() for v in vs}
    for u in nodes:
        residual.setdefault(u, {})
        for v in list(residual[u]):
            residual[v].setdefault(u, 0.0)
    flow = 0.0
    while True:
        parent: Dict[Any, Any] = {s: None}
        q: Deque[Any] = deque([s])
        while q and t not in parent:
            u = q.popleft()
            for v, c in residual[u].items():
                if c > 0 and v not in parent:
                    parent[v] = u
                    q.append(v)
        if t not in parent:
            return flow, residual
        path, v = [], t
        while parent[v] is not None:
            path.append((parent[v], v))
            v = parent[v]
        aug = min(residual[u][v] for u, v in path)
        for u, v in path:
            residual[u][v] -= aug
            residual[v][u] = residual[v].get(u, 0.0) + aug
        flow += aug


def betweenness_centrality(g: Graph, undirected: bool = True,
                           normalized: bool = False) -> Dict[Any, float]:
    """Betweenness centrality — algoritma Brandes (BFS tak berbobot)."""
    nodes = list(g)
    bc = {v: 0.0 for v in nodes}
    for s in nodes:
        stack: List[Any] = []
        pred: Dict[Any, List[Any]] = {v: [] for v in nodes}
        sigma = dict.fromkeys(nodes, 0)
        sigma[s] = 1
        dist = dict.fromkeys(nodes, -1)
        dist[s] = 0
        q: Deque[Any] = deque([s])
        while q:
            v = q.popleft()
            stack.append(v)
            for w in g.get(v, {}):
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    q.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = dict.fromkeys(nodes, 0.0)
        while stack:  # akumulasi dependensi terbalik
            w = stack.pop()
            for v in pred[w]:
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w])
            if w != s:
                bc[w] += delta[w]
    if undirected:
        for v in bc:
            bc[v] /= 2.0
    if normalized and len(nodes) > 2:
        denom = (len(nodes) - 1) * (len(nodes) - 2)
        scale = (2.0 / denom) if undirected else (1.0 / denom)
        for v in bc:
            bc[v] *= scale
    return bc


def pagerank(g: Graph, d: float = 0.85, tol: float = 1e-12,
             max_iter: int = 200) -> Dict[Any, float]:
    """PageRank power iteration dengan redistribusi massa dangling node."""
    nodes = list(g)
    n = len(nodes)
    if n == 0:
        return {}
    incoming: Dict[Any, List[Any]] = {v: [] for v in nodes}
    outdeg = {u: len(g.get(u, {})) for u in nodes}
    for u in nodes:
        for v in g.get(u, {}):
            incoming[v].append(u)
    pr = dict.fromkeys(nodes, 1.0 / n)
    for _ in range(max_iter):
        dangling = sum(pr[u] for u in nodes if outdeg[u] == 0)
        new = {v: (1.0 - d) / n + d * (dangling / n
                                       + sum(pr[u] / outdeg[u] for u in incoming[v]))
               for v in nodes}
        if max(abs(new[v] - pr[v]) for v in nodes) < tol:
            pr = new
            break
        pr = new
    return pr


def count_triangles(g: Graph) -> int:
    """Jumlah segitiga: jumlah tetangga bersama per sisi dibagi 3 (graf tak berarah)."""
    total = 0
    for u in g:
        for v in g[u]:
            if v <= u:
                continue
            total += len(set(g[u]) & set(g[v]))
    return total // 3


def maximal_cliques(g: Graph) -> List[List[Any]]:
    """Clique maksimal via Bron-Kerbosch dengan pivot."""
    cliques: List[List[Any]] = []

    def bk(r: FrozenSet[Any], p: Set[Any], x: Set[Any]) -> None:
        if not p and not x:
            cliques.append(sorted(r))
            return
        pivot = max(p | x, key=lambda v: len(p & set(g.get(v, {}))))
        for v in list(p - set(g.get(pivot, {}))):
            bk(r | {v}, p & set(g.get(v, {})), x & set(g.get(v, {})))
            p.remove(v)
            x.add(v)

    bk(frozenset(), set(g), set())
    return cliques


def to_networkx(g: Graph, directed: bool = False) -> Optional[Any]:
    """Ekspor graf ke networkx (lazy; hint: pip install networkx). None bila tidak terpasang."""
    try:
        import networkx as nx  # lazy
    except ImportError:
        return None
    G = nx.DiGraph() if directed else nx.Graph()
    for u, vs in g.items():
        for v, w in vs.items():
            G.add_edge(u, v, weight=w)
    return G


def from_networkx(G: Any) -> Graph:
    """Impor graf dari networkx."""
    g: Graph = {}
    for u, v, d in G.edges(data=True):
        g.setdefault(u, {})[v] = d.get("weight", 1.0)
        if not G.is_directed():
            g.setdefault(v, {})[u] = d.get("weight", 1.0)
    return g


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni; jalur networkx opsional)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    g: Graph = {}
    add_edge(g, 0, 1, 4), add_edge(g, 0, 2, 1), add_edge(g, 2, 1, 2)
    add_edge(g, 1, 3, 5), add_edge(g, 2, 3, 8)
    dist = dijkstra(g, 0)
    chk("graph.dijkstra", dist == {0: 0.0, 2: 1.0, 1: 3.0, 3: 8.0}, f"dist={dist}")
    order, bdist, _ = bfs(g, 0)
    chk("graph.bfs_dfs", bdist == {0: 0, 1: 1, 2: 1, 3: 2} and dfs(g, 0) == [0, 1, 2, 3],
        f"bfs_dist={bdist} dfs={dfs(g, 0)}")
    edges = [(0, 1, 4.0), (0, 2, 5.0), (1, 2, -3.0), (2, 3, 2.0)]
    bf = bellman_ford(4, edges, 0)
    ok2 = bf is not None and abs(bf[2] - 1.0) < 1e-12 and abs(bf[3] - 3.0) < 1e-12 \
        and abs(bf[1] - 4.0) < 1e-12  # jalur 0->1->2 (4-3=1) lalu ->3 (3)
    chk("graph.bellman_ford", ok2, f"dist={bf}")
    neg = bellman_ford(4, edges + [(2, 0, -6.0)], 0)  # siklus 0->1->2->0 berbobot -5
    chk("graph.negative_cycle", neg is None, "siklus negatif terdeteksi (None)")
    cap = {0: {1: 3.0, 2: 2.0}, 1: {2: 1.0, 3: 2.0}, 2: {3: 3.0}, 3: {}}
    flow, _ = edmonds_karp(cap, 0, 3)
    chk("graph.edmonds_karp", flow == 5.0, f"max flow={flow} (min-cut 5)")
    hg: Graph = {}
    add_edge(hg, 0, 2), add_edge(hg, 1, 2), add_edge(hg, 2, 3)
    bc = betweenness_centrality(hg)
    chk("graph.brandes", bc[2] == 3.0 and bc[0] == 0.0 and bc[3] == 0.0,
        f"betweenness={bc} (hub 2 memikul 3 pasang tak berurut; cocok networkx)")
    cyc: Graph = {0: {1: 1.0}, 1: {2: 1.0}, 2: {0: 1.0}}
    pr = pagerank(cyc)
    chk("graph.pagerank_cycle", all(abs(pr[v] - 1 / 3) < 1e-6 for v in pr),
        f"pr siklus = {sorted(round(pr[v], 6) for v in pr)} (seragam 1/3)")
    dang: Graph = {0: {1: 1.0}, 1: {}}
    pr2 = pagerank(dang)
    chk("graph.pagerank_dangling", abs(sum(pr2.values()) - 1.0) < 1e-9 and pr2[1] > pr2[0],
        f"pr dangling: {pr2} (massa node mati terdistribusi ulang)")
    k4: Graph = {}
    for i in range(4):
        for j in range(i + 1, 4):
            add_edge(k4, i, j)
    chk("graph.triangles", count_triangles(k4) == 4, f"segitiga K4={count_triangles(k4)} (=C(4,3))")
    chk("graph.cliques", maximal_cliques(k4) == [[0, 1, 2, 3]], f"clique={maximal_cliques(k4)}")
    star: Graph = {0: {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}, 1: {}, 2: {}, 3: {}, 4: {}}
    h = {0: 1.0, 1: 10.0, 2: 10.0, 3: 10.0, 4: 0.0}  # admissible (1,2,3 tak punya jalur)
    p0, c0, e0 = a_star(star, 0, 4)          # h nol -> Dijkstra
    ph, ch, eh = a_star(star, 0, 4, h.get)    # heuristik admissible
    chk("graph.a_star", c0 == ch == 1.0 and p0 == ph == [0, 4] and eh < e0,
        f"biaya={ch} ekspansi heuristik={eh} < nol={e0}")
    nxg = to_networkx(g)
    if nxg is not None:  # networkx terpasang -> uji roundtrip
        rt = from_networkx(nxg)
        chk("graph.networkx", all(abs(rt[u][v] - g[u][v]) < 1e-12 for u in g for v in g[u]),
            f"roundtrip networkx ok ({nxg.number_of_edges()} sisi)")
    else:
        chk("graph.networkx", True, f"networkx absen -> None (hint: {_NX_HINT})")
    return res


if __name__ == "__main__":  # python3 formal_math/graphs.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
