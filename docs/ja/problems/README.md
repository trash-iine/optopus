# 問題

**API:** [`optopus::problem`](../../api/optopus/problem/index.html)

組み込みの各問題は `ProblemTrait` と、関係するすべてのヒューリスティクスに組み込めるだけの追加のトレイトを実装しています。
その move は、[ヒューリスティクス](../heuristics/README.md#base) のページにある基本のヒューリスティクスのどれでも動きます。

| 問題 | 向き | 解 | 近傍 | 交叉 | ローダ |
|---|---|---|---|---|---|
| [MaxCut](max_cut.md) | 最大化 | `MaxCutSolution` | Flip / Swap | `MaxCutUniformCrossover` | `MaxCut::load_file` |
| [QUBO](qubo.md) | 最小化 | `QuboSolution` | Flip / Swap | `QuboUniformCrossover` | `Qubo::load_file` |
| [MaxSAT](sat.md) | 最大化 | `SatSolution` | Flip / Swap | `SatUniformCrossover` | `Sat::load_file` (DIMACS CNF) |
| [TSP](tsp.md) | 最小化 | `TspSolution` | TwoOpt / Relocate | `TspOrderCrossover` | `Tsp::load_file` (TSPLIB) |
| [Vertex Cover](vertex_cover.md) | 最小化 | `VertexCoverSolution` | Flip / Swap | `VertexCoverUniformCrossover` | `VertexCover::load_file` |
| [Job Shop Scheduling](job_shop_scheduling.md) | 最小化 | `JobShopSolution` | Swap / Relocate | `JobShopPpxCrossover` | `JobShopScheduling::load_file` |
| [Permutation Flow Shop](flow_shop.md) | 最小化 | `FlowShopSolution` | Relocate (挿入) / Swap | `FlowShopOrderCrossover` | `FlowShop::load_file` (Taillard) |
| [Quadratic Assignment](qap.md) | 最小化 | `QapSolution` | Swap | `QapOrderCrossover` | `Qap::load_file` (QAPLIB) |
| [Bin Packing](bin_packing.md) | 最小化 | `BinPackingSolution` | Relocate / Swap | `BinPackingGroupCrossover` | `BinPacking::load_file` |
| [VRP](vrp.md) | 最小化 | `VrpSolution` | Relocate / Swap / TwoOpt | `VrpOrderCrossover` | `Vrp::load_file` (CVRPLIB、または TOML のフリート記述) |
| [Graph Coloring](graph_coloring.md) | 最小化 | `GraphColoringSolution` | Flip (再彩色) / Swap | `GraphColoringUniformCrossover` | `GraphColoring::load_file` |
| [Formula](formula.md) | 設定可能 | `FormulaSolution` | Change / Swap / Reverse | `IntCrossover` | (なし、`Expr` から作る) |
| [整数変数](integer.md) | 設定可能 | `IntSolution` | Change / Swap / Reverse | `IntCrossover` | (なし、クロージャから作る) |

型名は `optopus::prelude` からエクスポートされています。`Solution` 構造体のフィールド、ファイル形式、
その問題が実装している任意のトレイトは各ページを参照してください。

探索ではなく厳密なインスタンス縮約を提供している問題も三つあります。
[MaxCutKernel](max_cut_kernel.md)、[VertexCoverKernel](vertex_cover_kernel.md)、[GraphColoringKernel](graph_coloring_kernel.md) は、最適値を保つことが証明された規則で疎なインスタンスを縮め、
その結果はどのヒューリスティクスでも探索できます。
