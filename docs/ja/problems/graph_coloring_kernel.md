# GraphColoringKernel

**API:** [`GraphColoringKernel`](../../api/optopus/problem/graph_coloring/struct.GraphColoringKernel.html)

[Graph Coloring](graph_coloring.md) の厳密なデータ縮約 (kernelization) です。

`GraphColoringKernel::new` は、どの正しい彩色にも必要な色数を求め、その色数の範囲で必ず塗れる頂点を取り除きます。
結果として、より小さいインスタンス、その下界、削除したすべての頂点に色を付けるトレースが残ります。

## 例 { #example }

`GraphColoringKernel` は [`ProblemReduction`](../traits.md#problemreduction) を実装しているので、
ヒューリスティクスは縮約をまたぐ役目を持つ `SearchState` の二つのメソッドを通してカーネルに到達します。

```rust
use optopus::prelude::*;
use optopus::problem::GraphColoringKernel;

let gc = GraphColoring::load_file("data/instances/max_cut/G55")?;
let kernel = GraphColoringKernel::new(&gc);    // 規則はサイクルごとではなく一度だけ走らせる
let mut state = SearchState::new_with_seed(&gc, 42);

let mut sub = state.open_reduction(&kernel);   // ウォームスタートを射影する
inner.run(&mut sub)?;
state.close_reduction(&kernel, &sub);          // カウンタをマージし、持ち上げた彩色を取り込む

println!("colors used = {}", state.best_solution.colors_used);
```

カーネルが空なら、縮約だけでインスタンスは解けています。`kernel.lift(&[])` が `kernel.lower_bound()` 色の正しい彩色です。

## 規則 { #the-rules }

下界 `b` は、貪欲に見つけたクリークの大きさです。それが 2 で、グラフに奇数長の閉路があれば、`b` は 3 になります。

| 規則 | 前提条件 | 削除したものの色 |
|---|---|---|
| Low degree | `deg(v) < b` | `v` のどの隣接頂点も使っていない最小の色 |
| Dominated | `v` の隣接頂点がすべて、ある別の頂点 `u` の隣接頂点でもある | `u` の色 |
| Colored component | 連結成分の貪欲彩色が `b` 色以下で済む | その彩色 |

Low degree。`v` の隣接頂点が使う色は `b` 未満なので、`b` 色のうち一つは必ず空いています。
`v` を取り除くと隣接頂点の次数が下がり、それらも `b` を下回ることがあります。

Dominated。`u` と `v` は隣接しておらず、`u` に使える色は `v` にも使えます。

Colored component。貪欲彩色には、見えている色が最も多い頂点から順に塗る DSATUR を使います。
二部グラフの成分は必ず 2 色で塗れるので、常に取り除かれます。

はじめの二つの規則をどちらも適用できなくなるまで繰り返し、そのあとに三つ目を適用します。

## カーネルが保つもの { #what-the-kernel-keeps }

カーネルのどの正しい彩色 `y` についても、`lift(y)` は正しい彩色で、次が成り立ちます。

```text
colors_used(lift(y)) == max(colors_used(y), lower_bound)
```

そのため、探索をどの時点で止めても持ち上げられます。カーネルの彩色が `lower_bound` 色以下なら、持ち上げた彩色は最適で、それ以上探索する必要はありません。

衝突のある彩色は、衝突のある彩色に持ち上がりますが、衝突の数は同じとは限りません。ペナルティを加えた `objective` も二つのインスタンスで異なります。
衝突一つのペナルティが、それぞれのインスタンスの `n` による `n + 1` だからです。`lift` は解をもとのインスタンスで評価します。

カーネルのパレットはカーネル自身の最大次数で決まるので、もとより小さいことがあります。射影した彩色は、衝突も色も増やさずにその範囲へ収められます。
持ち上げた彩色の色は 0 から番号を付け直します。

## 縮むものと縮まないもの { #what-reduces-and-what-does-not }

| インスタンス | n | 下界 | カーネルの n | 削除率 |
|---|---|---|---|---|
| G11、G57、G81 (偶数長のトーラス) | 800 〜 20000 | 2 | 0 | 100% |
| G13、G33、G50 (奇数長のトーラス) | 800 〜 3000 | 3 | 0 | 100% |
| G70 | 10000 | 3 | 0 | 100% |
| `ba_n10000_m002` | 10000 | 3 | 0 | 100% |
| `er_n20000_d003_pm10` | 20000 | 3 | 0 | 100% |
| `er_n10000_d004` | 10000 | 3 | 6642 | 34% |
| G55 / G60 | 5000 / 7000 | 3 | 4239 / 5888 | 15% / 16% |
| G14 / G63 | 800 / 7000 | 6 | 784 / 6880 | 2% |
| G1、G22 | 800 / 2000 | 4 / 3 | 変化なし | 0% |

`n` は孤立した頂点も含みます。この縮約が役立つのは、縮約だけでインスタンスが解ける場合です。一部だけ縮む場合、カーネル上の探索の結果は、縮約しない場合とほとんど変わりません。

## 参考文献 { #references }

- Brélaz, D. "New methods to color the vertices of a graph." *Communications of
  the ACM* 22(4), pp. 251-256, 1979. (DSATUR。)
