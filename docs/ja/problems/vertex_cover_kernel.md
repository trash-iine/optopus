# VertexCoverKernel

**API:** [`VertexCoverKernel`](../../api/optopus/problem/vertex_cover/struct.VertexCoverKernel.html)

[Vertex Cover](vertex_cover.md) の厳密なデータ縮約 (kernelization) です。

`VertexCoverKernel::new` は最小の被覆を保つ規則でインスタンスを縮めます。結果として、より小さいインスタンス、定数のオフセット、
削除したすべての頂点を被覆の内と外のどちらに置くかを決めるトレースが残ります。

## 例 { #example }

`VertexCoverKernel` は [`ProblemReduction`](../traits.md#problemreduction) を実装しているので、
ヒューリスティクスは縮約をまたぐ役目を持つ `SearchState` の二つのメソッドを通してカーネルに到達します。

```rust
use optopus::prelude::*;
use optopus::problem::VertexCoverKernel;

let vc = VertexCover::load_file("data/instances/max_cut/G55")?;
let kernel = VertexCoverKernel::new(&vc);      // 規則はサイクルごとではなく一度だけ走らせる
let mut state = SearchState::new_with_seed(&vc, 42);

let mut sub = state.open_reduction(&kernel);   // ウォームスタートを射影する
inner.run(&mut sub)?;
state.close_reduction(&kernel, &sub);          // カウンタをマージし、持ち上げた被覆を取り込む

println!("cover size = {}", state.best_solution.cover_size);
```

カーネルが空なら、縮約だけでインスタンスは解けています。`kernel.lift(&[])` が大きさ `kernel.offset()` の最小の被覆です。

## 規則 { #the-rules }

| 規則 | 前提条件 | 操作 | オフセット |
|---|---|---|---|
| Isolated | `deg(v) = 0` | `v` を入れない | `0` |
| Pendant | `deg(v) = 1`、隣接頂点 `a` | `a` を入れる | `1` |
| Triangle | `deg(v) = 2`、隣接頂点 `a` と `b` が隣接 | `a` と `b` を入れる | `2` |
| Fold | `deg(v) = 2`、隣接頂点 `a` と `b` が隣接しない | `v`、`a`、`b` を、ほかの隣接頂点すべてにつながる一つの頂点に置き換える | `1` |
| Unconfined | 下を参照 | `v` を入れる | `1` |
| Relaxation | 線形緩和の最適解で `v` が 1 | `v` を入れる | `1` |

Fold。最小の被覆は、この三頂点のうち `v` だけか、`a` と `b` の二つかのどちらかを含むものとしてかまいません。
併合した頂点は後者を表します。持ち上げるときは、それが被覆にあれば `a` と `b` を、なければ `v` を入れます。

Unconfined。どの最小の被覆も `v` を含まないと仮定します。すると `v` の隣接頂点はすべて被覆に入り、
しかもそのそれぞれに、同じく被覆に入らない別の隣接頂点がなければなりません。なければ、`v` と入れ替えて同じ大きさの被覆が作れるからです。
そのような候補を持たない隣接頂点があれば仮定に矛盾し、`v` を含む最小の被覆が存在します。
候補が一つだけなら、その頂点も被覆に入らないと決まり、二つを合わせて同じ議論を繰り返します。
`v` の閉近傍が隣接頂点の閉近傍を含む場合 (支配) は、この規則に含まれます。

Relaxation。各 `x_v` を `0 ≤ x_v ≤ 1` の範囲で動かす問題には、値が 0、1/2、1 だけの最適解が必ずあり、
0 か 1 になった頂点ではそれと一致する最小の被覆が存在します (Nemhauser と Trotter)。
この最適解は二部グラフの最大マッチングから求まります。すべてが 1/2 の最適解からは何も決まりません。

規則は、全頂点の検査と線形緩和を一巡しても何も削除されなくなるまで繰り返します。

## カーネルが保つもの { #what-the-kernel-keeps }

カーネルのどの割り当て `y` についても、被覆であるかどうかによらず次が成り立ちます。

```text
cover_size(lift(y)) == cover_size(y) + offset
lift(y) covers every edge  exactly when  y does
```

そのため、探索をどの時点で止めても持ち上げられます。ペナルティを加えた `objective` の差は定数になりません。
被覆されない辺一本のペナルティが、それぞれのインスタンスの `n` による `n + 1` だからです。`lift` は解をもとのインスタンスで評価します。

被覆を射影すると被覆になるので、ウォームスタートに使えます。ただし、それを持ち上げ直すと、はじめの被覆より大きくなることがあります。
削除された頂点では、はじめの被覆の選択ではなくカーネルの選択が使われるからです。

## 縮むものと縮まないもの { #what-reduces-and-what-does-not }

| インスタンス | n | 平均次数 | カーネルの n | 削除率 |
|---|---|---|---|---|
| G70 | 8646 | 2.3 | 0 | 100% |
| `ba_n10000_m002` | 10000 | 4.0 | 0 | 100% |
| G17 / G21 | 800 | 12 | 0 | 100% |
| `er_n20000_d003_pm10` | 19055 | 3.2 | 1827 | 90% |
| `er_n10000_d004` | 9807 | 4.1 | 4618 | 53% |
| G55 / G60 | 4969 / 6957 | 5.0 / 4.9 | 3640 / 5077 | 27% |
| G16 | 800 | 12 | 691 | 14% |
| G35 / G63 | 2000 / 7000 | 12 | 1964 / 6983 | 2% / 0.2% |
| G57 (4-正則) | 5000 | 4 | 変化なし | 0% |
| G1、G22 | 800 / 2000 | 48 / 20 | 変化なし | 0% |

決め手は次数の低さだけではありません。G17 には次数が 5 未満の頂点がありませんが、Unconfined 規則から連鎖が始まり、縮約だけで解けます。

## 参考文献 { #references }

- Akiba, T. and Iwata, Y. "Branch-and-Reduce Exponential/FPT Algorithms in
  Practice: A Case Study of Vertex Cover."
  [arXiv:1411.2680](https://arxiv.org/abs/1411.2680)
