# インスタンスの生成

**API:** [`GenerateSpec`](../../api/optopus/benchmark/struct.GenerateSpec.html)

`optopus generate` は TOML の仕様からインスタンスのファイルを書き出します。形式は各問題のローダーが読むものなので、
ベンチマークの設定からほかのインスタンスと同じように指定できます。各エントリはモデルとして構造を選び、
頂点数 `n` で大きさを決めます。それ以外のパラメータは、辺の確率ではなく平均次数のように、`n` を大きくしても意味が変わらない量です。
そのため、エントリの `n` だけを上げると同じ種類のより大きいインスタンスになります。今の大きさでヒューリスティクスの差が出なくなったら、
こうしてインスタンスの集合を大きくしていきます。

いまのところ生成器があるのは MaxCut、VertexCover、GraphColoring です。3 つとも同じ辺リストのファイルを読むので、
下のグラフモデルはどれにも使えます。

## CLI { #cli }

```sh
cargo run --release -- generate path/to/spec.toml
```

ファイルは仕様の `out_dir` に、エントリごとに `<name>.txt` として書かれ、その横に `manifest.toml` が置かれます。
各エントリは自分の seed から [`seeded_rng`](../../api/optopus/building_blocks/instance/fn.seeded_rng.html) で乱数を引くので、
同じ仕様はどの機械でも同じバイト列を書きます。生成したファイルは保存やコミットをしなくて構いません。

## 仕様 { #spec }

```toml
out_dir = "data/instances/max_cut/mine"   # 無ければ作る

[[instances]]
name = "er_d10_n2000"                     # out_dir/er_d10_n2000.txt に書く
problem = "MaxCut"                        # MaxCut | VertexCover | GraphColoring
seed = 1
model = "ErdosRenyi"                      # 下の表を参照
n = 2000
avg_degree = 10.0
weights = { min = -1, max = 1 }           # 任意。無ければ全辺の重みは 1

[[instances]]
name = "planted_k3_n2000"
problem = "GraphColoring"
seed = 1
model = "PlantedPartition"
n = 2000
k = 3
avg_degree = 12.0
```

`weights` は各辺の重みを `min` から `max` までの整数から 0 を除いて一様に引きます。`{ min = -1, max = 1 }` なら
toroidal の G-set グラフと同じ ±1 の重みになります。VertexCover と GraphColoring は重みを使いません。

不正なエントリを含む仕様は何も書きません。名前は重複しない素のファイル名である必要があり、各モデルはファイルを書く前にパラメータを確かめます。

## モデル { #models }

| `model` | 問題 | 構造 | `n` 以外のパラメータ |
|---|---|---|---|
| `ErdosRenyi` | 3 つとも | 各組が独立に辺で結ばれる | `avg_degree` |
| `BarabasiAlbert` | 3 つとも | スケールフリー。次数の高いハブが少数ある | `m`、新しい頂点が張る辺の数(平均次数は `2m`) |
| `WattsStrogatz` | 3 つとも | 環状格子の辺を張り替えた近道があり、クラスタ係数が高い | `k`(偶数の環の次数)、`beta`(張り替えの確率) |
| `Torus2d` | 3 つとも | 両方向に巻いた 4 正則の正方格子 | なし |
| `Torus3d` | 3 つとも | 6 正則の立方格子 | なし |
| `PlantedPartition` | 3 つとも | `k` 個の隠れたクラスがあり、クラス内に辺が無いので `k` 色以下で塗れる | `k`、`avg_degree` |
| `TilePlanting2d` | MaxCut | 埋め込んだカットを中心に作る正方格子のトーラス | `p1`、`p2`、`p3` |
| `TilePlanting3d` | MaxCut | 埋め込んだカットを中心に作る立方格子のトーラス | `p_2fp`、`p_4fp` |
| `Wishart` | MaxCut | 埋め込んだカットを中心に作る完全グラフ | `kernel_dim`、`couplers`(`Gaussian` か `Discrete`) |

格子のモデルは、2 乗か 3 乗が `n` に最も近い辺の長さに丸めます。tile planting は 4 以上の偶数の長さに丸めます。
実際に書いた大きさは manifest にあります。

planted の 3 つは [PlantedMaxCut](../../api/optopus/problem/max_cut/struct.PlantedMaxCut.html) のもので、
[最適値が分かっているインスタンス](../problems/max_cut.md#instances-with-a-known-optimum) で説明しています。
重みは自分で決めるので `weights` は取りません。`Wishart` は `alpha` ではなく `kernel_dim` を取ります。これは `n` から
Wishart 行列の列数を引いた値です。Wishart インスタンスの難しさはこの差で決まるので、`kernel_dim` を固定すればどの `n` でも同じ難しさの領域になります。

## Manifest { #manifest }

`manifest.toml` にはエントリごとに 1 つの `[[instance]]` があり、ファイル名、パラメータ、実際に書いた頂点数と辺数を持ちます。
planted のモデルでは、インスタンスを作るときに中心にしたカットの重み `planted_cut`(どのカットもこれを超えない)と、
その重みが厳密かどうかの `exact_optimum` も記録します。ライブラリは manifest を読みません。結果をあとで分析するためのものです。

## コードから { #from-code }

モデルの実体は [`building_blocks::instance`](../../api/optopus/building_blocks/instance/index.html) のグラフのコンストラクタ
(`Graph::erdos_renyi`、`Graph::planted_partition` など)と `PlantedMaxCut` のコンストラクタです。
`GenerateSpec::generate` で、コードで組んだ仕様を書き出すこともできます。
