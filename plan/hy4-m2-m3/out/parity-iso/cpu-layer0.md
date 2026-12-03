Limits: provisional 0.0078; proposed = max(provisional, 2 x engine floor, 2 x trainer floor). Isolated MLP: engine ffn_in -> trainer MLP, limit = provisional.

| layer | MLP | tap | BF16 err | f32 err | engine floor | trainer floor | current limit | proposed limit |
|---|---|---|---|---|---|---|---|---|
| 0 | dense | isolated mlp_out | 0.0139 | 0.0135 | - | 0.0034 | 0.0078 | 0.0078 |
| 0 | dense | residual | 0.0140 | 0.0128 | 0.0000 | 0.0067 | 0.0078 | 0.0134 |
| 0 | dense | ffn_in | 0.0104 | 0.0090 | 0.0000 | 0.0057 | 0.0078 | 0.0113 |
| 0 | dense | mlp_out | 0.0303 | 0.0278 | 0.0000 | 0.0137 | 0.0078 | 0.0274 |
