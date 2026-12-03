## iso-short.json: gate pass=False failures=['layer 0 residual/update', 'layer 0 FFN tap', 'layer 1 FFN tap']
isolated MLP (diagnostic): {'pass': False, 'failures': ['layer 0 isolated MLP', 'layer 1 isolated MLP', 'layer 2 isolated MLP', 'layer 5 isolated MLP', 'layer 11 isolated MLP', 'layer 21 isolated MLP', 'layer 31 isolated MLP', 'layer 41 isolated MLP'], 'limit': 0.0078125}

| layer | MLP | tap | BF16 err | f32 err | engine floor | trainer floor | current limit | proposed | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | dense | isolated mlp_out | 0.0139 | 0.0135 | 0.0000 | 0.0034 | 0.0078 | 0.0078 | int8-activations |
| 0 | dense | residual | 0.0140 | 0.0128 | 0.0000 | 0.0067 | 0.0078 | 0.0134 | int8-activations |
| 0 | dense | ffn_in | 0.0104 | 0.0090 | 0.0000 | 0.0057 | 0.0078 | 0.0114 | precision |
| 0 | dense | mlp_out | 0.0303 | 0.0278 | 0.0000 | 0.0137 | 0.0078 | 0.0275 | borderline |
| 1 | sparse | isolated mlp_out | 0.0083 | 0.0073 | 0.0038 | 0.0040 | 0.0078 | 0.0078 | int8-activations |
| 1 | sparse | residual | 0.0062 | 0.0051 | 0.0014 | 0.0052 | 0.0078 | 0.0104 | precision |
| 1 | sparse | ffn_in | 0.0072 | 0.0050 | 0.0000 | 0.0060 | 0.0078 | 0.0120 | precision |
| 1 | sparse | mlp_out | 0.0184 | 0.0170 | 0.0038 | 0.0129 | 0.0078 | 0.0257 | precision |
| 2 | sparse | isolated mlp_out | 0.0079 | 0.0071 | 0.0171 | 0.0038 | 0.0078 | 0.0078 | precision |
| 2 | sparse | residual | 0.0041 | 0.0042 | 0.0044 | 0.0040 | 0.0087 | 0.0087 | precision |
| 2 | sparse | ffn_in | 0.0047 | 0.0038 | 0.0043 | 0.0039 | 0.0085 | 0.0085 | precision |
| 2 | sparse | mlp_out | 0.0135 | 0.0154 | 0.0171 | 0.0151 | 0.0343 | 0.0343 | precision |
| 5 | sparse | isolated mlp_out | 0.0097 | 0.0090 | 0.0376 | 0.0038 | 0.0078 | 0.0078 | precision |
| 5 | sparse | residual | 0.0110 | 0.0102 | 0.0219 | 0.0077 | 0.0438 | 0.0438 | precision |
| 5 | sparse | ffn_in | 0.0045 | 0.0036 | 0.0179 | 0.0037 | 0.0357 | 0.0357 | precision |
| 5 | sparse | mlp_out | 0.0245 | 0.0233 | 0.0376 | 0.0242 | 0.0752 | 0.0752 | precision |
| 11 | sparse | isolated mlp_out | 0.0111 | 0.0106 | 0.0433 | 0.0036 | 0.0078 | 0.0078 | precision |
| 11 | sparse | residual | 0.0061 | 0.0046 | 0.0195 | 0.0051 | 0.0391 | 0.0391 | precision |
| 11 | sparse | ffn_in | 0.0064 | 0.0048 | 0.0148 | 0.0050 | 0.0296 | 0.0296 | precision |
| 11 | sparse | mlp_out | 0.0264 | 0.0189 | 0.0433 | 0.0215 | 0.0865 | 0.0865 | precision |
| 21 | sparse | isolated mlp_out | 0.0114 | 0.0109 | 0.0599 | 0.0036 | 0.0078 | 0.0078 | precision |
| 21 | sparse | residual | 0.0130 | 0.0125 | 0.0449 | 0.0107 | 0.0898 | 0.0898 | precision |
| 21 | sparse | ffn_in | 0.0075 | 0.0061 | 0.0450 | 0.0051 | 0.0901 | 0.0901 | precision |
| 21 | sparse | mlp_out | 0.0205 | 0.0188 | 0.0599 | 0.0184 | 0.1198 | 0.1198 | precision |
| 31 | sparse | isolated mlp_out | 0.0145 | 0.0140 | 0.1737 | 0.0038 | 0.0078 | 0.0078 | precision |
| 31 | sparse | residual | 0.0075 | 0.0074 | 0.1033 | 0.0067 | 0.2066 | 0.2066 | precision |
| 31 | sparse | ffn_in | 0.0074 | 0.0062 | 0.1087 | 0.0048 | 0.2174 | 0.2174 | precision |
| 31 | sparse | mlp_out | 0.0275 | 0.0291 | 0.1737 | 0.0264 | 0.3474 | 0.3474 | precision |
| 41 | sparse | isolated mlp_out | 0.0111 | 0.0103 | 0.1298 | 0.0043 | 0.0078 | 0.0078 | precision |
| 41 | sparse | residual | 0.0092 | 0.0082 | 0.1307 | 0.0061 | 0.2613 | 0.2613 | precision |
| 41 | sparse | ffn_in | 0.0088 | 0.0073 | 0.1498 | 0.0054 | 0.2996 | 0.2996 | precision |
| 41 | sparse | mlp_out | 0.0203 | 0.0190 | 0.1298 | 0.0142 | 0.2596 | 0.2596 | precision |

62 of 66 taps within max(2^-7, 2x floors); others: [('int8-activations', 0, 'isolated mlp_out', 0.013931481167674065, 0.0078125), ('int8-activations', 0, 'residual', 0.014027085155248642, 0.013430059887468815), ('borderline', 0, 'mlp_out', 0.03029724769294262, 0.02748296596109867), ('int8-activations', 1, 'isolated mlp_out', 0.008300932124257088, 0.007963696494698524)]

## chained-short.json: gate pass=False failures=['layer 0 residual/update', 'layer 0 FFN tap', 'layer 1 residual/update', 'layer 1 FFN tap', 'layer 2 residual/update', 'layer 2 FFN tap']
- resid.11: 0.0213 (limit 0.0391, engine e2e floor 0.0195)
- resid.21: 0.0458 (limit 0.0898, engine e2e floor 0.0449)
- resid.41: 0.1275 (limit 0.2613, engine e2e floor 0.1307)
- head: KL 3.49e-02, top-1 0.919, limits {'mean_kl': 0.06570960879325867, 'top1': 0.8374999999999999, 'final_hidden_rel_l2': 0.3191325068473816}
