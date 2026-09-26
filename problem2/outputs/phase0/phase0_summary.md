# 阶段 0：文本接口一致性验证结果

- 数据：`data/train/aligned_50.pkl` split=train，抽样 200 / 3395（seed=42）
- 环境：transformers 4.48.3 / torch 2.5.1+cu124 / bert-base-uncased

## 结论：**ROUTE_A**

tokenizer 与特征均可复现（cos≥0.999）

| 检查项 | 结果 |
|---|---|
| tokenizer 逐位置 id 一致率 | 1.0000 |
| attention_mask 一致率 | 1.0000 |
| token_type_ids 一致率 | 1.0000 |

| variant | hidden | cos_valid 中位 | p1 | pad 中位 | rel_L2 |
|---|---|---|---|---|---|
| masked | 12 | 1.00000 | 1.00000 | 1.0000 | 1.724e-06 |
| unmasked | 12 | 0.88813 | 0.68727 | 0.1671 | 0.4788 |
| masked | 11 | 0.85100 | 0.77808 | 0.9318 | 0.7884 |
| masked | 10 | 0.77130 | 0.66951 | 0.8953 | 0.9089 |
| unmasked | 11 | 0.74318 | 0.59221 | 0.3198 | 0.9303 |
| unmasked | 10 | 0.68838 | 0.51983 | 0.2305 | 1 |

## 结构审计

| 量 | 中位 | p5 | p95 |
|---|---|---|---|
| L_text | 22 | 8 | 50 |
| L_audio | 21 | 7 | 49 |
| L_vision | 21 | 7 | 49 |
| L_hat | 22 | 8 | 50 |
