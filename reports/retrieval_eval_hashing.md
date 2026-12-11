# 段落检索评估（合成语料）

> 语料为人工合成段落（非真实论文），仅用于验证检索管线，不代表真实学术语料上的性能。

- 模型：`hashing-64`（64 维）
- 语料：8 段；查询：6 条；k=3；候选池=8；RRF k=60
- Hit@3：关键词 0.83 | BM25 0.83 | 向量 0.83 | 混合 0.83
- MRR：关键词 0.75 | BM25 0.83 | 向量 0.58 | 混合 0.75

Hit@3 表示前 3 条中是否至少出现一个标注相关段落；MRR 是第一条相关段落排名的倒数均值，越接近 1 越好。

混合检索相对单路的变化：
- 对比关键词：Hit@3 +0.00，MRR +0.00
- 对比 BM25：Hit@3 +0.00，MRR -0.08
- 对比向量：Hit@3 +0.00，MRR +0.17

| 查询 | 类型 | 关键词 | BM25 | 向量 | 混合 |
| --- | --- | --- | --- | --- | --- |
| How do systems keep track of slowly spreading clouds of smok | semantic_paraphrase | 未命中 | 未命中 | 未命中 | 未命中 |
| What happens to detection quality when annotated examples ar | semantic_paraphrase | 1 | 1 | 1 | 1 |
| Which compression steps make vision models cheaper to run on | semantic_paraphrase | 1 | 1 | 2 | 1 |
| What accuracy does the smoke detector reach and at what spee | term_match | 1 | 1 | 1 | 1 |
| Temporal attention for smoke detection | term_match | 1 | 1 | 2 | 1 |
| What trade-offs appear when smoke detectors run on small dev | cross_paper | 2 | 1 | 2 | 2 |

**未命中查询**

- keyword：How do systems keep track of slowly spreading clouds of smoke across consecutive pictures?
- vector：How do systems keep track of slowly spreading clouds of smoke across consecutive pictures?
- bm25：How do systems keep track of slowly spreading clouds of smoke across consecutive pictures?
- hybrid：How do systems keep track of slowly spreading clouds of smoke across consecutive pictures?
