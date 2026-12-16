# Robustness to the random seed (5 seeds)

Clustering: UMAP(10d, n_neighbors=30) → k-means (k=20) on BAAI/bge-small-en-v1.5 embeddings (embeddings fixed; the reduction and the clustering are re-seeded). Seeds: 0, 1, 2, 3, 4; the first is the reference. Baseline 2021–2022, recent 2025–2026; source-adjusted shifts.

Agreement of each run with the reference (adjusted Rand index): seed 1: 0.74, seed 2: 0.71, seed 3: 0.74, seed 4: 0.77.
Agreement with community tags (AMI): mean 0.297, range 0.293–0.302.

| Cluster (reference run) | Share before → after | log₂ ratio, reference | log₂ ratio over seeds: mean [min, max] | Significant, same direction | Match with reference (Jaccard, mean / min) |
|---|---|---:|---|---:|---|
| C17 · openai, anthropic, new | 0.9% → 4.0% | +2.09 ✓ | +1.20 [-0.85, +2.09] | 4/5 | 0.60 / 0.00 |
| C03 · model, models, reasoning | 2.5% → 9.3% | +1.92 ✓ | +1.61 [+1.00, +1.92] | 4/5 | 0.49 / 0.39 |
| C12 · model, models, training | 2.1% → 6.5% | +1.65 ✓ | +1.38 [+0.96, +1.65] | 5/5 | 0.54 / 0.40 |
| C16 · model, models, language | 2.2% → 3.8% | +0.79 | +1.01 [-0.91, +1.75] | 3/5 | 0.27 / 0.03 |
| C08 · safety, risk, people | 3.0% → 5.2% | +0.79 ✓ | +0.94 [+0.78, +1.40] | 5/5 | 0.69 / 0.56 |
| C02 · reward, learning, rlhf | 4.1% → 6.9% | +0.73 | +0.61 [+0.44, +0.73] | 1/5 | 0.85 / 0.77 |
| C15 · llms, models, language | 2.8% → 4.3% | +0.64 | +0.91 [+0.64, +1.22] | 2/5 | 0.56 / 0.08 |
| C18 · llms, llm, language | 2.1% → 2.9% | +0.48 | +0.54 [+0.48, +0.60] | 3/5 | 0.85 / 0.82 |
| C06 · gpt, claude, chatgpt | 3.8% → 5.3% | +0.47 ✓ | +0.54 [+0.47, +0.70] | 5/5 | 0.89 / 0.82 |
| C09 · safety, systems, risks | 4.7% → 5.9% | +0.33 | +0.21 [-0.16, +0.33] | 0/5 | 0.76 / 0.41 |
| C00 · interpretability, features, model | 7.6% → 8.6% | +0.18 | +0.60 [+0.18, +1.23] | 2/5 | 0.68 / 0.49 |
| C13 · people, like, think | 4.0% → 4.2% | +0.08 | +0.75 [+0.08, +1.71] | 2/5 | 0.20 / 0.00 |
| C10 · ai safety, research, program | 4.6% → 4.6% | +0.02 | +0.02 [+0.01, +0.05] | 0/5 | 0.94 / 0.92 |
| C07 · human, consciousness, humans | 5.1% → 4.6% | -0.15 | -0.22 [-0.29, -0.15] | 0/5 | 0.84 / 0.76 |
| C05 · agi, compute, time | 7.4% → 5.8% | -0.34 ✓ | -0.28 [-0.34, -0.18] | 1/5 | 0.92 / 0.88 |
| C01 · agi, risk, people | 8.5% → 6.3% | -0.44 ✓ | -0.36 [-0.44, -0.31] | 5/5 | 0.68 / 0.60 |
| C11 · alignment, human, agent | 8.4% → 4.8% | -0.81 ✓ | -0.95 [-1.25, -0.64] | 4/5 | 0.63 / 0.33 |
| C04 · alignment, research, problem | 12.8% → 3.6% | -1.85 ✓ | -1.84 [-1.93, -1.80] | 5/5 | 0.90 / 0.88 |
| C14 · agent, utility, agents | 7.5% → 1.9% | -1.97 ✓ | -1.93 [-2.05, -1.78] | 5/5 | 0.72 / 0.43 |
| C19 · theory, natural, decision | 6.0% → 1.5% | -2.01 ✓ | -1.52 [-2.01, +0.34] | 4/5 | 0.69 / 0.00 |

**How to read this.** Every seed's clusters are matched one-to-one to the reference clusters by document overlap. A finding is robust when its shift keeps the same sign and stays significant across seeds and the matched clusters overlap well (Jaccard close to 1). A low Jaccard means the cluster itself moves between runs: read its shift as a property of that particular partition, not of a stable topic. Intervals within each run reflect the sampling of papers; the spread across seeds reflects the randomness of the method.
