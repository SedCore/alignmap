# Method comparison

18,809 papers from lesswrong (11,960), arxiv (3,787), alignmentforum (3,062). Each arm was run with 3 seeds (0, 1, 2); cells show the mean ± standard deviation over seeds.

| Arm | Embedder | Clustering | Clusters | Noise | Stability (ARI) | Tag agreement (AMI) | V-measure | Tagged posts clustered | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| lsa k=20 | tfidf+lsa | no reduction → k-means (k=20) | 20.0 ± 0.0 | 0.0% ± 0.0% | 0.608 ± 0.026 | 0.261 ± 0.004 | 0.271 ± 0.004 | 100.0% ± 0.0% | 29 |
| specter UMAP k=20 | sentence-transformers/allenai-specter | UMAP(5d, n_neighbors=250) → k-means (k=20) | 20.0 ± 0.0 | 0.0% ± 0.0% | 0.645 ± 0.040 | 0.233 ± 0.001 | 0.244 ± 0.001 | 100.0% ± 0.0% | 116 |
| bge-small UMAP k=20 | BAAI/bge-small-en-v1.5 | UMAP(10d, n_neighbors=30) → k-means (k=20) | 20.0 ± 0.0 | 0.0% ± 0.0% | 0.615 ± 0.016 | 0.297 ± 0.002 | 0.308 ± 0.002 | 100.0% ± 0.0% | 31 |

**How to read this.** *Tag agreement* is the adjusted mutual information between a method's clusters and the topic tags that LessWrong / Alignment Forum / EA Forum authors attached to their posts. The method never sees the tags, so a higher value means its clusters match human topic judgements better. AMI corrects for chance and for different numbers of clusters; it is computed on tagged posts the method placed in a cluster, so read it together with *Tagged posts clustered* and *Noise*. *Stability* is the mean adjusted Rand index between runs on random 80% subsamples; *Noise* is the share of papers a density-based method leaves unassigned. Tags are weak supervision: unevenly applied, multi-label (reduced to one), and coarser than some clusters.

Tags used as reference labels: `Interpretability (ML & AI)`, `AI Risk`, `Language Models (LLMs)`, `AI Governance`, `AI Control`, `Machine Learning  (ML)`, `AI Timelines`, `MATS Program`, `AI Evaluations`, `AI Alignment Fieldbuilding`, `GPT`, `Existential risk`, `Outer Alignment`, `Inner Alignment`, `Deceptive Alignment`, `AI Takeoff`, `Agent Foundations`, `Fiction`, `OpenAI`, `Sparse Autoencoders (SAEs)`, `Ethics & Morality`, `Reinforcement learning`, `Forecasting & Prediction`, `Logic & Mathematics`, `Corrigibility`, `AI Capabilities`, `ChatGPT`, `Economics`, `Chain-of-Thought Alignment`, `Agency`.
