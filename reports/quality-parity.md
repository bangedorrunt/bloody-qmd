# qmd quality comparison (Blood vs Rust)

- `search`: 9/10 queries identical file order, max score diff 5.39e-04
- `vsearch`: 10/10 queries identical file order, max score diff 9.88e-05
- `get --full`: 4/4 documents byte-identical
- `ls`: byte-identical
- `ls concepts`: byte-identical
- `status`: byte-identical

## query (hybrid + rerank) on labeled concept queries

| Query | Target | Blood rank | Rust rank | vsearch candidates same |
| --- | --- | ---: | ---: | --- |
| what is bm25 | entities/36333564-bm25.md | 1 | 2 | yes |
| reranking in rag pipelines | concepts/36386535-reranking-in-rag-pipelines.md | 1 | 1 | yes |
| reciprocal rank fusion | concepts/36643632-reciprocal-rank-fusion-rrf.md | 1 | 1 | yes |
| hybrid search | concepts/38316462-hybrid-search.md | 1 | 3 | yes |
| hybrid retrieval embeddings bm25 | concepts/30343439-hybrid-retrieval-embeddings--bm25.md | 1 | 2 | yes |
| mcp server integration | concepts/61303266-mcp-server-integration.md | 1 | 2 | yes |
| knowledge graph construction | concepts/knowledge-graph-construction.md | 2 | 3 | yes |
| hypothetical document embedding hyde | concepts/38313331-hypothetical-document-embedding-hyde.md | 1 | 1 | yes |
| document based chunking | concepts/37663838-document-based-chunking.md | 1 | 3 | yes |
| confidence aware reranking | concepts/32663037-confidence-aware-reranking.md | 1 | 1 | yes |

- Blood MRR@10 0.9500, top-1 9/10
- Rust MRR@10 0.6500, top-1 4/10
- vsearch candidate lists identical: 10/10
