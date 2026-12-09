# StreamBuy Multimodal Feature Store — Engineering Portfolio

## Project and scope

I reproduced the Chapter 2 StreamBuy playbook from *Data Engineering for Multimodal AI* in GitHub Codespaces. I traced the ingestion and retrieval paths, measured embedding behavior on the bundled catalog, and verified product submission, job completion, and vector search through the running API.

FastAPI accepts product records and precomputed search vectors. The worker extracts embeddings with pretrained encoders. PostgreSQL stores product metadata, job state, and processing results. Milvus indexes embeddings in modality-specific collections and returns product IDs with distances.

## Implementation findings

- **Encoder reuse.** Two calls for `Modality.IMAGE` on the same `EncoderFactory` returned the same `ImageEncoder` instance. The API creates one task manager and processor per server process, so jobs handled by that process share the encoder cache.
- **Validation boundaries.** A direct probe showed that `ProcessingJob` accepts `modalities=["audio"]` and `status="queued"` because those fields are typed as `List[str]` and `str`. The worker selects inputs from the three recognized `data_paths` keys, the search route validates its path parameter against `Modality`, and worker code controls job transitions.
- **Storage and identity.** PostgreSQL links products to jobs and jobs to result rows through foreign keys. It stores the embedding in `processing_results.feature_vector`. Milvus stores a searchable copy in a modality-specific collection tagged with `product_id`, linking hits back to the product record.
- **Index configuration.** This checkout creates `IVF_FLAT` indexes with L2 distance and `nlist=128`, and requests `nprobe=10` at search time. The chapter describes `nlist=1024`. Startup reuses existing collections, so the index creation settings apply to new collections.
- **Execution and failure behavior.** The worker runs as an in-process `asyncio` task. Encoder inference and Milvus insert/flush are synchronous calls inside that task and can delay other event-loop work. The worker writes to Milvus before saving result rows to PostgreSQL, so a later failure can leave an earlier vector searchable while the job is marked `failed`. These are findings from tracing the code.

## Encoder verification

I used Python 3.12.16 with local ResNet18 and all-MiniLM-L6-v2 weights. The first test run passed image and review encoding, then stopped because the sample MP4 was still a Git LFS pointer. I initialized Git LFS for the checkout, fetched the single clip used by the video test, and reran the suite.

```bash
git lfs install --local
git lfs pull --include="sample_data/product_videos/white_sneakers.mp4"
.venv/bin/python test_pipeline.py
```

All five checks passed, including batch encoding of 19 images.

| Input | Encoder | Observed shape | Observed L2 norm |
|---|---|---:|---:|
| Product photo | ResNet18 | `(512,)` | `1.000000` |
| Review text | all-MiniLM-L6-v2 | `(384,)` | `1.000000` |
| Product clip | ResNet18 over sampled frames | `(512,)` | `1.000000` |

## Embedding diagnostics

| Check | Observed result |
|---|---|
| White sneaker photo vs. white sneaker clip | Cosine similarity **0.6999** |
| White sneaker photo vs. blue-and-yellow sneaker photo | **0.6403** |
| White sneaker photo vs. powder-blue headphones photo | **0.5811** |
| Blue-and-yellow sneaker photo vs. powder-blue headphones photo | **0.5764** |
| White sneaker photo and its review | **512** and **384** dimensions in separate embedding spaces |
| Per-dimension statistics across 19 image vectors | Means ranged from **0.008675** to **0.099622**. Median standard deviation was **0.023980**. The highest was **0.060144**, with the next four between **0.055068** and **0.058855**. |
| Cosine similarity across 171 unique image pairs | Mean **0.5990**, minimum **0.4341**, maximum **0.8709** |

The two sneaker photos ranked closer to each other than either did to the headphones, though both different-category scores exceeded the chapter's illustrative **0.3** threshold. The catalog mean was above the chapter's **0.3–0.5** example range. The five highest standard deviations were close to one another, so this check showed no clear single-coordinate outlier. These measurements describe the bundled catalog. Evaluating retrieval quality would require relevance judgments across more queries.

## Full-stack verification

I started the repository's Docker Compose stack with PostgreSQL 16 and Milvus 3.0.3. PostgreSQL, Milvus, etcd, and MinIO reported healthy. FastAPI connected to both databases and created the image, video, and review collections.

| Check | Observed result |
|---|---|
| `POST /products/` | Submitted **Blue Yellow Sneakers** with image and review inputs. The API returned product `1`, job `1`, and status `pending`. |
| `GET /jobs/1` | Returned `success` with **2 modalities processed**. |
| `GET /products/1/features` | Returned image and review result records, both tied to job `1`. |
| `POST /search/image?limit=5` | Re-encoded the ingested photo. Milvus returned product `1` at distance **0.0**. |
| `POST /search/review?limit=5` | Encoded a new query about comfortable sneakers. Milvus returned product `1` at distance **1.1566**. |

The image self-match verified the path from encoding through indexing and retrieval. The review query verified that a new text embedding could search stored review features. Both searches used a one-product collection, so they verified that the endpoints worked for this product. I verified video encoding and image-to-video cosine similarity separately in the encoder suite.

## Attribution

This work follows the Chapter 2 companion implementation from *Data Engineering for Multimodal AI*. The original application and sample data are credited to the upstream project. This log documents my reproduction, runtime checks, measurements, and implementation analysis.

[Upstream StreamBuy playbook](https://github.com/Data-Engineering-for-Multimodal-AI/playbook-02-multimodal-feature-store-streambuy)
