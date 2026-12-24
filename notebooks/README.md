# Notebooks Directory

Keep exploration and Google Colab execution notebooks here, importing shared logic directly from `src/` rather than duplicating preprocessing or training code.

- `02_train_and_tune.ipynb` — Earlier Colab runner preserved for historical Shard-0 / intermediate run provenance.
- `03_error_analysis.ipynb` — Executed Milestone 2 error analysis & comparison charts on local RTX 4060 Shard-0 results (`1,147` images).
- `04_full_dataset_colab.ipynb` — Dedicated, fault-tolerant **Full-Dataset (28 Shards · `11,743` Images)** Google Colab pipeline importing `src/` directly with atomic Google Drive checkpointing, `last.pt` resume, validation-only `max_det` + threshold tuning, and one-shot held-out test evaluation.
