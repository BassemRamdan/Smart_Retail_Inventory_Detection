# Automated Test Suite (`tests/`)

Run the full test suite from project root:
```powershell
pytest -v
```

- `test_preprocessing.py` — Shared EXIF transpose, `1280px` letterbox parity, and inverse bounding-box mapping.
- `test_counting.py` — NMS deduplication, zone assignment, empty-gap flags, and evaluation metrics.
- `test_data_integrity.py` — Multi-shard glob discovery, corrupt/empty box handling, and cross-split dHash leakage prevention.
- `test_training_resume.py` — Atomic checkpoint backups and real Ultralytics interrupt/resume epoch continuation check.
- `test_evaluation_full.py` — Data-driven `max_det` sweeps, raw candidate non-saturation, and size/density stratification.
- `test_mlops.py` — MLflow experiment logging, model registry rollback, runtime drift alerts, and review queue behavior.
- `test_api.py` & `test_backend_qa.py` — FastAPI `/health`, `/ready`, `/model-info`, `/predict` validation errors (`400`/`413`/`415`/`422`), `/history`, `/alerts`, `/feedback`, `/monitoring`, `/samples`, and CORS headers.
- `test_scenarios.py` — Crowded-shelf (`350+` items), extreme-lighting drift, and `ShelfDataset` Loader scenarios.
