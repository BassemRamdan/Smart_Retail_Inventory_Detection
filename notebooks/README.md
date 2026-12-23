# Notebooks Directory

Keep exploration and Google Colab execution notebooks here, importing shared logic directly from `src/` rather than duplicating preprocessing or training code.

- `01_data_eda_and_split.ipynb` — Clean Milestone 1 runner calling `src.data.run_milestone1` (refactored from `AI_Platform_Final_Project_Milestone1.ipynb`).
- `02_train_and_tune.ipynb` — Colab GPU runner calling `src.models.train_yolo`, `src.models.train_faster_rcnn`, and `src.evaluation.threshold_tuning`.
- `03_error_analysis.ipynb` — Missed/duplicate box inspection and density-bucket counting error charts on `val` and held-out `test`.
