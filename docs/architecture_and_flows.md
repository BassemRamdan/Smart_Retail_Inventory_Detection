# System Architecture & Pipeline Flows

## 1. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph Client ["Browser Client (Retail Vision UI)"]
        UI["7-View SPA (ES Modules)<br/>Overview · Image Analysis · Zones · Alerts · History · Model Info · Monitoring"]
    end

    subgraph Backend ["FastAPI Backend (api/)"]
        MAIN["main.py (CORS, Error Handlers, Static Web)"]
        R1["routes/system.py<br/>/health · /ready · /model-info · /monitoring"]
        R2["routes/inference.py<br/>/predict · /samples · /samples/{name}"]
        R3["routes/analytics.py<br/>/history · /alerts · /feedback"]
        SVC["service.py (ShelfAnalysisService)"]
    end

    subgraph CoreML ["Computer Vision & MLOps Core (src/)"]
        PRE["data/preprocessing.py<br/>EXIF Normalize + 1280x1280 Letterbox"]
        DET["models/detector.py<br/>ShelfDetector (YOLO11s @ 960px)"]
        CNT["models/counting.py<br/>NMS + Zone Assignment + Gap Detector"]
        OPS["mlops/ (Telemetry, Drift, Review Queue, Registry)"]
    end

    subgraph Storage ["Local Persistence"]
        WTS["models/full_dataset/best.pt<br/>models/registry.json"]
        META["data/meta_full/ & data/meta/<br/>Validation & Test Summaries"]
        LOGS["logs/ (inference_events.jsonl,<br/>analysis_history.jsonl, history_images/)"]
    end

    UI -->|REST JSON / Multipart| MAIN
    MAIN --> R1 & R2 & R3
    R1 & R2 & R3 --> SVC
    SVC --> PRE --> DET --> CNT
    SVC --> OPS
    DET -.-> WTS
    R1 -.-> META
    SVC -.-> LOGS
```

---

## 2. Full 28-Shard Data & Leakage Control Pipeline

```mermaid
flowchart LR
    HF["SKU-110K Hugging Face<br/>28 Shards · 11.44 GB · 11,743 records"] --> DEC["Decode + EXIF Transpose<br/>Filter Corrupt Images (4 train, 1 test)"]
    DEC --> DEDUP["Remove Exact Duplicate Boxes<br/>(3 removed in train) & Filter <2px Boxes"]
    DEDUP --> LB["1280x1280 Aspect-Preserving Letterbox<br/>Normalized YOLO Labels"]
    LB --> DHASH["256-bit dHash Leakage Check<br/>(Hamming <= 25 -> 6 cross-split pairs)"]
    DHASH --> CLEAN["Clean Official Splits (Test Untouched)<br/>Train: 8,210 · Val: 587 · Test: 2,935"]
    CLEAN --> TRAIN["YOLO11s @ 960px Training<br/>(Epoch 15/50 · Drive Checkpoint Sync)"]
```

---

## 3. Model Inference & Zone Counting Flow

```mermaid
sequenceDiagram
    participant User as Store Associate / UI
    participant API as POST /predict
    participant Val as Upload & Param Validator
    participant Prep as EXIF + Letterbox (preprocessing.py)
    participant YOLO as ShelfDetector (full_yolo11s_960)
    participant Zone as Counting & Zone Engine

    User->>API: Shelf Photo + Thresholds (conf=0.20, iou=0.40, max_det=718)
    API->>Val: Verify size (<=25MB), JPEG/PNG/WEBP, >=16px, valid bounds
    Val-->>API: 400 / 413 / 415 / 422 on invalid input
    Val->>Prep: Decode bytes & pad onto 1280x1280 canvas
    Prep->>YOLO: Forward pass at imgsz=960, max_det=718
    YOLO->>Zone: Map boxes to original pixels & run NMS deduplication
    Zone->>Zone: Split width into N horizontal zones (Left/Center/Right)<br/>Compute gap >= 20% & compare against ceil(low_stock / zones)
    Zone-->>API: Persist history + MLOps event + drift check -> PredictionResponse JSON
    API-->>User: Render boxes, scores, zone dividers, alerts & zoomable canvas
```

---

## 4. Validation-First Evaluation & Promotion Flow

```mermaid
flowchart LR
    CKPT["Epoch 15 Checkpoint (best.pt)"] --> VAL["Full Validation Split Only (587 imgs)"]
    VAL --> MD["max_det Study (300..900)<br/>600 truncated 2 imgs; 718 zero truncation"]
    MD --> GRID["(conf, iou) Grid Search<br/>Selected: conf=0.20, iou=0.40, max_det=718"]
    GRID --> LOCK["Locked Thresholds Frozen"]
    LOCK --> TEST["One-Shot Held-Out Test (2,935 imgs, 431,419 boxes)<br/>mAP@0.5=0.8726 · MAE=13.42"]
    TEST --> REG["models/registry.json Promotion<br/>Active: full_yolo11s_960 | Rollback: local_tuned_yolo11s_960"]
```
