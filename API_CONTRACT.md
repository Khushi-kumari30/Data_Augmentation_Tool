# API Contract (Base URL: http://localhost:8000)

## 1. POST /upload
- Request: `multipart/form-data` with `file` (CSV or ZIP) and `modality` ("tabular" | "image" | "audio").
- Response:
```json
{
  "dataset_id": "uuid",
  "modality": "tabular",
  "filename": "data.csv",
  "size_kb": 120.5
}
```

## 2. GET /analyze/{dataset_id}
- Response:
```json
{
  "dataset_id": "uuid",
  "modality": "tabular",
  "quality_score": 82,
  "summary": {
    "total_items": 1000,
    "issues_found": 3
  },
  "issues": [
    "15 missing values found",
    "Class imbalance detected"
  ],
  "metrics": {},
  "class_distribution": {
    "class_a": 400,
    "class_b": 600
  },
  "preview": []
}
```

## 3. POST /augment/{dataset_id}
- Request: JSON
```json
{
  "target_column": "label",
  "techniques": ["smote"],
  "params": {
    "noise_level": 0.05
  }
}
```
*(Note: `target_column` is for tabular only.)*

- Response:
```json
{
  "dataset_id": "uuid",
  "before": {
    "total_items": 1000,
    "class_distribution": {
      "class_a": 400,
      "class_b": 600
    }
  },
  "after": {
    "total_items": 1200,
    "class_distribution": {
      "class_a": 600,
      "class_b": 600
    }
  },
  "changes": [
    "Applied SMOTE to balance classes"
  ],
  "preview": [],
  "download_url": "/download/{dataset_id}"
}
```

## 4. GET /download/{dataset_id}
- Response: File download (`.csv` for tabular, `.zip` for image/audio).

## 5. GET /media/{dataset_id}/{file_path}
- Response: Streams individual audio clips (`.wav`) for side-by-side playback in the browser.