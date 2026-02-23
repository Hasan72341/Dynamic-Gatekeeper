# Dynamic Gatekeeper

A batch-relative filtering algorithm for Retrieval-Augmented Generation (RAG) pipelines. It dynamically decides which retrieved passages to keep based on the **statistical distribution** of relevance scores within each batch, rather than relying on a fixed threshold.

## Problem

Traditional RAG systems use a hard confidence threshold (e.g., keep if score > 0.7) to filter retrieved passages. This fails because:

- **Easy queries** produce many high-scoring passages — a fixed cutoff works fine.
- **Hard queries** produce uniformly low scores — a fixed cutoff drops *everything*, leaving the LLM with no context.
- **Mixed queries** need nuanced selection that no single threshold can provide.

## How It Works

The `DynamicGatekeeper` normalises scores relative to the batch and applies a three-branch decision:

| Branch | Condition | Action |
|---|---|---|
| **Gap Detection** | Largest gap between sorted scores > σ | Keep everything above the gap |
| **Dominance Detection** | Top score ≫ second score and mean is low | Keep only the top passage |
| **Z-Score Fallback** | Otherwise | Keep passages with z-score ≥ threshold (default −0.5) |

A **flat-batch safety net** handles degenerate cases where all scores are nearly identical (σ ≈ 0).

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/Hasan72341/Dynamic-Gatekeeper.git
cd Dynamic-Gatekeeper

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run the Demo

The script includes six built-in test batches that demonstrate the algorithm's behaviour:

```bash
python gatekeeper.py
```

**Expected output:**

```
Easy Batch
Scores: [0.95, 0.94, 0.93, 0.4, 0.35, 0.3, 0.25, 0.2, 0.1, 0.05]
Keep mask: [True, True, True, False, False, False, False, False, False, False]

Hard Batch
Scores: [0.45, 0.42, 0.4, 0.41, 0.39, 0.38, 0.44, 0.43, 0.37, 0.36]
Keep mask: [True, True, True, True, True, True, True, True, True, True]

...
```

### Use in Your Own Code

```python
from gatekeeper import DynamicGatekeeper

gatekeeper = DynamicGatekeeper(z_threshold=-0.5)

# Pass in a list of relevance scores from your retriever
scores = [0.92, 0.88, 0.30, 0.25, 0.10]
mask = gatekeeper.filter(scores)

# Use the mask to select passages
passages = ["passage_A", "passage_B", "passage_C", "passage_D", "passage_E"]
kept = [p for p, keep in zip(passages, mask.tolist()) if keep]
print(kept)  # ['passage_A', 'passage_B']
```

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `z_threshold` | `float` | `-0.5` | Minimum z-score for a passage to be kept (used in the fallback branch). Lower values keep more passages. |
| `is_logits` | `bool` | `False` | Set to `True` if your retriever outputs raw logits instead of probabilities. A sigmoid will be applied automatically. |

## Project Structure

```
Dynamic Gatekeeper/
├── gatekeeper.py        # Core algorithm + demo
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## License

This project is provided as-is for academic and research use.
