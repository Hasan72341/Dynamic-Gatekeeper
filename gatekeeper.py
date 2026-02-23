import torch

class DynamicGatekeeper:
    def __init__(self, z_threshold=-0.5, is_logits=False):
        self.z_threshold = z_threshold
        self.is_logits = is_logits

    def filter(self, scores):
        scores = torch.tensor(scores, dtype=torch.float32)
        if self.is_logits:
            scores = torch.sigmoid(scores)            
        n = len(scores)
        mean = scores.mean()
        std = scores.std()

        if std < 1e-5:
            if mean > 0.7:
    
                return torch.ones(n, dtype=torch.bool)
            else:
    
                mask = torch.zeros(n, dtype=torch.bool)
                mask[torch.argmax(scores)] = True
                return mask

        sorted_scores, sorted_indices = torch.sort(scores, descending=True)

        gaps = sorted_scores[:-1] - sorted_scores[1:]
        max_gap = torch.max(gaps)
        gap_index = torch.argmax(gaps)

        dominance_ratio = sorted_scores[0] / (sorted_scores[1] + 1e-8)

        if max_gap > std:

            k = gap_index + 1
            
        elif dominance_ratio > 1.5 and mean < 0.7:

            k = 1
            
        else:
            z_scores = (sorted_scores - mean) / std
            valid_indices = torch.where(z_scores >= self.z_threshold)[0]
            k = len(valid_indices)

        k = max(1, min(k, n))

        mask = torch.zeros(n, dtype=torch.bool)
        mask[sorted_indices[:k]] = True

        return mask


gatekeeper = DynamicGatekeeper()

test = {
    "Easy Batch ":
        [0.95, 0.94, 0.93, 0.40, 0.35, 0.30, 0.25, 0.20, 0.10, 0.05],

    "Hard Batch ":
        [0.45, 0.42, 0.40, 0.41, 0.39, 0.38, 0.44, 0.43, 0.37, 0.36],

    "Mixed Batch":
        [0.88, 0.85, 0.10, 0.12, 0.90, 0.15, 0.20, 0.80, 0.18, 0.05],

    "Smooth Strong Batch":
        [0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81, 0.79, 0.77],

    "Flat High Batch":
        [0.95] * 10,

    "Flat Low Batch":
        [0.40] * 10
}

for name, scores in test.items():
    mask = gatekeeper.filter(scores)
    print(name)
    print("Scores:", scores)
    print("Keep mask:", mask.tolist(), end="\n\n")