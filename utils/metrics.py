import torch


class SegmentationMetrics:
    def __init__(self, num_classes, device):
        self.num_classes = num_classes
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    def update(self, logits, target):
        prediction = logits.argmax(dim=1)
        pairs = (self.num_classes * target + prediction).flatten()
        counts = torch.bincount(pairs, minlength=self.num_classes**2)
        self.confusion += counts.reshape_as(self.confusion)

    def compute(self):
        counts = self.confusion.cpu().to(torch.float64)
        true_positives = counts.diag()
        target_pixels = counts.sum(dim=1)
        predicted_pixels = counts.sum(dim=0)
        union = target_pixels + predicted_pixels - true_positives

        iou = true_positives / union.clamp_min(1)
        present = union > 0
        foreground = present.clone()
        foreground[0] = False

        f1 = (2 * true_positives) / (target_pixels + predicted_pixels).clamp_min(1)
        precision = true_positives / predicted_pixels.clamp_min(1)
        recall = true_positives / target_pixels.clamp_min(1)

        scores = {
            "pixel_accuracy": (true_positives.sum() / counts.sum().clamp_min(1)).item(),
            "miou": _mean(iou, present),
            "foreground_miou": _mean(iou, foreground),
            "foreground_f1": _mean(f1, foreground),
            "foreground_precision": _mean(precision, foreground),
            "foreground_recall": _mean(recall, foreground),
        }
        for category, (score, is_present) in enumerate(zip(iou.tolist(), present.tolist())):
            scores[f"iou_{category}"] = score if is_present else None
        return scores


def _mean(values, mask):
    return (values[mask].sum() / mask.sum().clamp_min(1)).item()
