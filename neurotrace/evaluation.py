"""Simple explicit event scoring, not an implementation of SzCORE."""

import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)


def merged_events(intervals, positive):
    merged = []
    for (a, b), flag in zip(intervals, positive):
        if not flag:
            continue
        if merged and abs(merged[-1][1] - a) < 1e-7:
            merged[-1] = (merged[-1][0], float(b))
        else:
            merged.append((float(a), float(b)))
    return merged


def event_counts(reference, predicted):
    """One-to-one overlap matching using maximum bipartite matching."""
    assigned = {}

    def match(i, seen):
        a, b = predicted[i]
        for j, (c, d) in enumerate(reference):
            if j in seen or min(b, d) <= max(a, c):
                continue
            seen.add(j)
            if j not in assigned or match(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    tp = sum(match(i, set()) for i in range(len(predicted)))
    return tp, len(predicted) - tp, len(reference) - tp


def ratio(a, b):
    return float(a / b) if b else None


def evaluate(parts, threshold):
    """parts: sequence of (recording, labels, intervals, probabilities)."""
    labels = []
    probabilities = []
    tp = fp = fn = 0
    monitored = 0.0
    per_record = []
    for rec, y, t, p in parts:
        labels.extend(y)
        probabilities.extend(p)
        pred = merged_events(t, p >= threshold)
        stop = float(t[-1, 1])
        actual = [
            (max(0, a), min(b, stop)) for a, b in rec.events if a < stop and b > 0
        ]
        a, b, c = event_counts(actual, pred)
        tp += a
        fp += b
        fn += c
        monitored += stop / 3600
        per_record.append(
            {
                "subject": rec.subject,
                "record": rec.record_id,
                "event_tp": a,
                "event_fp": b,
                "event_fn": c,
                "hours": round(stop / 3600, 6),
            }
        )
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    prediction = probabilities >= threshold
    return {
        "window_precision": float(precision_score(labels, prediction, zero_division=0)),
        "window_recall": float(recall_score(labels, prediction, zero_division=0)),
        "window_f1": float(f1_score(labels, prediction, zero_division=0)),
        "window_average_precision": float(
            average_precision_score(labels, probabilities)
        )
        if labels.sum()
        else None,
        "event_precision": ratio(tp, tp + fp),
        "event_sensitivity": ratio(tp, tp + fn),
        "event_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_alarms_per_hour": ratio(fp, monitored),
        "event_tp": tp,
        "event_fp": fp,
        "event_fn": fn,
        "test_hours": monitored,
        "test_window_count": len(labels),
        "per_record": per_record,
    }
