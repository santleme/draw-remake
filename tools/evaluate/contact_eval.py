#!/usr/bin/env python3
"""Evaluate frame-level contact predictions from DrawRemake replay JSONL."""
import argparse
import json
import sys


def load_contact_records(path):
    records = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('type') == 'contact':
                records.append(record)
    return sorted(records, key=lambda record: record['sequence'])


def binary_metrics(labels):
    tp = sum(1 for truth, pred in labels if truth and pred)
    tn = sum(1 for truth, pred in labels if not truth and not pred)
    fp = sum(1 for truth, pred in labels if not truth and pred)
    fn = sum(1 for truth, pred in labels if truth and not pred)
    # None means undefined (empty denominator), not a perfect score.
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    accuracy = (tp + tn) / len(labels) if labels else 0.0
    hover_fp_rate = fp / (fp + tn) if fp + tn else None
    return {
        'frames': len(labels), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
        'hover_false_positive_rate': hover_fp_rate,
    }


def transition_latency(records, start, end):
    def predicted(record):
        return record.get('state') == 'touch'
    onset = None
    for record in records:
        if record['sequence'] >= start and predicted(record):
            onset = record['sequence'] - start
            break
    offset = None
    for record in records:
        if record['sequence'] >= end and not predicted(record):
            offset = record['sequence'] - end
            break
    return onset, offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', required=True)
    parser.add_argument('--touch-start', type=int, required=True)
    parser.add_argument('--touch-end', type=int, required=True)
    args = parser.parse_args()

    records = load_contact_records(args.replay)
    if not records:
        print('nenhum registro contact encontrado', file=sys.stderr)
        return 2
    labels = []
    for record in records:
        truth = args.touch_start <= record['sequence'] < args.touch_end
        pred = record.get('state') == 'touch'
        labels.append((truth, pred))
    metrics = binary_metrics(labels)
    onset, offset = transition_latency(records, args.touch_start, args.touch_end)
    metrics['onset_latency_frames'] = onset
    metrics['offset_latency_frames'] = offset
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
