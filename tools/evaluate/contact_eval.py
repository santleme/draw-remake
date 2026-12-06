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
    """Frame-level contact metrics.

    Precision/recall/F1 are None when their denominator is zero: a window with no touch frame,
    or a predictor that never fires, measured nothing and must not report a perfect score.
    Hover false-positive rate stays 0.0 because "no hover frames" genuinely means no false
    positives for that term.
    """
    tp = sum(1 for truth, pred in labels if truth and pred)
    tn = sum(1 for truth, pred in labels if not truth and not pred)
    fp = sum(1 for truth, pred in labels if not truth and pred)
    fn = sum(1 for truth, pred in labels if truth and not pred)
    positive_truth = tp + fn
    positive_predictions = tp + fp
    precision = tp / positive_predictions if positive_predictions else None
    recall = tp / positive_truth if positive_truth else None
    measured = (positive_truth + positive_predictions) > 0
    if not measured:
        f1 = None
    else:
        # A missing side is a real zero, not a missing metric: never firing while the sheet was
        # touched is F1 = 0, not "undefined". Only a window where nothing happened is vacuous.
        effective_precision = precision if precision is not None else 0.0
        effective_recall = recall if recall is not None else 0.0
        denominator = effective_precision + effective_recall
        f1 = 2 * effective_precision * effective_recall / denominator if denominator else 0.0
    accuracy = (tp + tn) / len(labels) if labels else None
    hover_fp_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        'frames': len(labels), 'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
        'hover_false_positive_rate': hover_fp_rate,
        # False when the window exercised neither touch nor any positive prediction: F1 then
        # measures nothing and must not be read as a score.
        'f1_is_vacuous': not measured,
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
    if metrics['f1_is_vacuous']:
        print('janela sem contato ou sem predicao de contato: F1 nao e mensuravel', file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
