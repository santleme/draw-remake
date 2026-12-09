#!/usr/bin/env python3
"""Compare DrawRemake replay JSONL against sparse frame-level annotations."""
import argparse
import json
import math
import sys


def read_jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values, fraction):
    """Nearest-rank percentile, matching the C++ telemetry."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize(values):
    return {'n': len(values), 'median': percentile(values, 0.5), 'p90': percentile(values, 0.9),
            'p95': percentile(values, 0.95), 'max': max(values) if values else None}


def evaluate(annotations, replay, tolerance_px):
    by_type = {}
    for record in replay:
        by_type.setdefault(record.get('type'), {})[record.get('sequence')] = record
    frames = [r for r in annotations if r.get('type') == 'frame']

    tip_errors, corner_errors = [], []
    visible = reported = within = hidden = false_visible = 0
    contact = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    missing = 0
    for truth in frames:
        sequence = truth['sequence']
        paper = by_type.get('paper', {}).get(sequence)
        pen = by_type.get('pen', {}).get(sequence)
        state = by_type.get('contact', {}).get(sequence)
        if paper is None and pen is None:
            missing += 1
            continue
        if 'paper_corners' in truth and paper and paper.get('corners_image'):
            # the writer emits null for a non-finite corner; it has no error to report
            corner_errors.extend(math.dist(a, b) for a, b in zip(truth['paper_corners'], paper['corners_image'])
                                 if b is not None)
        # A coasting prediction is not a claim that the tip is visible.
        claims_tip = bool(pen and pen.get('tip_visible') and pen.get('tip_image') is not None)
        if truth.get('visibility') == 'visible':
            visible += 1
            if claims_tip:
                reported += 1
                error = math.dist(truth['tip_image'], pen['tip_image'])
                tip_errors.append(error)
                within += error <= tolerance_px
        elif truth.get('visibility') in ('absent', 'occluded'):
            hidden += 1
            false_visible += claims_tip
        if truth.get('contact') in ('touch', 'hover'):
            actual = truth['contact'] == 'touch'
            predicted = bool(state and state.get('state') == 'touch')
            contact[('t' if actual == predicted else 'f') + ('p' if predicted else 'n')] += 1

    return {
        'annotated_frames': len(frames), 'frames_missing_from_replay': missing,
        'tip_error_px': summarize(tip_errors),
        'tip_visible_frames': visible, 'tip_reported_when_visible': reported,
        'tip_within_tolerance': within, 'tolerance_px': tolerance_px,
        'tip_hidden_frames': hidden, 'false_visible_when_hidden': false_visible,
        'paper_corner_error_px': summarize(corner_errors),
        'contact': contact,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--replay', required=True)
    parser.add_argument('--tolerance-px', type=float, default=15.0)
    args = parser.parse_args()
    result = evaluate(read_jsonl(args.annotations), read_jsonl(args.replay), args.tolerance_px)
    if result['annotated_frames'] == result['frames_missing_from_replay']:
        print('nenhum frame anotado encontrado no replay', file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
