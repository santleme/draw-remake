#!/usr/bin/env python3
"""Run seeded Line-B gradient tracking once per video and score it against annotations.

The C++ binary decodes the video once and evaluates many independent seeds. This script owns
seed selection and aggregate metrics; seeds are always visible annotated tips, never detector output.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize_numeric(values):
    return {
        'n': len(values),
        'median': percentile(values, 0.5),
        'p90': percentile(values, 0.9),
        'p95': percentile(values, 0.95),
        'max': max(values) if values else None,
    }


def load_annotations(path):
    rows = read_jsonl(path)
    meta = rows[0] if rows and rows[0].get('type') == 'meta' else {}
    frames = [row for row in rows if row.get('type') == 'frame']
    return meta, frames


def select_seeds(frames, total_frames, horizon, frame_min, frame_max, stride):
    visible = [row for row in frames
               if row.get('visibility') == 'visible' and 'tip_image' in row
               and frame_min <= row['sequence'] <= frame_max
               and row['sequence'] + horizon <= total_frames]
    return visible[::max(1, stride)]


def write_seeds(path, seeds):
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write('# sequence tip_x_px tip_y_px\n')
        for row in seeds:
            handle.write(f"{row['sequence']} {row['tip_image'][0]} {row['tip_image'][1]}\n")


def bucket_for_gap(gap):
    if gap <= 4:
        return '1-4'
    if gap <= 8:
        return '5-8'
    if gap <= 16:
        return '9-16'
    if gap <= 32:
        return '17-32'
    return '33-64'


def empty_bucket():
    return {'targets': 0, 'predicted': 0, 'within15': 0, 'errors': []}


def finish_bucket(bucket):
    errors = bucket.pop('errors')
    return {
        **bucket,
        'coverage': bucket['predicted'] / bucket['targets'] if bucket['targets'] else None,
        'within15_over_targets': bucket['within15'] / bucket['targets'] if bucket['targets'] else None,
        'error_px': summarize_numeric(errors),
    }


def evaluate_tracks(annotations, tracks, seeds, horizon):
    frames_by_sequence = {row['sequence']: row for row in annotations}
    track_by_seed_sequence = {}
    summaries = {}
    for row in tracks:
        if row.get('type') == 'gradient_pen':
            track_by_seed_sequence[(row['seed'], row['sequence'])] = row
        elif row.get('type') == 'gradient_seed_summary':
            summaries[row['seed']] = row

    per_seed = []
    all_errors = []
    targets = predicted = within15 = 0
    hidden_targets = hidden_false_visible = 0
    buckets = {name: empty_bucket() for name in ['1-4', '5-8', '9-16', '17-32', '33-64']}

    for seed_row in seeds:
        seed = seed_row['sequence']
        summary = summaries.get(seed, {})
        seed_targets = seed_predicted = seed_within15 = 0
        seed_errors = []
        for sequence in range(seed + 1, min(seed + horizon, max(frames_by_sequence) + 1)):
            truth = frames_by_sequence.get(sequence)
            if truth is None:
                continue
            track = track_by_seed_sequence.get((seed, sequence))
            claims_visible = bool(track and track.get('tip_visible') and track.get('tip_image') is not None)
            if truth.get('visibility') == 'visible' and 'tip_image' in truth:
                gap = sequence - seed
                targets += 1
                seed_targets += 1
                bucket = buckets[bucket_for_gap(gap)]
                bucket['targets'] += 1
                if claims_visible:
                    error = math.dist(track['tip_image'], truth['tip_image'])
                    predicted += 1
                    seed_predicted += 1
                    bucket['predicted'] += 1
                    all_errors.append(error)
                    seed_errors.append(error)
                    bucket['errors'].append(error)
                    if error <= 15.0:
                        within15 += 1
                        seed_within15 += 1
                        bucket['within15'] += 1
            elif truth.get('visibility') in ('occluded', 'absent'):
                hidden_targets += 1
                hidden_false_visible += claims_visible

        per_seed.append({
            'seed': seed,
            'contact': seed_row.get('contact'),
            'frames_tracked': summary.get('frames_tracked', 0),
            'first_loss': summary.get('first_loss'),
            'targets': seed_targets,
            'predicted': seed_predicted,
            'within15': seed_within15,
            'error_median': percentile(seed_errors, 0.5),
        })

    tracked_counts = [row['frames_tracked'] for row in per_seed]
    survival = {str(frames): sum(count >= frames for count in tracked_counts) / len(tracked_counts)
                for frames in (4, 8, 16, 32, 64)} if tracked_counts else {}
    update_means = [summary.get('update_mean_ns', 0.0) for summary in summaries.values()]
    update_p95s = [summary.get('update_p95_ns', 0.0) for summary in summaries.values()]

    return {
        'runs': len(per_seed),
        'frames_tracked': summarize_numeric(tracked_counts),
        'survival_rate_at_least_n_frames': survival,
        'targets': targets,
        'predicted': predicted,
        'coverage': predicted / targets if targets else None,
        'within15': within15,
        'within15_over_targets': within15 / targets if targets else None,
        'within15_over_predicted': within15 / predicted if predicted else None,
        'error_px': summarize_numeric(all_errors),
        'hidden_targets': hidden_targets,
        'hidden_false_visible': hidden_false_visible,
        'hidden_false_visible_rate': hidden_false_visible / hidden_targets if hidden_targets else None,
        'gap_buckets': {name: finish_bucket(bucket) for name, bucket in buckets.items()},
        'update_time_ns': {
            'mean_of_seed_means': sum(update_means) / len(update_means) if update_means else None,
            'p95_of_seed_p95s': percentile(update_p95s, 0.95),
            'max_seed_p95': max(update_p95s) if update_p95s else None,
        },
        'worst_seeds': sorted(per_seed, key=lambda row: (row['frames_tracked'], -(row['error_median'] or 0.0)))[:10],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', required=True)
    parser.add_argument('--video', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--workdir', required=True)
    parser.add_argument('--paper-corners', type=float, nargs=8, required=True)
    parser.add_argument('--horizon', type=int, default=64)
    parser.add_argument('--patch', type=int)
    parser.add_argument('--max-residual', type=float)
    parser.add_argument('--no-axis', action='store_true')
    parser.add_argument('--fixed-template', action='store_true')
    parser.add_argument('--frame-min', type=int, default=0)
    parser.add_argument('--frame-max', type=int, default=1 << 30)
    parser.add_argument('--seed-stride', type=int, default=1)
    parser.add_argument('--label', default='gradient')
    args = parser.parse_args()

    meta, frames = load_annotations(args.annotations)
    total_frames = int(meta.get('frames') or 0)
    if total_frames <= 0:
        print('annotations meta.frames ausente', file=sys.stderr)
        return 2
    seeds = select_seeds(frames, total_frames, args.horizon, args.frame_min, args.frame_max, args.seed_stride)
    if not seeds:
        print('nenhuma seed elegível', file=sys.stderr)
        return 2

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    seeds_path = workdir / f'{args.label}-seeds.tsv'
    tracks_path = workdir / f'{args.label}-tracks.jsonl'
    summary_path = workdir / f'{args.label}-summary.json'
    write_seeds(seeds_path, seeds)

    command = [args.binary, '--input', args.video, '--seeds', str(seeds_path), '--output', str(tracks_path),
               '--horizon', str(args.horizon), '--paper-corners', *(str(value) for value in args.paper_corners)]
    if args.patch is not None:
        command += ['--patch', str(args.patch)]
    if args.max_residual is not None:
        command += ['--max-residual', str(args.max_residual)]
    if args.no_axis:
        command += ['--no-axis']
    if args.fixed_template:
        command += ['--fixed-template']
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return result.returncode

    metrics = evaluate_tracks(frames, read_jsonl(tracks_path), seeds, args.horizon)
    metrics['label'] = args.label
    metrics['video'] = args.video
    metrics['annotations'] = args.annotations
    metrics['seed_file'] = str(seeds_path)
    metrics['tracks'] = str(tracks_path)
    metrics['horizon'] = args.horizon
    metrics['seed_count'] = len(seeds)
    metrics['seed_stride'] = args.seed_stride
    metrics['variant'] = {'patch': args.patch, 'max_residual': args.max_residual, 'axis': not args.no_axis,
                          'update_template': not args.fixed_template}
    summary_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
