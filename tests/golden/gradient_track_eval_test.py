#!/usr/bin/env python3
import argparse
import importlib.util


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluator', required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('gradient_track_eval', args.evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    annotations = [
        {'type': 'frame', 'sequence': 0, 'visibility': 'visible', 'tip_image': [10, 10], 'contact': 'hover'},
        {'type': 'frame', 'sequence': 1, 'visibility': 'visible', 'tip_image': [11, 10], 'contact': 'hover'},
        {'type': 'frame', 'sequence': 2, 'visibility': 'occluded'},
        {'type': 'frame', 'sequence': 4, 'visibility': 'visible', 'tip_image': [14, 10], 'contact': 'touch'},
    ]
    seeds = [annotations[0]]
    tracks = [
        {'type': 'gradient_pen', 'seed': 0, 'sequence': 0, 'status': 'tracking', 'tip_visible': True,
         'tip_image': [10, 10], 'confidence': 1.0},
        {'type': 'gradient_pen', 'seed': 0, 'sequence': 1, 'status': 'tracking', 'tip_visible': True,
         'tip_image': [12, 10], 'confidence': 0.9},
        {'type': 'gradient_pen', 'seed': 0, 'sequence': 2, 'status': 'tracking', 'tip_visible': True,
         'tip_image': [12, 10], 'confidence': 0.9},
        {'type': 'gradient_pen', 'seed': 0, 'sequence': 4, 'status': 'tracking', 'tip_visible': True,
         'tip_image': [20, 10], 'confidence': 0.8},
        {'type': 'gradient_seed_summary', 'seed': 0, 'frames_tracked': 4, 'first_loss': None,
         'update_mean_ns': 1000.0, 'update_p95_ns': 2000.0},
    ]
    result = module.evaluate_tracks(annotations, tracks, seeds, 8)
    assert result['runs'] == 1
    assert result['targets'] == 2
    assert result['predicted'] == 2
    assert result['coverage'] == 1.0
    assert result['within15'] == 2
    assert result['hidden_targets'] == 1
    assert result['hidden_false_visible'] == 1
    assert result['hidden_false_visible_rate'] == 1.0
    assert result['error_px']['n'] == 2
    assert result['survival_rate_at_least_n_frames']['4'] == 1.0
    assert result['update_time_ns']['max_seed_p95'] == 2000.0
    print('gradient_track_eval_golden ok')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
