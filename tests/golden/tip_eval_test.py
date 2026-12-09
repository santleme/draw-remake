#!/usr/bin/env python3
import argparse
import importlib.util


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluator', required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('tip_eval', args.evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    annotations = [
        {'type': 'meta'},
        {'type': 'frame', 'sequence': 0, 'visibility': 'visible', 'tip_image': [10, 10], 'contact': 'touch',
         'paper_corners': [[0, 0], [10, 0], [10, 10], [0, 10]]},
        {'type': 'frame', 'sequence': 1, 'visibility': 'visible', 'tip_image': [10, 10], 'contact': 'touch'},
        {'type': 'frame', 'sequence': 2, 'visibility': 'absent', 'contact': 'hover'},
        # the writer emits null for a non-finite tip and corner: must not be claimed or crash
        {'type': 'frame', 'sequence': 3, 'visibility': 'visible', 'tip_image': [10, 10],
         'paper_corners': [[0, 0], [10, 0], [10, 10], [0, 10]]},
        {'type': 'frame', 'sequence': 9, 'visibility': 'absent'},
    ]
    replay = [
        {'type': 'paper', 'sequence': 0, 'corners_image': [[3, 4], [10, 0], [10, 10], [0, 10]]},
        {'type': 'pen', 'sequence': 0, 'tip_visible': True, 'tip_image': [13, 14]},
        {'type': 'contact', 'sequence': 0, 'state': 'touch'},
        # coasting: has a position but does not claim visibility
        {'type': 'pen', 'sequence': 1, 'tip_visible': False, 'tip_image': [10, 10]},
        {'type': 'contact', 'sequence': 1, 'state': 'uncertain'},
        {'type': 'pen', 'sequence': 2, 'tip_visible': True, 'tip_image': [500, 500]},
        {'type': 'contact', 'sequence': 2, 'state': 'touch'},
        {'type': 'paper', 'sequence': 3, 'corners_image': [None, [10, 0], [10, 10], [0, 10]]},
        {'type': 'pen', 'sequence': 3, 'tip_visible': True, 'tip_image': None},
    ]
    result = module.evaluate(annotations, replay, 15.0)
    assert result['frames_missing_from_replay'] == 1
    assert result['tip_error_px']['n'] == 1 and result['tip_error_px']['median'] == 5.0
    assert result['tip_visible_frames'] == 3 and result['tip_reported_when_visible'] == 1
    assert result['tip_within_tolerance'] == 1
    assert result['tip_hidden_frames'] == 1 and result['false_visible_when_hidden'] == 1
    assert result['paper_corner_error_px']['max'] == 5.0
    assert result['paper_corner_error_px']['n'] == 7  # seq 0: 4 corners, seq 3: 3 (null corner skipped)
    assert result['contact'] == {'tp': 1, 'fp': 1, 'tn': 0, 'fn': 1}
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
