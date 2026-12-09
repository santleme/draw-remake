#!/usr/bin/env python3
"""Unit tests for contact_eval.binary_metrics: an undefined ratio is None, never a perfect score."""
import argparse
import importlib.util
import math


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('contact_eval', args.module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    binary_metrics = module.binary_metrics

    # tp + fp == 0: nothing predicted as touch, so precision is undefined
    m = binary_metrics([(False, False), (True, False)])
    assert m['tp'] == 0 and m['fp'] == 0, m
    assert m['precision'] is None, m
    assert m['recall'] == 0.0, m
    assert m['f1'] is None, m
    assert m['hover_false_positive_rate'] == 0.0, m

    # tp + fn == 0: no touch frames in the truth, so recall is undefined
    m = binary_metrics([(False, False), (False, True)])
    assert m['recall'] is None, m
    assert m['precision'] == 0.0, m
    assert m['f1'] is None, m
    assert m['hover_false_positive_rate'] == 0.5, m

    # fp + tn == 0: no hover frames, so the false positive rate is undefined, not 0.0
    m = binary_metrics([(True, True), (True, False)])
    assert m['hover_false_positive_rate'] is None, m
    assert m['precision'] == 1.0 and m['recall'] == 0.5, m
    assert math.isclose(m['f1'], 2 / 3), m

    # precision and recall both defined and both 0: f1 is 0.0
    m = binary_metrics([(True, False), (False, True)])
    assert m['precision'] == 0.0 and m['recall'] == 0.0, m
    assert m['f1'] == 0.0, m

    # normal case with known values: tp=2 tn=2 fp=1 fn=1
    labels = [(True, True), (True, True), (True, False), (False, True), (False, False), (False, False)]
    m = binary_metrics(labels)
    assert (m['tp'], m['tn'], m['fp'], m['fn']) == (2, 2, 1, 1), m
    assert math.isclose(m['precision'], 2 / 3), m
    assert math.isclose(m['recall'], 2 / 3), m
    assert math.isclose(m['f1'], 2 / 3), m
    assert math.isclose(m['accuracy'], 4 / 6), m
    assert math.isclose(m['hover_false_positive_rate'], 1 / 3), m
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
