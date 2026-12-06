#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

try:
    import numpy  # real numpy must be imported before load_dataset_module stubs it
except ImportError:
    numpy = None


class FakeClip:
    """The part of Clip that Sampler reads: records, frames, negatives and region."""

    def __init__(self, records):
        self.holdout = False
        self.records = records
        self.frames = {r['sequence']: f"frame-{r['sequence']}" for r in records}
        self.region = (0, 0, 128, 128)
        self.negative_train_sequences = []
        self.negative_eval_sequences = []

    def block(self, name):
        return self.records if name == 'train' else []

    def negatives(self, purpose='train'):
        return ['empty-frame']


def tip_records(contact, count, first_sequence):
    records = []
    for i in range(count):
        record = {'sequence': first_sequence + i, 'visibility': 'visible', 'tip_image': [10.0, 20.0]}
        if contact is not None:
            record['contact'] = contact
        records.append(record)
    return records


def check_sampler_balance(dataset):
    import numpy as np

    def shares(sampler, draws=20000):
        rng = np.random.default_rng(0)
        counts = {'touch': 0, 'hover': 0, None: 0}
        for _ in range(draws):
            _, _, contact = sampler._positive(rng)
            counts[contact] += 1
        return {contact: count / draws for contact, count in counts.items()}

    # Mixed labels, with groups larger than two samples (the old unpack bug crashed on these).
    sampler = dataset.Sampler([
        FakeClip(tip_records('touch', 2, 0) + tip_records('hover', 1, 10) + tip_records(None, 5, 20)),
        FakeClip(tip_records('touch', 3, 40) + tip_records('hover', 4, 50) + tip_records(None, 1, 60)),
    ])
    result = shares(sampler)
    assert abs(result[None] - dataset.UNLABELLED_SHARE) < 0.015, result
    labelled = result['touch'] + result['hover']
    assert abs(result['touch'] / labelled - 0.5) < 0.03, result

    # Only unlabelled tips: every draw is unlabelled, no error.
    only_none = dataset.Sampler([FakeClip(tip_records(None, 3, 0))])
    rng = np.random.default_rng(1)
    assert all(only_none._positive(rng)[2] is None for _ in range(200))

    # No unlabelled tips: no draw is unlabelled.
    no_none = dataset.Sampler([FakeClip(tip_records('touch', 2, 0) + tip_records('hover', 2, 10))])
    assert all(no_none._positive(rng)[2] in ('touch', 'hover') for _ in range(200))


def load_dataset_module(path):
    sys.modules.setdefault('cv2', types.ModuleType('cv2'))
    sys.modules.setdefault('numpy', types.ModuleType('numpy'))
    spec = importlib.util.spec_from_file_location('train_dataset', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_annotations(path, video_hash, sequences=(3, 7)):
    meta = {'type': 'meta'}
    if video_hash is not None:
        meta['video_sha256'] = video_hash
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(meta) + '\n')
        for sequence in sequences:
            handle.write(json.dumps({'type': 'frame', 'sequence': sequence, 'visibility': 'visible',
                                     'tip_image': [10.0, 20.0]}) + '\n')


def expect_value_error(fn, needle):
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), str(exc)
        return
    raise AssertionError(f'esperava ValueError contendo {needle!r}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args()
    dataset = load_dataset_module(args.dataset)

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        video_a = root / 'a.mp4'
        video_b = root / 'b.mp4'
        annotations = root / 'annotations.jsonl'
        video_a.write_bytes(b'video-a')
        video_b.write_bytes(b'video-b')

        write_annotations(annotations, sha256(b'video-a'))
        records = dataset.load_annotations(annotations, video_path=video_a)
        assert [record['sequence'] for record in records] == [3, 7]
        assert all(record['type'] == 'frame' for record in records)

        try:
            dataset.load_annotations(annotations)
        except TypeError:
            pass
        else:
            raise AssertionError('load_annotations não pode aceitar treino sem video_path')

        expect_value_error(lambda: dataset.load_annotations(annotations, video_path=video_b),
                           'video_sha256 mismatch')

        write_annotations(annotations, None)
        expect_value_error(lambda: dataset.load_annotations(annotations, video_path=video_a),
                           'video_sha256')

    # Negative ranges are split contiguously: first half train, second half eval.
    train, eval_ = dataset.partition_negative_sequences([(105, 135)])
    assert train == list(range(105, 120)), train
    assert eval_ == list(range(120, 136)), eval_
    assert not set(train) & set(eval_)

    # A single-frame range is entirely reserved for evaluation.
    train, eval_ = dataset.partition_negative_sequences([(150, 150)])
    assert train == []
    assert eval_ == [150]

    # Frames inside protected (val/test) ranges are forced into evaluation even in the train half.
    train, eval_ = dataset.partition_negative_sequences([(100, 109)], protected=[(104, 106)])
    assert train == [100, 101, 102, 103], train
    assert eval_ == [104, 105, 106, 107, 108, 109], eval_

    # Independent ranges partition independently.
    train, eval_ = dataset.partition_negative_sequences([(0, 3), (10, 11)])
    assert train == [0, 1, 10], train
    assert eval_ == [2, 3, 11], eval_

    # Overlapping ranges: evaluation membership wins globally, the sets stay disjoint.
    train, eval_ = dataset.partition_negative_sequences([(0, 9), (5, 14)])
    assert train == [0, 1, 2, 3, 4], train
    assert eval_ == list(range(5, 15)), eval_
    assert not set(train) & set(eval_)

    if numpy is None:
        print('skip: numpy ausente; Sampler não foi testado')
    else:
        check_sampler_balance(dataset)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
