#!/usr/bin/env python3
"""Interactive frame-level annotation of pen tip, visibility, contact and paper corners.

Keys: click = tip | c = next 4 clicks are paper corners (TL TR BR BL)
      t = touch | h = hover | o = occluded | a = absent | x = clear frame
      y = accept the model's proposed tip (--propose) | u = jump to next frame without a contact label
      n / p = next / previous sample | q = save and quit
t / h / o / a / y advance to the next frame, so contact can be labelled in one keystroke per frame.
Every frame a person touches gets "human": true; frames that were only proposed carry no such mark
and never count as reviewed. Existing annotations are loaded so they can be reviewed and corrected.
"""
import argparse
import hashlib
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(path):
    meta, frames = {'type': 'meta'}, {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    if record['type'] == 'meta':
                        meta = record
                    else:
                        frames[record['sequence']] = record
    return meta, frames


def save(path, meta, frames):
    labelled = [f for f in frames.values() if len(f) > 2]
    meta['reviewed_by_human'] = bool(labelled) and all(f.get('human') for f in labelled)
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(meta) + '\n')
        for sequence in sorted(frames):
            if len(frames[sequence]) > 2:
                handle.write(json.dumps(frames[sequence]) + '\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--video', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--every', type=int, default=45, help='sample one frame every N (plus annotated ones)')
    parser.add_argument('--scale', type=float, default=0.75, help='display scale')
    parser.add_argument('--propose', help='ONNX tip model: show its tip/contact guess on unlabelled frames')
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        parser.error('não foi possível abrir o vídeo')
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    with open(args.video, 'rb') as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    meta, frames = load(args.output)
    if meta.get('video_sha256', digest) != digest:
        parser.error('as anotações pertencem a outro vídeo (sha256 diferente)')
    meta['video_sha256'] = digest
    samples = sorted(set(range(0, total, max(1, args.every))) | set(frames))
    wanted = set(samples)
    images, index = {}, 0
    while True:  # sequential decode: seeking is not frame-accurate on every container
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            images[index] = image
        index += 1
    samples = [s for s in samples if s in images]

    proposer = None
    if args.propose:
        from proposals import Proposer
        proposer = Proposer(args.propose, meta.get('region'))
    proposals = {}
    state = {'position': 0, 'corners': None}

    def advance(step=1):
        state.update(position=(state['position'] + step) % len(samples), corners=None)

    def proposal(sequence):
        if proposer and sequence not in proposals:
            proposals[sequence] = proposer(images[sequence])
        return proposals.get(sequence)

    def record():
        sequence = samples[state['position']]
        return frames.setdefault(sequence, {'type': 'frame', 'sequence': sequence})

    def click(event, x, y, _flags, _data):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        point = [round(x / args.scale, 1), round(y / args.scale, 1)]
        if state['corners'] is None:
            record().update(visibility='visible', tip_image=point)
        else:
            state['corners'].append(point)
            if len(state['corners']) == 4:
                record()['paper_corners'] = state['corners']
                state['corners'] = None
        record()['human'] = True

    cv2.namedWindow('annotate')
    cv2.setMouseCallback('annotate', click)
    while True:
        current = record()
        view = images[current['sequence']].copy()
        if 'tip_image' in current:
            cv2.drawMarker(view, tuple(map(int, current['tip_image'])), (0, 0, 255), cv2.MARKER_CROSS, 24, 1)
        for corner in current.get('paper_corners', []) + (state['corners'] or []):
            cv2.circle(view, tuple(map(int, corner)), 6, (0, 255, 0), 2)
        guess = proposal(current['sequence'])
        if guess and not current.get('human'):
            cv2.drawMarker(view, tuple(map(int, guess['tip'])), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 24, 1)
            cv2.putText(view, f"proposta: ponta {guess['score']:.2f} contato {guess['contact']:.2f} (y aceita)",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        done = [f for f in frames.values() if f.get('human') and f.get('visibility') == 'visible']
        label = (f"#{current['sequence']} vis={current.get('visibility')} contact={current.get('contact')}"
                 f" human={bool(current.get('human'))} | touch={sum(f.get('contact') == 'touch' for f in done)}"
                 f" hover={sum(f.get('contact') == 'hover' for f in done)}")
        cv2.putText(view, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow('annotate', cv2.resize(view, None, fx=args.scale, fy=args.scale))
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        if key in (ord('n'), ord('p')):
            advance(1 if key == ord('n') else -1)
        elif key in (ord('t'), ord('h')):
            current.update(contact='touch' if key == ord('t') else 'hover', human=True)
            advance()
        elif key in (ord('o'), ord('a')):
            current['visibility'] = 'occluded' if key == ord('o') else 'absent'
            current.pop('tip_image', None)
            current['human'] = True
            advance()
        elif key == ord('y') and guess:
            current.update(visibility='visible', tip_image=guess['tip'], human=True)
            advance()
        elif key == ord('u'):
            for _ in samples:
                advance()
                if 'contact' not in frames.get(samples[state['position']], {}):
                    break
        elif key == ord('c'):
            state['corners'] = []
        elif key == ord('x'):
            frames.pop(current['sequence'], None)
    save(args.output, meta, frames)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
