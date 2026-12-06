#!/usr/bin/env python3
"""Train the tip model, select by the validation blocks, export ONNX and a manifest.

Every recording is a clip. `--holdout` names clips that are measured but never trained on: it is the
only honest answer to "does it work on a recording it has not seen".
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as data  # noqa: E402
from model import TipNet  # noqa: E402

DETECTION_SCORE = 0.55  # evaluation operating point for declaring a tip visible


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, sampler, seed):
        self.sampler, self.seed = sampler, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng((self.seed, info.id if info else 0))
        while True:
            image, tip, contact = self.sampler.sample(rng)
            yield (torch.from_numpy(image.transpose(2, 0, 1).copy()), *map(torch.from_numpy, data.encode(tip, contact)))


def loss_function(heat, offset, contact, truth, truth_offset, mask, truth_contact, contact_mask):
    heat = heat.clamp(1e-5, 1 - 1e-5)
    positive = (truth > 0.999).float()
    focal = -(positive * (1 - heat) ** 2 * heat.log()
              + (1 - positive) * (1 - truth) ** 4 * heat ** 2 * (1 - heat).log()).sum()
    count = positive.sum().clamp(min=1)
    loss = focal / count + (mask * (offset - truth_offset).abs()).sum() / count
    contact_count = contact_mask.sum()
    if contact_count > 0:
        c = contact.clamp(1e-5, 1 - 1e-5)
        bce = -(truth_contact * c.log() + (1 - truth_contact) * (1 - c).log())
        loss = loss + (contact_mask * bce).sum() / contact_count
    return loss


@torch.no_grad()
def detect(model, image):
    """Best tip over a half-resolution region: (score, x, y) in region pixels."""
    device = next(model.parameters()).device
    h, w = (image.shape[0] // 8) * 8, (image.shape[1] // 8) * 8
    tensor = torch.from_numpy(image[:h, :w].transpose(2, 0, 1).copy()).float().to(device)[None] / 255
    heat, offset, contact = model(tensor)
    index = int(heat.flatten().argmax())
    y, x = divmod(index, heat.shape[3])
    return (float(heat.flatten()[index]), (x + float(offset[0, 0, y, x])) * data.STRIDE,
            (y + float(offset[0, 1, y, x])) * data.STRIDE, float(contact.flatten()[index]))


@torch.no_grad()
def mine(model, sampler, floor=0.3, radius=8.0):
    """Wrong peaks of the model on its own training frames: a peak above `floor` farther than `radius`
    model pixels from the labelled tip (or anywhere on a tip-free frame) is a hard negative."""
    device = next(model.parameters()).device
    hard = []
    for domain in sampler.domains:
        x0, y0, w, h = (int(v) for v in domain.region)
        for image, tip, contact in [*domain.positives, *((f, None, None) for f in domain.negatives)]:
            crop = image[y0:y0 + h, x0:x0 + w]
            h8, w8 = (crop.shape[0] // 8) * 8, (crop.shape[1] // 8) * 8
            tensor = torch.from_numpy(crop[:h8, :w8].transpose(2, 0, 1).copy()).float().to(device)[None] / 255
            heat = model(tensor)[0][0, 0].cpu().numpy().copy()
            for _ in range(3):
                y, x = np.unravel_index(heat.argmax(), heat.shape)
                if heat[y, x] < floor:
                    break
                peak = np.array([x0 + (x + 0.5) * data.STRIDE, y0 + (y + 0.5) * data.STRIDE])
                if tip is None or np.linalg.norm(peak - tip) > radius:
                    hard.append((image, tip, peak, contact))
                heat[max(0, y - 3):y + 4, max(0, x - 3):x + 4] = 0
    return hard


def crop_of(clip, sequence):
    x0, y0, w, h = (int(v) for v in clip.region)
    return clip.frames[sequence][y0:y0 + h, x0:x0 + w], x0, y0


def score(model, clip, split, transform=None):
    """Tip error in full-resolution pixels on visible frames, plus the scores on hidden ones."""
    errors, scores, hidden, frames = [], [], [], []
    for record in clip.block(split):
        visibility = record.get('visibility')
        if visibility is None:
            continue
        image, x0, y0 = crop_of(clip, record['sequence'])
        if transform is not None:
            image = transform(image)
        value, x, y, contact_probability = detect(model, image)
        frame = {'sequence': record['sequence'], 'visibility': visibility, 'score': round(value, 4),
                 'contact_probability': round(contact_probability, 4)}
        if record.get('contact') in ('touch', 'hover'):
            frame['contact'] = record['contact']
        if visibility == 'visible':
            error = math.dist(((x + x0) / data.SCALE, (y + y0) / data.SCALE), record['tip_image'])
            errors.append(error)
            scores.append(value)
            frame.update(error_px=round(error, 3), x=round((x + x0) / data.SCALE, 2),
                         y=round((y + y0) / data.SCALE, 2))
        else:
            hidden.append(value)
        frames.append(frame)
    return np.array(errors), np.array(scores), np.array(hidden), frames


def summarize(errors, scores, hidden, frames=None):
    out = {'visible': len(errors), 'hidden': len(hidden),
           'scores_hidden': [round(float(v), 3) for v in hidden]}
    if len(errors):
        out.update(median_px=float(np.median(errors)), p90_px=float(np.percentile(errors, 90)),
                   within_15px=int((errors <= 15).sum()),
                   found=int((scores >= DETECTION_SCORE).sum()),
                   within_15px_when_found=int(((errors <= 15) & (scores >= DETECTION_SCORE)).sum()))
    if frames is not None:
        labelled = [f for f in frames if f['visibility'] == 'visible' and f.get('contact') in ('touch', 'hover')]
        if labelled:
            out['contact'] = {
                'tp': sum(f['contact'] == 'touch' and f['contact_probability'] >= 0.5 for f in labelled),
                'fn': sum(f['contact'] == 'touch' and f['contact_probability'] < 0.5 for f in labelled),
                'fp': sum(f['contact'] == 'hover' and f['contact_probability'] >= 0.5 for f in labelled),
                'tn': sum(f['contact'] == 'hover' and f['contact_probability'] < 0.5 for f in labelled),
            }
        out['frames'] = frames
    return out


def false_alarms(model, clip):
    """Scores on frames certified to hold no instrument: any score above the threshold is a ghost tip."""
    values = [detect(model, crop_of(clip, i)[0])[0] for i in clip.negative_eval_sequences]
    if not values:
        return None
    return {'frames': len(values), 'max_score': round(max(values), 3),
            'above_threshold': int(sum(v >= DETECTION_SCORE for v in values))}


def summarize_probe(errors, scores):
    errors, scores = np.array(errors), np.array(scores)
    return {'samples': len(errors), 'within_15px': int((errors <= 15).sum()),
            'median_px': float(np.median(errors)), 'found': int((scores >= DETECTION_SCORE).sum())}


def synthetic_probe(model, clip, count=48, seed=11):
    """Exact-truth check on pen-free backgrounds, with the same synthetic geometry in every exposure."""
    if not clip.negatives('eval'):
        return None
    base = data.synthetic_samples(clip, count, seed, gain=1.0)
    probes = {}
    rng = np.random.default_rng(seed + 1000)
    variants = [('augmented', None), ('gain_0.2', 0.2), ('gain_0.5', 0.5), ('gain_1.0', 1.0), ('gain_1.4', 1.4)]
    for name, gain in variants:
        errors, scores = [], []
        for image, target in base:
            if gain is None:
                image = data.photometric(image, rng)
            elif gain != 1.0:
                image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            value, x, y, _ = detect(model, image)
            errors.append(math.dist((x, y), target) / data.SCALE)
            scores.append(value)
        probes[name] = summarize_probe(errors, scores)
    return probes


def exposure_probe(model, clip, gains=(0.2, 0.5, 1.0, 1.4)):
    """Real annotated tips under controlled gain; isolates exposure from ink/pose variation."""
    out = {}
    for gain in gains:
        def transform(image, gain=gain):
            return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        errors, scores, hidden, _ = score(model, clip, 'test', transform=transform)
        if len(errors):
            out[f'gain_{gain:g}'] = summarize(errors, scores, hidden)
    return out or None


def pooled_validation(model, clips):
    pieces = [score(model, clip, 'val') for clip in clips if not clip.holdout]
    return (np.concatenate([p[0] for p in pieces]) if pieces else np.array([]),
            np.concatenate([p[1] for p in pieces]) if pieces else np.array([]))


def digest(path):
    with open(path, 'rb') as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clip', nargs=2, action='append', required=True, metavar=('VIDEO', 'ANNOTATIONS'))
    parser.add_argument('--holdout', action='append', default=[], metavar='VIDEO_FILENAME',
                        help='measure on this recording but never train on it (repeatable)')
    parser.add_argument('--output', default='models/tipnet.onnx')
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    basenames = [os.path.basename(video) for video, _ in args.clip]
    duplicated = sorted({name for name in basenames if basenames.count(name) > 1})
    if duplicated:
        raise ValueError(f'clips com basename duplicado {duplicated}: identidade de clip ambígua; '
                         'renomeie os arquivos para que holdout e proveniência sejam corretos')
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    clips = [data.Clip(video, annotations, holdout=os.path.basename(video) in args.holdout)
             for video, annotations in args.clip]
    unknown = set(args.holdout) - {c.name for c in clips}
    if unknown:
        raise ValueError(f'--holdout sem clip correspondente: {sorted(unknown)}')
    sampler = data.Sampler(clips)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    num_workers = min(4, os.cpu_count() or 2)
    loader = torch.utils.data.DataLoader(Stream(sampler, args.seed), batch_size=48, num_workers=num_workers,
                                         pin_memory=(device.type == 'cuda'), persistent_workers=(num_workers > 0))
    model = TipNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.iterations)
    best, best_state, step, iterator = None, None, 0, iter(loader)
    while step < args.iterations:
        if step == args.iterations // 2:  # second half: also train on the model's own false peaks
            model.eval()
            sampler.hard = mine(model, sampler)
            print(f'mined {len(sampler.hard)} hard negatives', flush=True)
            del iterator, loader
            loader = torch.utils.data.DataLoader(Stream(sampler, args.seed + 1), batch_size=48, num_workers=num_workers,
                                                 pin_memory=(device.type == 'cuda'),
                                                 persistent_workers=(num_workers > 0))
            iterator = iter(loader)
        step += 1
        images, heat, offset, mask, truth_contact, contact_mask = next(iterator)
        model.train()
        images = images.to(device).float() / 255
        heat, offset, mask = heat.to(device), offset.to(device), mask.to(device)
        truth_contact, contact_mask = truth_contact.to(device), contact_mask.to(device)
        loss = loss_function(*model(images), heat, offset, mask, truth_contact, contact_mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == args.iterations:
            model.eval()
            errors, _ = pooled_validation(model, clips)
            # With no validation frames at all, the last step is the only defensible choice.
            key = ((int((errors <= 15).sum()), -float(np.median(errors)), step) if len(errors) else (0, 0.0, step))
            print(f'step {step} loss {loss.item():.3f} val within15={key[0]}/{len(errors)} '
                  f'median={np.median(errors) if len(errors) else float("nan"):.1f}px', flush=True)
            if best is None or key > best:
                best, best_state = key, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    report = {}
    metrics = {}
    for clip in clips:
        entry = {}
        for split in ('train', 'val', 'test'):
            errors, scores, hidden, frames = score(model, clip, split)
            if len(errors) or len(hidden):
                entry[split] = summarize(errors, scores, hidden, frames)
                metrics[f'{clip.name}:{split}'] = {k: v for k, v in entry[split].items() if k != 'frames'}
        entry['false_alarms'] = false_alarms(model, clip)
        entry['exposure_probe'] = exposure_probe(model, clip)
        entry['synthetic_probe'] = synthetic_probe(model, clip)
        report[clip.name] = {'holdout': clip.holdout,
                             'negative_frames': {'train': len(clip.negative_train_sequences),
                                                 'eval': len(clip.negative_eval_sequences)}, **entry}

    torch.save(model.state_dict(), os.path.splitext(args.output)[0] + '.pt')
    model_cpu = model.to('cpu').eval()
    torch.onnx.export(model_cpu, (torch.zeros(1, 3, 128, 128),), args.output, input_names=['image'],
                      output_names=['heat', 'offset', 'contact'], opset_version=18, dynamo=False,
                      dynamic_axes={'image': {2: 'h', 3: 'w'},
                                    'heat': {2: 'out_h', 3: 'out_w'},
                                    'offset': {2: 'out_h', 3: 'out_w'},
                                    'contact': {2: 'out_h', 3: 'out_w'}})
    manifest = {'model_sha256': digest(args.output), 'seed': args.seed, 'iterations': args.iterations,
                'selected_step': best[2], 'detection_score': DETECTION_SCORE,
                'annotations_sha256': {c.name: digest(a) for c, (_, a) in zip(clips, args.clip)},
                'parameters': sum(p.numel() for p in model.parameters()), 'metrics': metrics,
                'smoke_input_shapes': {'image': [1, 3, 128, 128]}, 'clips': report}
    with open(os.path.splitext(args.output)[0] + '.json', 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=1)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
