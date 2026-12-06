"""Training samples for the writing-tip model.

Three sources, sampled evenly across recordings: heavily augmented crops around annotated real
tips, synthetic writing instruments drawn over real pen-free backgrounds, and pure backgrounds.
Nothing here is specific to one recording: splits, sheet region and certified pen-free frames come
from each annotation file's meta record. The model is never told what kind of instrument it sees.
"""
import hashlib
import json
import math
import os
from collections import namedtuple

import cv2
import numpy as np

SCALE = 0.5          # model works on half-resolution frames
CROP = 128           # training crop, model pixels
STRIDE = 4
UNLABELLED_SHARE = 0.10  # fraction of positive draws given to visible tips without a contact label


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_clip_annotations(path, video_path):
    """(meta, frame records); refuses labels that do not belong to this exact video."""
    meta, records = {}, []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get('type') == 'meta':
                meta = record
            elif record.get('type') == 'frame':
                records.append(record)
    expected = meta.get('video_sha256')
    if expected is None:
        raise ValueError(f'{path} does not record video_sha256')
    actual = sha256_file(video_path)
    if actual != expected:
        raise ValueError(f'video_sha256 mismatch for {video_path}: expected {expected}, got {actual}')
    return meta, records


def load_annotations(path, video_path):
    return load_clip_annotations(path, video_path)[1]


def in_ranges(sequence, ranges):
    return any(a <= sequence <= b for a, b in ranges)


def partition_negative_sequences(ranges, protected=()):
    """Certified pen-free frames serve two incompatible roles: training backgrounds and
    false-alarm evaluation. Split every range contiguously — first half trains, second
    half evaluates — and force anything inside a protected (val/test) range into
    evaluation, so evaluation never measures a frame the model trained on. A single-frame
    range is entirely reserved for evaluation. Frames inside one range are near-duplicates,
    so this is the minimum honesty bar; disjoint ranges across the session are better."""
    train, eval_ = set(), set()
    for a, b in ranges:
        sequences = list(range(a, b + 1))
        half = len(sequences) // 2
        for index, sequence in enumerate(sequences):
            if index >= half or in_ranges(sequence, protected):
                eval_.add(sequence)
            else:
                train.add(sequence)
    train -= eval_  # overlapping ranges: a frame in the eval half of any range is never trained on
    return sorted(train), sorted(eval_)


def load_frames(video, wanted):
    capture = cv2.VideoCapture(video)
    frames, index = {}, 0
    while True:
        ok, image = capture.read()
        if not ok:
            return frames
        if index in wanted:
            frames[index] = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        index += 1


class Clip:
    """One recording: the half-resolution frames it needs plus the meta that describes them."""

    def __init__(self, video, annotations, holdout=False):
        meta, self.records = load_clip_annotations(annotations, video)
        self.name, self.holdout = os.path.basename(video), holdout
        self.splits = {k: [tuple(r) for r in v] for k, v in meta.get('splits', {}).items()}
        self.negative_ranges = [tuple(r) for r in meta.get('negative_ranges', [])]
        wanted = {r['sequence'] for r in self.records}
        for a, b in self.negative_ranges:
            wanted.update(range(a, b + 1))
        self.frames = load_frames(video, wanted)
        # Sheet area in model pixels where tips may appear; the whole frame when not declared.
        height, width = next(iter(self.frames.values())).shape[:2]
        region = meta.get('region')
        self.region = tuple(v * SCALE for v in region) if region else (0, 0, width, height)
        protected = [r for name in ('val', 'test') for r in self.splits.get(name, [])]
        train_neg, eval_neg = partition_negative_sequences(self.negative_ranges, protected)
        if holdout:  # a held-out clip never trains: every certified negative is evaluation-only
            eval_neg = sorted(set(train_neg) | set(eval_neg))
            train_neg = []
        self.negative_train_sequences = train_neg
        self.negative_eval_sequences = eval_neg

    def block(self, name):
        """Labelled records of a split. A held-out clip is never trained on: all of it is 'test'."""
        if self.holdout:
            return self.records if name == 'test' else []
        if not self.splits:
            return self.records if name == 'train' else []
        return [r for r in self.records if in_ranges(r['sequence'], self.splits.get(name, []))]

    def negatives(self, purpose='train'):
        """Frames certified to contain no instrument, partitioned by purpose: 'train' frames may be
        trained on, 'eval' frames are reserved for false-alarm and synthetic-probe evaluation."""
        sequences = self.negative_train_sequences if purpose == 'train' else self.negative_eval_sequences
        return [self.frames[i] for i in sequences]


Domain = namedtuple('Domain', 'positives negatives region')  # one recording as the sampler sees it


def warp_matrix(center, target, angle, scale, flip):
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    matrix = np.array([[c * flip, -s, 0.0], [s * flip, c, 0.0]])
    matrix[:, 2] = np.asarray(target) - matrix[:, :2] @ np.asarray(center)
    return matrix


def warp(image, center, target, angle, scale, flip):
    """Crop where source point `center` lands on `target` after rotation/scale/flip."""
    matrix = warp_matrix(center, target, angle, scale, flip)
    return cv2.warpAffine(image, matrix, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def draw_instrument(image, tip, rng):
    """Render a synthetic writing instrument at `tip` over a real background."""
    layer = image.copy()
    angle = rng.uniform(0, 2 * math.pi)
    axis = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-axis[1], axis[0]])
    half = rng.uniform(3.0, 9.0)
    cone = rng.uniform(8.0, 24.0)
    length = rng.uniform(60.0, 220.0)
    body = rng.integers(0, 256, 3).tolist()
    point = [int(v) for v in rng.integers(20, 200, 3)]
    wood = [int(v) for v in np.clip(np.array([110, 170, 210]) + rng.integers(-60, 40, 3), 0, 255)]
    tip = np.asarray(tip, float)
    base = tip + axis * cone
    end = tip + axis * length

    def poly(points, color):
        cv2.fillConvexPoly(layer, np.round(np.array(points) * 16).astype(np.int32), color, cv2.LINE_AA, 4)

    poly([base + side * half, end + side * half, end - side * half, base - side * half], body)
    poly([tip, base + side * half, base - side * half], wood if rng.random() < 0.5 else point)
    poly([tip, tip + axis * cone * 0.3 + side * half * 0.3, tip + axis * cone * 0.3 - side * half * 0.3], point)
    if rng.random() < 0.5:  # highlight stripe
        poly([base, end, end + side * half * 0.4, base + side * half * 0.4], [230, 230, 230])
    if rng.random() < 0.5:  # cast shadow
        shift = rng.uniform(-14, 14, 2)
        shadow = np.zeros(image.shape[:2], np.float32)
        cv2.line(shadow, tuple(map(int, tip + shift)), tuple(map(int, end + shift)), 1.0, int(half * 2))
        shadow = cv2.GaussianBlur(shadow, (0, 0), 2.0)[..., None]
        image = (image * (1.0 - 0.3 * shadow)).astype(np.uint8)
        layer = (layer * (1.0 - 0.3 * shadow)).astype(np.uint8)
    alpha = rng.uniform(0.55, 1.0)
    out = cv2.addWeighted(layer, alpha, image, 1.0 - alpha, 0.0)
    for _ in range(rng.integers(0, 3)):  # fingers gripping the body, never over the tip
        where = tip + axis * rng.uniform(cone + 14, cone + 50) + side * rng.uniform(-10, 10)
        skin = [int(v) for v in np.clip(np.array([135, 150, 195]) + rng.integers(-40, 30, 3), 0, 255)]
        cv2.ellipse(out, tuple(map(int, where)), (int(rng.uniform(10, 28)), int(rng.uniform(7, 14))),
                    rng.uniform(0, 180), 0, 360, skin, -1, cv2.LINE_AA)
    return out


def photometric(image, rng):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.6, 1.5)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    image = (image / 255.0) ** rng.uniform(0.6, 1.8)                    # exposure curve
    image = image * math.exp(rng.uniform(math.log(0.2), math.log(1.4))) * rng.uniform(0.85, 1.15, 3)
    image = (image + rng.uniform(-0.1, 0.1)) * 255.0                    # gain, colour cast, offset
    if rng.random() < 0.3:  # auto-exposure lifting a dark scene lifts the sensor noise with it
        image = image + rng.normal(0, rng.uniform(1, 4), image.shape)
        image = image * (255.0 / max(float(np.percentile(image, 99)), 1.0))
    if rng.random() < 0.4:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.2:
        size = int(rng.integers(3, 8))
        kernel = np.zeros((size, size), np.float32)
        kernel[size // 2] = 1.0 / size
        rotation = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rotation, (size, size))
        image = cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))
    image = image + rng.normal(0, rng.uniform(0, 10), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def background(domain, rng):
    """Random view of a pen-free area: a certified pen-free frame, or a real frame away from its tip."""
    positives, negatives, (x0, y0, width, height) = domain
    if negatives and (not positives or rng.random() < 0.5):
        image, tip = negatives[rng.integers(len(negatives))], None
    else:
        image, tip, _ = positives[rng.integers(len(positives))]
    while True:
        center = np.array([x0 + rng.uniform(0, width), y0 + rng.uniform(0, height)])
        if tip is None or np.linalg.norm(center - tip) > 140:
            break
    return warp(image, center, (CROP / 2, CROP / 2), rng.uniform(-math.pi, math.pi), rng.uniform(0.6, 1.5),
                rng.choice([-1, 1]))


def _pick(groups, rng):
    """Uniform recording, then uniform example inside it. Each group is a list of positives."""
    group = groups[rng.integers(len(groups))]
    return group[rng.integers(len(group))]


class Sampler:
    def __init__(self, clips):
        self.domains = []
        for clip in clips:
            if clip.holdout:
                continue
            train = clip.block('train')
            positives = [(clip.frames[r['sequence']], np.array(r['tip_image']) * SCALE, r.get('contact'))
                         for r in train if r.get('visibility') == 'visible']
            covered = set(clip.negative_train_sequences) | set(clip.negative_eval_sequences)
            negatives = clip.negatives('train') + [clip.frames[r['sequence']] for r in train
                                                   if r.get('visibility') == 'absent'
                                                   and r['sequence'] not in covered]
            if positives or negatives:
                self.domains.append(Domain(positives, negatives, clip.region))
        self.labelled = [d for d in self.domains if d.positives]
        self.positive_groups = {}  # 'touch'/'hover' -> one non-empty list of positives per recording
        for contact in ('touch', 'hover'):
            groups = [[p for p in domain.positives if p[2] == contact] for domain in self.labelled]
            self.positive_groups[contact] = [group for group in groups if group]
        self.positive_groups = {contact: groups for contact, groups in self.positive_groups.items() if groups}
        unlabelled = [[p for p in domain.positives if p[2] is None] for domain in self.labelled]
        self.unlabelled_positives = [group for group in unlabelled if group]
        self.hard = []  # (image, true tip or None, wrong peak, contact): mined by the model's own mistakes
        if not self.labelled or not any(d.negatives for d in self.domains):
            raise ValueError('faltam amostras de treino')

    def _background(self, rng):
        usable = [d for d in self.domains if d.negatives or d.positives]
        return background(usable[rng.integers(len(usable))], rng)

    def _positive(self, rng):
        """Balance contact labels globally, then choose among clips with that label.

        Missing labels in one clip must not make that contact state less likely. Unlabelled
        tips take a fixed share: they keep teaching tip location without using the contact budget.
        """
        if self.unlabelled_positives and (not self.positive_groups or rng.random() < UNLABELLED_SHARE):
            return _pick(self.unlabelled_positives, rng)
        contacts = tuple(self.positive_groups)
        contact = contacts[rng.integers(len(contacts))]
        return _pick(self.positive_groups[contact], rng)

    def sample(self, rng):
        kind = rng.random()
        target = rng.uniform(16, CROP - 16, 2)
        tip, contact = None, None
        if self.hard and kind < 0.25:  # a crop around a place where the model wrongly saw a tip
            image, true_tip, peak, raw_contact = self.hard[rng.integers(len(self.hard))]
            matrix = warp_matrix(peak, target, rng.uniform(-math.pi, math.pi), rng.uniform(0.6, 1.5),
                                 rng.choice([-1, 1]))
            image = cv2.warpAffine(image, matrix, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            if true_tip is not None:
                moved = matrix[:, :2] @ true_tip + matrix[:, 2]
                if np.all(moved > 8) and np.all(moved < CROP - 8):
                    tip, contact = moved, {'touch': 1.0, 'hover': 0.0}.get(raw_contact)
            return photometric(image, rng), tip, contact
        if kind < 0.55:
            image, center, raw_contact = self._positive(rng)
            image = warp(image, center, target, rng.uniform(-math.pi, math.pi), rng.uniform(0.5, 1.6),
                         rng.choice([-1, 1]))
            tip = target
            contact = {'touch': 1.0, 'hover': 0.0}.get(raw_contact)
        elif kind < 0.8:
            image, tip = draw_instrument(self._background(rng), target, rng), target
        else:
            image = self._background(rng)
        return photometric(image, rng), tip, contact


def synthetic_samples(clip, count, seed, gain=None):
    """Exact-truth probes: synthetic instruments over one recording's certified pen-free frames."""
    domain = Domain([], clip.negatives('eval'), clip.region)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        target = rng.uniform(16, CROP - 16, 2)
        image = draw_instrument(background(domain, rng), target, rng)
        if gain is None:
            image = photometric(image, rng)
        else:
            image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        out.append((image, target))
    return out


def encode(tip, contact=None):
    size = CROP // STRIDE
    heat = np.zeros((1, size, size), np.float32)
    offset = np.zeros((2, size, size), np.float32)
    mask = np.zeros((1, size, size), np.float32)
    contact_target = np.zeros((1, size, size), np.float32)
    contact_mask = np.zeros((1, size, size), np.float32)
    if tip is not None:
        position = np.asarray(tip) / STRIDE
        cell = np.clip(position.astype(int), 0, size - 1)
        yy, xx = np.mgrid[0:size, 0:size]
        heat[0] = np.exp(-((xx - cell[0]) ** 2 + (yy - cell[1]) ** 2) / (2 * 1.0 ** 2))
        offset[:, cell[1], cell[0]] = position - cell
        mask[0, cell[1], cell[0]] = 1
        if contact is not None:
            contact_target[0, cell[1], cell[0]] = float(contact)
            contact_mask[0, cell[1], cell[0]] = 1
    return heat, offset, mask, contact_target, contact_mask
