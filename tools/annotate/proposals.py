"""Model proposals for annotate.py: a starting point for a human, never a label by itself.

Same preprocessing as tools/train/dataset.py (sheet region, half resolution, INTER_AREA).
Returns full-resolution tip coordinates, the tip score and the contact probability.
"""
import cv2
import numpy as np

SCALE, STRIDE, SCORE = 0.5, 4, 0.55


class Proposer:
    def __init__(self, model_path, region):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.region = [int(v) for v in region] if region else None

    def __call__(self, frame):
        x0, y0 = (self.region[0], self.region[1]) if self.region else (0, 0)
        crop = frame[y0:y0 + self.region[3], x0:x0 + self.region[2]] if self.region else frame
        small = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        h, w = (small.shape[0] // 8) * 8, (small.shape[1] // 8) * 8
        tensor = (small[:h, :w].transpose(2, 0, 1)[None].astype(np.float32)) / 255
        heat, offset, contact = self.session.run(None, {'image': np.ascontiguousarray(tensor)})
        index = int(heat.reshape(-1).argmax())
        y, x = divmod(index, heat.shape[3])
        tip_x = (x + float(offset[0, 0, y, x])) * STRIDE / SCALE + x0
        tip_y = (y + float(offset[0, 1, y, x])) * STRIDE / SCALE + y0
        return {'score': float(heat.reshape(-1)[index]), 'tip': [round(tip_x, 1), round(tip_y, 1)],
                'contact': float(contact.reshape(-1)[index])}
