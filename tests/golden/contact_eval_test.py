#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--exe', required=True)
parser.add_argument('--evaluator', required=True)
parser.add_argument('--workdir', required=True)
args = parser.parse_args()

workdir = Path(args.workdir)
workdir.mkdir(parents=True, exist_ok=True)
output = workdir / 'contact-window.jsonl'
start = 3
end = 9
frames = 12
result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-ink', '--synthetic-frames', str(frames),
     '--synthetic-contact-start', str(start), '--synthetic-contact-end', str(end), '--output', str(output)],
    text=True, capture_output=True, check=False)
assert result.returncode == 0, result.stderr
result = subprocess.run(
    [args.evaluator, '--replay', str(output), '--touch-start', str(start), '--touch-end', str(end)],
    text=True, capture_output=True, check=False)
assert result.returncode == 0, result.stderr
metrics = json.loads(result.stdout)
assert metrics['frames'] == frames, metrics
assert metrics['f1'] is not None, f'f1 indefinido (precision/recall sem dados): {metrics}'
assert metrics['f1'] >= 0.70, metrics
assert metrics['hover_false_positive_rate'] is not None, f'sem frames hover no replay: {metrics}'
assert metrics['hover_false_positive_rate'] <= 0.40, metrics
assert metrics['onset_latency_frames'] is not None and metrics['onset_latency_frames'] <= 3, metrics
print('contact_eval_golden ok', json.dumps(metrics, sort_keys=True))
