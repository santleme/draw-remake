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


def replay(output, frames, start, end):
    result = subprocess.run(
        [args.exe, '--synthetic', '--synthetic-ink', '--synthetic-frames', str(frames),
         '--synthetic-contact-start', str(start), '--synthetic-contact-end', str(end), '--output', str(output)],
        text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr


def evaluate(output, start, end):
    return subprocess.run(
        [args.evaluator, '--replay', str(output), '--touch-start', str(start), '--touch-end', str(end)],
        text=True, capture_output=True, check=False)


output = workdir / 'contact-window.jsonl'
start = 3
end = 9
frames = 12
replay(output, frames, start, end)
result = evaluate(output, start, end)
assert result.returncode == 0, (result.stdout, result.stderr)
metrics = json.loads(result.stdout)
assert metrics['frames'] == frames, metrics
assert metrics['f1'] >= 0.70, metrics
assert metrics['hover_false_positive_rate'] <= 0.40, metrics
assert metrics['onset_latency_frames'] is not None and metrics['onset_latency_frames'] <= 3, metrics
assert metrics['f1_is_vacuous'] is False, metrics

# A window with no touch frame measures nothing: F1 must be null, never a perfect score.
empty_output = workdir / 'contact-empty-window.jsonl'
empty_start = 40
empty_end = 60
replay(empty_output, 12, empty_start, empty_end)
empty = evaluate(empty_output, empty_start, empty_end)
assert empty.returncode == 3, (empty.returncode, empty.stdout, empty.stderr)
empty_metrics = json.loads(empty.stdout)
assert empty_metrics['tp'] == 0 and empty_metrics['fn'] == 0, empty_metrics
assert empty_metrics['f1'] is None, empty_metrics
assert empty_metrics['f1_is_vacuous'] is True, empty_metrics
assert 'F1 nao e mensuravel' in empty.stderr, empty.stderr

# A predictor that never fires while the sheet was touched is a real zero, not "undefined".
silent_output = workdir / 'contact-silent.jsonl'
with open(silent_output, 'w', encoding='utf-8') as handle:
    for sequence in range(8):
        handle.write(json.dumps({'type': 'contact', 'sequence': sequence, 'state': 'hover'}) + '\n')
silent = evaluate(silent_output, 2, 6)
assert silent.returncode == 0, silent.stderr
silent_metrics = json.loads(silent.stdout)
assert silent_metrics['recall'] == 0.0, silent_metrics
assert silent_metrics['f1'] == 0.0, silent_metrics
assert silent_metrics['f1_is_vacuous'] is False, silent_metrics

print('contact_eval_golden ok', json.dumps(metrics, sort_keys=True))
