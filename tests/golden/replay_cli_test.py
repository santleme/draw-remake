#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path


def reject_constant(name):
    # json.loads accepts NaN/Infinity by default; the replay must never emit them.
    raise ValueError(f'constante JSON não-finita no replay: {name}')


def strict_loads(line):
    return json.loads(line, parse_constant=reject_constant)


parser = argparse.ArgumentParser()
parser.add_argument('--exe', required=True)
parser.add_argument('--workdir', required=True)
args = parser.parse_args()

workdir = Path(args.workdir)
workdir.mkdir(parents=True, exist_ok=True)
output = workdir / 'replay.jsonl'
if output.exists():
    output.unlink()

result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-frames', '6', '--output', str(output)],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
lines = output.read_text().splitlines()
assert len(lines) == 6, f'esperava 6 linhas JSONL, obteve {len(lines)}'
records = [strict_loads(line) for line in lines]
assert all(record['type'] == 'paper' for record in records)
assert [record['sequence'] for record in records] == list(range(6))
assert records[0]['status'] == 'detecting'
assert records[1]['status'] == 'detecting'
assert all(record['status'] == 'locked' for record in records[2:])
assert all(len(record['corners_image']) == 4 for record in records)
assert all(0.0 <= record['confidence'] <= 1.0 for record in records)

pen_output = workdir / 'replay-pen.jsonl'
if pen_output.exists():
    pen_output.unlink()
result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-pen', '--synthetic-frames', '6', '--output', str(pen_output)],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
pen_lines = pen_output.read_text().splitlines()
assert len(pen_lines) == 12, f'esperava 12 linhas com caneta, obteve {len(pen_lines)}'
pen_records = [strict_loads(line) for line in pen_lines if strict_loads(line)['type'] == 'pen']
assert len(pen_records) == 6
assert pen_records[0]['status'] == 'acquiring'
assert all(record['status'] == 'tracking' for record in pen_records[1:])
assert all(record['tip_visible'] for record in pen_records)
assert all(record['tip_normalized'] is not None for record in pen_records)

ink_output = workdir / 'replay-ink.jsonl'
if ink_output.exists():
    ink_output.unlink()
result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-ink', '--synthetic-frames', '8', '--output', str(ink_output)],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
ink_records = [strict_loads(line) for line in ink_output.read_text().splitlines()]
assert len(ink_records) >= 24, f'esperava ao menos paper+pen+contact por frame, obteve {len(ink_records)}'
contact_records = [record for record in ink_records if record['type'] == 'contact']
assert len(contact_records) == 8
assert any(record['state'] == 'touch' and record['touch_committed'] for record in contact_records)
assert any(record['type'] == 'ink' and record['event'] == 'point_committed' for record in ink_records)
assert 'ink_points=' in result.stderr

render_dir = workdir / 'rendered'
result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-ink', '--synthetic-frames', '6', '--output', str(workdir / 'render.jsonl'),
     '--render-debug', str(render_dir)],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
rendered_frames = sorted(render_dir.glob('frame_*.png'))
assert len(rendered_frames) == 6, f'esperava 6 frames renderizados, obteve {len(rendered_frames)}'
assert all(path.stat().st_size > 1000 for path in rendered_frames)
commit_dir = workdir / 'commits'
commit_output = workdir / 'commits.jsonl'
result = subprocess.run(
    [args.exe, '--synthetic', '--synthetic-ink', '--synthetic-frames', '400', '--synthetic-contact-end', '150',
     '--stroke-commits', str(commit_dir), '--output', str(commit_output)],
    text=True,
    capture_output=True,
    check=False,
)
assert result.returncode == 0, result.stderr
commits = [strict_loads(line) for line in commit_output.read_text().splitlines() if '"stroke_commit"' in line]
assert len(commits) == 1, f'um bloco de traços deve fechar exatamente 1 commit, obteve {len(commits)}'
x1, y1, x2, y2 = commits[0]['bbox_normalized']
assert 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0
assert Path(commits[0]['crop']).stat().st_size > 50
print('replay_cli_golden ok')
