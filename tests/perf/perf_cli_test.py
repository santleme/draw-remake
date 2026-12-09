#!/usr/bin/env python3
"""Smoke the perf report and gate the AGENTS.md frame budget for the synthetic fixture.

These thresholds are deliberately loose (the fixture is 640x480 and CI runners are shared),
but they make the documented contract executable: every stage the pipeline claims to measure
must appear, effective FPS must be derivable from media timestamps, and RSS must be reported.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

PARSER = argparse.ArgumentParser()
PARSER.add_argument('--exe', required=True)

# AGENTS.md section 4, scaled for a 640x480 synthetic fixture on shared CI runners. These are
# smoke-level ceilings (they catch an accidental 10x regression, not a 10% one) because the real
# budget is defined for 1280x720 release builds on the reference machine.
STAGE_BUDGET_MS = {
    'capture': 5.0,
    'paper': 15.0,
    'tracking': 20.0,
    'contact': 10.0,
    'ink': 5.0,
    'render': 25.0,
    'total': 60.0,
}


def run(exe, *args):
    result = subprocess.run([exe, *args], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def main():
    args = PARSER.parse_args()

    report = run(args.exe, '--frames', '30', '--width', '320', '--height', '240')
    assert report['frames_read'] == 30
    assert report['frames_valid'] == 30
    assert report['frames_invalid'] == 0
    assert report['stages']['total']['count'] == 30
    assert report['stages']['paper']['count'] == 30
    assert report['stages']['capture']['count'] == 30
    assert report['stages']['paper']['p95_ns'] > 0
    # The 30 frames span 29 intervals, so their first-to-last timestamp rate is 60 FPS.
    assert abs(report['effective_fps'] - 60.0) < 0.2, report
    assert report['rss_bytes'] is not None and report['rss_bytes'] > 0
    assert report['rss_start_bytes'] is not None
    assert report['contact_evidence'] == 'none'

    with tempfile.TemporaryDirectory(prefix='drawremake-perf-render-') as temporary:
        render_dir = Path(temporary) / 'frames'
        full = run(args.exe, '--frames', '30', '--width', '320', '--height', '240',
                   '--visual-contact', '--render-dir', str(render_dir))
        assert full['stages']['render']['count'] == 30, full
        assert full['stages']['contact']['count'] == 30, full
        assert full['stages']['ink']['count'] == 30, full
        assert full['contact_evidence'] == 'synthetic', full
        assert len(list(render_dir.glob('frame_*.png'))) == 30

    stages = full['stages']
    for name, budget_ms in STAGE_BUDGET_MS.items():
        p95_ns = stages[name]['p95_ns']
        budget_ns = budget_ms * 1_000_000
        assert p95_ns <= budget_ns, f'{name} p95 {p95_ns / 1e6:.2f} ms exceeds {budget_ms:.1f} ms budget'

    # Total must be at least as large as any single stage; it wraps the whole frame.
    assert stages['total']['p95_ns'] >= stages['paper']['p95_ns']
    print('perf_cli_smoke ok', json.dumps({name: round(stages[name]['p95_ns'] / 1e6, 3) for name in stages}))


if __name__ == '__main__':
    main()
