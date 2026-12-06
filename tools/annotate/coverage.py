#!/usr/bin/env python3
"""Per-clip label coverage: what the model can actually learn from, and who labelled it.

A frame is human-reviewed only if it carries "human": true (set by annotate.py when a person
touched it). Everything else is agent/model output and is reported separately.
Exit status 1 when any clip lacks the minimum touch/hover examples (--min-contact).
"""
import argparse
import collections
import json
import sys


def clip_report(path):
    meta, frames = {}, []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record['type'] == 'meta':
                    meta = record
                else:
                    frames.append(record)
    contact = collections.Counter(f.get('contact') for f in frames if f.get('visibility') == 'visible')
    human = [f for f in frames if f.get('human')]
    return {'video_frames': meta.get('frames'), 'labelled': len(frames), 'human_reviewed': len(human),
            'visibility': dict(collections.Counter(f.get('visibility') for f in frames)),
            'contact_when_visible': {'touch': contact['touch'], 'hover': contact['hover'],
                                     'unlabelled': contact[None]}}


def problems(report, minimum):
    out = []
    if report['labelled'] == 0:
        out.append('no frame labels')
    for state in ('touch', 'hover'):
        if report['contact_when_visible'][state] < minimum:
            out.append(f"only {report['contact_when_visible'][state]} visible '{state}' frames (< {minimum})")
    if report['human_reviewed'] < report['labelled']:
        out.append(f"{report['labelled'] - report['human_reviewed']} of {report['labelled']} labels not human-reviewed")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('annotations', nargs='+')
    parser.add_argument('--min-contact', type=int, default=30)
    args = parser.parse_args()
    failed = False
    for path in args.annotations:
        report = clip_report(path)
        issues = problems(report, args.min_contact)
        failed |= any('only' in i or 'no frame' in i for i in issues)
        print(json.dumps({'clip': path, **report, 'problems': issues}, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
