#!/usr/bin/env python3
import argparse
import importlib.util
import json
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('coverage_tool', args.module)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    rows = [{'type': 'meta', 'frames': 100},
            {'type': 'frame', 'sequence': 1, 'visibility': 'visible', 'contact': 'touch', 'human': True},
            {'type': 'frame', 'sequence': 2, 'visibility': 'visible', 'contact': 'hover'},
            {'type': 'frame', 'sequence': 3, 'visibility': 'visible'},
            {'type': 'frame', 'sequence': 4, 'visibility': 'absent', 'contact': 'hover'}]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'clip.jsonl'
        path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
        report = tool.clip_report(str(path))

    assert report['labelled'] == 4 and report['human_reviewed'] == 1, report
    # contact on an absent tip is not training signal and must not be counted
    assert report['contact_when_visible'] == {'touch': 1, 'hover': 1, 'unlabelled': 1}, report
    issues = tool.problems(report, 2)
    assert any("'touch'" in i for i in issues) and any('not human-reviewed' in i for i in issues), issues
    assert tool.problems({'labelled': 0, 'human_reviewed': 0,
                          'contact_when_visible': {'touch': 0, 'hover': 0}}, 1)[0] == 'no frame labels'


if __name__ == '__main__':
    main()
