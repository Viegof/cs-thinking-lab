"""Run public examples by project and level; never treat samples as a final grade."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from check import LEVEL_CASES

ROOT = Path(__file__).resolve().parent
GPU_LEVEL = {1: 'F', 2: 'D', 3: 'D', 4: 'D', 5: 'D'}


def run_examples(command, expected, timeout):
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'status': 'runner_error', 'detail': f'timed out after {timeout}s', 'expected': expected}
    lines = (result.stdout + result.stderr).splitlines()
    counts = {kind: sum(line.startswith(kind + ' ') for line in lines)
              for kind in ('PASS', 'FAIL', 'TODO')}
    attempted = sum(counts.values())
    if attempted != expected or result.returncode != int(counts['PASS'] != expected):
        return {'status': 'unavailable' if attempted == 0 else 'runner_error',
                'expected': expected, 'counts': counts, 'detail': '\n'.join(lines)}
    return {'status': 'assessed', 'expected': expected, 'counts': counts,
            'public_example_percent': round(100 * counts['PASS'] / expected, 2),
            'detail': '\n'.join(lines)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', nargs='?', type=int, choices=range(1, 6))
    parser.add_argument('--level', type=str.upper, choices='ABCDEF')
    parser.add_argument('--gpu', action='store_true', help='also run public CUDA examples')
    parser.add_argument('--json', action='store_true', help='emit machine-readable report')
    args = parser.parse_args()
    if args.level and not args.project:
        parser.error('--level requires a project number')
    if args.level == 'F' and args.project != 1:
        parser.error('only project 1 has level F')
    reports = []
    for number in ([args.project] if args.project else range(1, 6)):
        levels = [args.level] if args.level else list('ABCDEF' if number == 1 else 'ABCDE')
        for level in levels:
            public = len(LEVEL_CASES[number].get(level, ()))
            if public:
                item = run_examples([sys.executable, str(ROOT/'check.py'), str(number), '--level', level], public, 60)
            elif level == GPU_LEVEL[number]:
                item = (run_examples([sys.executable, str(ROOT/'gpu.py'), str(number)], 2, 120)
                        if args.gpu else {'status': 'not_run', 'detail': 'GPU examples require --gpu'})
            else:
                item = {'status': 'manual', 'detail': 'No public executable examples for this level'}
            maximum = ([15,15,20,25,25,25] if number == 1 else [15,20,20,30,15])[ord(level)-65]
            weight = 0 if item['status']=='manual' else (0.15 if level==GPU_LEVEL[number] else 0.25)
            item['auto_max'] = maximum * weight
            item['manual_max'] = maximum - item['auto_max']
            item['earned'] = (round(maximum * weight * item['counts']['PASS']/item['expected'], 4)
                              if item['status']=='assessed' else None)
            reports.append({'project': number, 'level': level, **item})
    output = {'notice': 'Percentages cover public examples only; they are not course grades. '
                        'Reports, experimental evidence, and other assessment remain ungraded.',
              'levels': reports}
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(output['notice'])
        for item in reports:
            score = (f"{item['counts']['PASS']}/{item['expected']} "
                     f"({item['public_example_percent']}%)" if item['status'] == 'assessed'
                     else item['status'])
            print(f"P{item['project']} {item['level']}: {score} | auto {item['earned']}/{item['auto_max']} | review {item['manual_max']}")
            print(item['detail'])
    return int(any(item['status'] in ('unavailable', 'runner_error') or
                   (item['status'] == 'assessed' and item['counts']['PASS'] != item['expected'])
                   for item in reports))


if __name__ == '__main__':
    raise SystemExit(main())
