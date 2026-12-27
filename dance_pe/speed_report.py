"""Summarize batch receipts offline. Only one complete, uncached run can measure speed."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median


METRICS = ('requests', 'prompt', 'image', 'completion', 'reasoning')
# Never echo filenames, IDs, prompts, arbitrary stage labels or model metadata.
STAGES = ('v21measure','v21contact','v21check','v21vote','v2upper','v2lower','v2fuse','v2edit','liteWatch','liteFuse','liteCheck','liteEdit','watch', 'crop', 'draft', 'review', 'focus', 'still', 'neutral32',
          'english', 'language32', 'flow', 'patch', 'localcheck', 'redo',
          'facts34', 'local34', 'translate')


def _stage(name):
    label = name.rsplit('-', 1)[0]
    return next((s for s in STAGES if label.startswith(s)), 'other')


def _read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def _usage(row, counts, issues):
    usage = row.get('usage') or {}
    prompt = usage.get('prompt_tokens')
    completion = usage.get('completion_tokens')
    if any(type(n) is not int or n < 0 for n in (prompt, completion)):
        issues['missing_usage'] += 1
        return
    counts.update(prompt=prompt, completion=completion)
    for parent, key in [('prompt', 'image'), ('completion', 'reasoning')]:
        details = usage.get(parent + '_tokens_details') or {}
        value = details.get(key + '_tokens')
        if type(value) is int and value >= 0:
            counts[key] += value
            issues[key + '_reported'] += 1


def _summary(hist, clips):
    """Histogram per metric, with zero cost on clips that skipped this stage."""
    result = {}
    for key in METRICS:
        bins = hist[key]
        bins[0] += clips - sum(bins.values())
        total = sum(x * n for x, n in bins.items())
        result[key] = dict(total=total, mean=round(total / clips, 2), p50=median(bins.elements()))
    return result


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _run(root, ids):
    manifests = list(root.glob('speed-*.json'))
    if len(manifests) != 1 or manifests[0].name != 'speed-0000-of-0001.json':
        return None, 'requires one unsharded speed manifest'
    run = _read(manifests[0])
    names = run.get('ids')
    if (not isinstance(names, list) or len(names) != len(ids) or set(names) != ids
            or run.get('done') != len(ids) or run.get('failed') != 0 or run.get('reused') != 0
            or any(root.glob('captions-*.partial'))
            or any(p.name != 'captions-0000-of-0001.jsonl' for p in root.glob('captions-*.jsonl'))
            or any(p.stat().st_size for p in root.glob('failures-*.jsonl'))
            or not _seconds(run.get('elapsed_s'))
            or type(run.get('workers')) is not int or run['workers'] < 1
            or type(run.get('request_workers')) is not int or run['request_workers'] < 0):
        return None, 'incomplete, resumed or mixed run'
    return run, 'measured'


def _timing(path, receipts, run):
    if not path.is_file():
        return None
    timing = _read(path)
    elapsed = timing.get('elapsed_s')
    calls = timing.get('calls')
    if (not _seconds(elapsed) or elapsed > run['elapsed_s'] or not isinstance(calls, list)
            or timing.get('policy') != run.get('policy')
            or Counter(c.get('path') for c in calls) != Counter(r['path'] for r in receipts)
            or any(c.get('cached') is not False or not _seconds(c.get('elapsed_s'))
                   or c['elapsed_s'] > elapsed for c in calls)):
        return None
    return elapsed


def summarize(root):
    """Aggregate all successful receipt directories, without scanning call caches."""
    root = Path(root)
    paths = list((root / 'data').glob('*/receipts.json'))
    if not paths:
        raise ValueError('No batch receipts')
    run, status = _run(root, {p.parent.name for p in paths})
    elapsed = []
    hist = defaultdict(lambda: defaultdict(Counter))
    issues = Counter(missing_usage=0, duplicate_paths=0, blocked=0,
                     image_reported=0, reasoning_reported=0)
    for path in paths:
        entries = _read(path)
        if not isinstance(entries, list) or not entries:
            raise ValueError('Incomplete receipt list')
        groups = defaultdict(Counter)
        seen = set()
        for row in entries:
            name = row['path']
            counts = groups[_stage(name)]
            counts['requests'] += 1
            if row.get('status') == 'blocked' or name.endswith('.blocked'):
                issues['blocked'] += 1
            elif name in seen:
                # Transport retries can point to the same eventual usage record.
                issues['duplicate_paths'] += 1
            else:
                _usage(row, counts, issues)
            seen.add(name)
        groups['all'] = sum(groups.values(), Counter())
        for stage, counts in groups.items():
            for key in METRICS:
                hist[stage][key][counts[key]] += 1
        if run:
            seconds = _timing(path.with_name('timing.json'), entries, run)
            if seconds is None:
                run, status = None, 'cached, missing or inconsistent call timing'
            else:
                elapsed.append(seconds)
    if any(issues[k] for k in ('missing_usage', 'duplicate_paths', 'blocked')):
        run, status = None, 'missing usage, repeated paths or blocked requests'
    n = len(paths)
    speed = None
    if run:
        speed = dict(workers=run['workers'], request_workers=run['request_workers'],
                     elapsed_s=run['elapsed_s'], clips_per_hour=3600 * n / run['elapsed_s'],
                     clip_mean_s=sum(elapsed) / n, clip_p50_s=median(elapsed))
    return dict(clips=n, overall=_summary(hist.pop('all'), n),
                stages={stage: _summary(hist[stage], n) for stage in sorted(hist)},
                counts=dict(issues), timing=speed, timing_status=status)


def render(result):
    print(f"{result['clips']} clips. Per clip mean / p50, including skipped stages.")
    print("Image and reasoning are subsets of prompt and completion. Missing details count as zero.")
    print(f"{'stage':<14}" + ''.join(f"{key:>20}" for key in METRICS))
    for name, stats in [('all', result['overall']), *result['stages'].items()]:
        fields = [f"{v['mean']:.1f} / {v['p50']:g}" for v in stats.values()]
        print(f"{name:<14}" + ''.join(f"{s:>20}" for s in fields))
    print('Receipt counts  ' + '  '.join(f'{k}={v}' for k, v in result['counts'].items()))
    t = result['timing']
    if t:
        print(f"Measured  {t['clips_per_hour']:.1f} clips/h  "
              f"clip mean {t['clip_mean_s']:.2f}s  p50 {t['clip_p50_s']:.2f}s  "
              f"workers={t['workers']}  request_workers={t['request_workers']}")
    else:
        print('Speed unavailable (' + result['timing_status'] + ')')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    try:
        result = summarize(args.out)
    except (ValueError, OSError, TypeError, AttributeError, KeyError):
        parser.error('Missing or invalid batch receipts or metadata under OUT')
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        render(result)


if __name__ == '__main__':
    main()
