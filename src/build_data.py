"""Rebuild the paired, code-free features from pinned BigCodeBench public releases."""
import argparse
import ast
import csv
import hashlib
import io
import json
import urllib.request
import warnings
import zipfile
from pathlib import Path

import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parents[1]
PERF_REV = 'dd3f95a3fc3a8d7d3646df122cabccb7eaa2572d'
TASK_REV = 'b74c0d0bf70d2c0bc459be537895cca163007f1a'
RELEASE = 'https://github.com/bigcode-project/bigcodebench/releases/download/v0.2.4/sanitized_calibrated_samples.zip'
SIZES = ('8B', '70B')
URLS = {
    'samples.zip': RELEASE,
    'tasks.parquet': f'https://huggingface.co/datasets/bigcode/bigcodebench/resolve/{TASK_REV}/data/v0.1.4-00000-of-00001.parquet',
    **{f'{s}.parquet': f'https://huggingface.co/datasets/bigcode/bigcodebench-instruct-perf/resolve/{PERF_REV}/data/Llama_3_{s}_Instruct-00000-of-00001.parquet' for s in SIZES}
}
SPLIT_SALT = 'credible-audit-pilot-v1|'


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def covers_libraries(solution, entry, required):
    """An intentionally cheap lexical signal; never executes model code."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            tree = ast.parse(solution)
        except (SyntaxError, ValueError, RecursionError):
            return 0
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entry]
    if not functions:
        return 0
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.split('.')[0]
                aliases.setdefault(root, set()).add(item.asname or root)
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            root = node.module.split('.')[0]
            aliases.setdefault(root, set()).update(item.asname or item.name for item in node.names)
    loaded = {n.id for stmt in functions[-1].body for n in ast.walk(stmt)
              if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return int(all(aliases.get(module.split('.')[0], set()) & loaded for module in required))


def index(rows):
    rows = list(rows)
    mapped = {r['task_id']: r for r in rows}
    if len(mapped) != len(rows):
        raise ValueError('Duplicate task ID in raw release')
    return mapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'build' / 'raw-cache')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data',
                        help='Write verified features and their manifest here.')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    out = args.output_dir
    expected = json.loads((ROOT / 'data' / 'sources.json').read_text())
    source = {'files': {}, 'members': {}, 'feature': 'covers_libraries v1', 'split_salt': SPLIT_SALT}
    for filename, url in URLS.items():
        path = args.cache / filename
        if not path.exists():
            tmp = path.with_suffix('.part')
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        digest = sha256(path.read_bytes())
        if digest != expected['files'][filename]['sha256']:
            raise ValueError(f'Source checksum mismatch: {filename}')
        source['files'][filename] = {'url': url, 'sha256': digest}
    tasks = index(parquet.read_table(args.cache / 'tasks.parquet').to_pylist())
    order = sorted(tasks, key=lambda k: sha256((SPLIT_SALT+k).encode()))
    train = set(order[:800])
    if set(tasks) != {f'BigCodeBench/{i}' for i in range(1140)}:
        raise ValueError('Unexpected or missing identifier in the Full task release')
    rows = {k: {'task_id': k, 'split': 'design' if k in train else 'holdout'} for k in tasks}
    with zipfile.ZipFile(args.cache / 'samples.zip') as archive:
        for size in SIZES:
            member = f'full/instruct/meta-llama--Meta-Llama-3-{size}-Instruct--bigcodebench-instruct--vllm-0-1-sanitized-calibrated.jsonl'
            content = archive.read(member)
            source['members'][size] = {'member': member, 'sha256': sha256(content)}
            answers = index(map(json.loads, content.splitlines()))
            scores = index(parquet.read_table(args.cache / f'{size}.parquet').to_pylist())
            if answers.keys() != tasks.keys() or scores.keys() != tasks.keys():
                raise ValueError(f'Task ID sets do not agree for {size} answers, scores and tasks')
            for task_id, task in tasks.items():
                libs = task['libs']
                if isinstance(libs, str):
                    libs = ast.literal_eval(libs)
                status = scores[task_id]['status']
                if status not in (0, 1):
                    raise ValueError(f'Invalid grade for {size}, {task_id}')
                source_code = answers[task_id]['solution']
                rows[task_id][f'x_{size}'] = covers_libraries(source_code, task['entry_point'], libs)
                rows[task_id][f'y_{size}'] = status
                rows[task_id][f'answer_sha256_{size}'] = sha256(source_code.encode())
    fields = ['task_id', 'split', 'x_8B', 'y_8B', 'x_70B', 'y_70B', 'answer_sha256_8B', 'answer_sha256_70B']
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows, key=lambda k: int(k.split('/')[-1])))
    paired_csv = buffer.getvalue().encode('utf-8')
    source['paired_csv_sha256'] = sha256(paired_csv)
    if source != expected:
        raise ValueError('Input IDs, source checksums, or derived features differ from the packaged release')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'paired_tasks.csv').write_bytes(paired_csv)
    (out / 'sources.json').write_text(json.dumps(source, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(f'Rebuilt {len(rows)} paired tasks from four verified release files. SHA-256 {source["paired_csv_sha256"]}')


if __name__ == '__main__':
    main()
