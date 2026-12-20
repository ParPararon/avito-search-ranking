"""Reproduce the ranking submission from the supplied data."""
import argparse
from pathlib import Path
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent

def run(script, *args):
    print('Running', script, *args, flush=True)
    subprocess.run([sys.executable, '-u', str(ROOT/'src'/script), *args],
                   cwd=ROOT, check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='Train on all five days before prediction')
    args = parser.parse_args()
    os.environ.setdefault('PYTHONUTF8', '1')
    os.environ.setdefault('POLARS_MAX_THREADS', '4')
    files = ['pack_submission.py','test.csv.gz', 'sample_submission.csv', 'packed_sample_submission.csv']
    if args.train:
        files.append('train.csv.gz')
    missing = [f for f in files if not (ROOT/'data/raw'/f).is_file()]
    if missing:
        parser.error('Missing in data/raw: '+', '.join(missing))
    for f in ['submission.csv','submission-top10.txt']:
        if (ROOT/'submissions'/f).exists():
            parser.error('Move the existing submissions folder before another run.')
    for folder in ['data/processed','models','submissions']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    if args.train:
        run('features.py')
    run('prepare_test.py')
    run('ru_text.py', *(['train','test'] if args.train else ['test']))
    if args.train:
        run('final_submission.py')
    else:
        run('final_submission.py','--export')

if __name__ == '__main__':
    main()
