#!/usr/bin/env python3
"""Rebuild archive-derived figures; keep independent replay evidence unchanged."""
from pathlib import Path
import argparse
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
from summarize_epoch_study import build_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent
    build_report(args.run_dir.resolve(), output)
    report = output / 'report.md'
    text = report.read_text()
    text = text.replace(
        '# Packed и последовательное обучение внутри эпохи\n',
        '# Packed и последовательное обучение внутри эпохи\n\n'
        '**Архив проверен локально; независимый CPU replay пройден.** '
        '[Проверка, выводы и сохранность](verification.md).\n',
        1,
    )
    report.write_text(text)


if __name__ == '__main__':
    main()
