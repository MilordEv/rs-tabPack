#!/usr/bin/env python3
"""Build the current full-comparison notebook; preserve dated historical inputs."""
from build_notebooks import build as build_notebooks


def build():
    print('Historical dated notebooks are frozen. Building TabPack_full_comparison.ipynb.')
    return build_notebooks(['full-comparison'])


def main():
    return build()


if __name__ == '__main__':
    main()
