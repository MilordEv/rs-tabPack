#!/usr/bin/env python3
"""Build compact notebooks, including filenames used by earlier links."""
from build_notebooks import build as build_notebooks


def build():
    return build_notebooks(['full-comparison'])


if __name__ == '__main__':
    build()
