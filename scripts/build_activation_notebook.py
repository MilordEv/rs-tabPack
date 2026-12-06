#!/usr/bin/env python3
"""Compatibility entry point for the readable activation notebook."""
from build_notebooks import build as build_notebooks


def build():
    return build_notebooks(['activation'])


if __name__ == '__main__':
    build()
