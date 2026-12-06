#!/usr/bin/env python3
"""Compatibility entry point for the readable width notebook."""
from build_notebooks import build as build_notebooks


def build():
    return build_notebooks(['width'])


if __name__ == '__main__':
    build()
