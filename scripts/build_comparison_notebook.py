#!/usr/bin/env python3
"""Compatibility entry point for the two readable comparison notebooks."""
from build_notebooks import build as build_notebooks, cell


def md(text, name):
    return cell('markdown', name, text)


def code(text, name):
    return cell('code', name, text)


def build():
    return build_notebooks(['comparison', 'comparison-colab'])


if __name__ == '__main__':
    build()
