"""
Entry point for running the package as a module.
Usage: python -m src.train --model xgb --seed 42
"""

from .train import cli

if __name__ == '__main__':
    cli()
