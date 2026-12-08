"""AAFA model-weight utilities."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("weights", help="download and verify fixed ContentVec weights")
    parser.parse_args(argv)
    from .weights import fetch

    fetch()


if __name__ == "__main__":
    main()
