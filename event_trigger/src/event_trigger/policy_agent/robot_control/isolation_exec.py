"""Enter the actor jail in a fresh executable, never a threaded host's preexec."""

import argparse
import os
from pathlib import Path

from .isolation import child_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("An actor executable is required")
    child_setup(args.root, args.cwd)
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
