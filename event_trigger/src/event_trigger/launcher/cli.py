"""Stable public entry point for the standalone package."""


def main(argv=None):
    from . import latest

    return latest.main(argv)


if __name__ == "__main__":
    main()
