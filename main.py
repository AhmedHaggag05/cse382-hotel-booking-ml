"""Starter command-line entry point for the CSE382 project."""

import argparse


def main():
    """Display project status until the application commands are implemented."""
    parser = argparse.ArgumentParser(
        description="CSE382 City Hotel booking ML project (starter scaffold)."
    )
    parser.parse_args()
    print("Project scaffold is ready.")
    print("Place H2.csv in data/raw/ and implement the modules in src/.")
    print("Training, evaluation, and inference are not implemented yet.")


if __name__ == "__main__":
    main()
