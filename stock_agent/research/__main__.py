"""Run the four-stock validation with a pinned historical snapshot."""
import argparse

from . import diagnostics, history, replay, report, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing input files")
    parser.add_argument("--reuse-signals", action="store_true", help="Use existing per-symbol signal tables")
    args = parser.parse_args()
    if args.download:
        history.download()
    if not args.reuse_signals:
        history.build()
    summary, trades = replay.run()
    diagnostics.analyze(summary, trades)
    verify.verify()
    report.render()
    print("Report:", (history.OUT/"index.html").resolve())


if __name__ == "__main__":
    main()
