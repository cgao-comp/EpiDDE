from epidde.cli import build_parser, parse_args, run_from_args


def main():
    """Run a regular or irregular EpiDDE experiment."""
    parser = build_parser("Run an EpiDDE forecasting experiment.")
    args = parse_args(parser)
    run_from_args(args)


if __name__ == "__main__":
    main()
