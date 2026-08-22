from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import make_dataloaders
from .engine import set_seed, train_model
from .models import EpiDDE


def build_parser(description: str) -> argparse.ArgumentParser:
    """Create the shared command-line parser for all EpiDDE experiments."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON file whose values become defaults; CLI flags take precedence.",
    )
    parser.add_argument("--dataset", default="australia-covid")
    parser.add_argument("--adj", default=None, help="Only used by the w/o DATG ablation.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--tau-max", type=int, default=3)
    parser.add_argument("--cross-region-weight", type=float, default=1.0)
    parser.add_argument("--region-emb-dim", type=int, default=32)
    parser.add_argument("--delay-emb-dim", type=int, default=32)
    parser.add_argument("--prior-weight", type=float, default=0.5)
    parser.add_argument("--prior-sigma", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--missing-rate", type=float, default=0.0)
    parser.add_argument(
        "--residual-readout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the latest-observation residual readout (default: enabled).",
    )
    parser.add_argument(
        "--missing-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Encode value growth, observation indicators, and observation age.",
    )
    parser.add_argument(
        "--variant",
        default="epidde",
        choices=["epidde", "fixed_delay", "wo_delay", "wo_datg", "wo_dde", "wo_ncde"],
    )
    return parser


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse an optional JSON config while preserving command-line overrides."""
    preliminary, _ = parser.parse_known_args()
    if preliminary.config is not None:
        config_path = preliminary.config.expanduser().resolve()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            parser.error(f"config must contain a JSON object: {config_path}")
        valid_keys = {action.dest for action in parser._actions}
        unknown = sorted(set(config) - valid_keys)
        if unknown:
            parser.error(f"unknown config keys in {config_path}: {', '.join(unknown)}")
        parser.set_defaults(**config)
    return parser.parse_args()


def project_root() -> Path:
    """Return the repository root independently of the current working directory."""
    return Path(__file__).resolve().parents[1]


def resolve_project_path(value: str | Path | None, default: Path) -> Path:
    """Resolve optional paths relative to the repository root."""
    if value is None:
        return default.resolve()
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (project_root() / path).resolve()


def run_from_args(args):
    """Construct data and model objects, then execute one experiment."""
    root = project_root()
    data_dir = resolve_project_path(args.data_dir, root / "data")
    output_dir = resolve_project_path(args.output_dir, root / "outputs" / args.dataset / args.variant)
    set_seed(args.seed)
    device = torch.device(args.device)

    bundle = make_dataloaders(
        data_dir=data_dir,
        dataset=args.dataset,
        adj_name=args.adj,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
        tau_max=args.tau_max,
        missing_rate=args.missing_rate,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    model = EpiDDE(
        num_nodes=bundle.num_nodes,
        adj=bundle.adjacency.to(device),
        delay_prior=bundle.delay_prior.to(device),
        delay_confidence=bundle.delay_confidence.to(device),
        window=args.window,
        horizon=args.horizon,
        hidden_dim=args.hidden_dim,
        tau_max=args.tau_max,
        cross_region_weight=args.cross_region_weight,
        region_emb_dim=args.region_emb_dim,
        delay_emb_dim=args.delay_emb_dim,
        prior_weight=args.prior_weight,
        prior_sigma=args.prior_sigma,
        variant=args.variant,
        dropout=args.dropout,
        residual_readout=args.residual_readout,
        missing_aware=args.missing_aware,
    ).to(device)
    metrics = train_model(
        model=model,
        bundle=bundle,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        output_dir=output_dir,
        patience=args.patience,
        huber_delta=args.huber_delta,
        run_config={
            **vars(args),
            "device_resolved": str(device),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "control_path": "observed_natural_cubic",
            "dataset_shape": bundle.dataset_shape,
            "split_points": bundle.split_points,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        },
    )
    print(f"output_dir={output_dir}")
    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")
    return metrics
