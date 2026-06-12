"""Build guideline pools from acquired PubMed/MEDLINE MeSH metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from causaract.guideline_metadata.models import MeshPoolDefinition
from causaract.guideline_metadata.pools import build_mesh_guideline_pools


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic guideline pools from acquired PubMed MeSH headings.",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("data/guidelines/pubmed_metadata_unique"),
        help="Directory containing one *.pubmed.json metadata file per guideline candidate.",
    )
    parser.add_argument(
        "--definitions",
        type=Path,
        default=Path("data/guidelines/mesh_pool_definitions.yaml"),
        help="YAML file defining pool IDs and target MeSH descriptors.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/guidelines/mesh_guideline_pools.json"),
        help="Output JSON pool artifact.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    definitions = read_pool_definitions(args.definitions)
    summary = build_mesh_guideline_pools(
        metadata_dir=args.metadata_dir,
        definitions=definitions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary.model_dump_json(indent=2) + "\n")

    counts = {pool.definition.pool_id: len(pool.members) for pool in summary.pools}
    print(json.dumps({"output": str(args.output), "pool_member_counts": counts}, indent=2))


def read_pool_definitions(path: Path) -> list[MeshPoolDefinition]:
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML object in {path}")
    pools = payload.get("pools")
    if not isinstance(pools, list):
        raise TypeError(f"Expected 'pools' list in {path}")
    return [MeshPoolDefinition.model_validate(_expect_mapping(pool)) for pool in pools]


def _expect_mapping(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("Expected pool definition to be a mapping")
    return value


if __name__ == "__main__":
    main()
