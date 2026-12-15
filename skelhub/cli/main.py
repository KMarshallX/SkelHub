"""Unified SkelHub CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Callable, Optional, Sequence

import skelhub.algorithms  # noqa: F401 ensures backend registration
from skelhub.api import (
    evaluate_prediction_path,
    extract_features_from_paths,
    generate_graphml_from_skeleton_path,
    launch_graph_viewer_from_path,
    run_algorithm_from_path,
)
from skelhub.visualization import GraphVisualizationError
from skelhub.algorithms.laplskel.config import THINNING_EDT_MODES, VALID_CONNECTIVITY, VALID_SOLVER, graph_files
from skelhub.core import get_backend, list_backends
from skelhub.evaluation import format_evaluation_report, write_evaluation_json
from skelhub.evaluation.validation import SELECTABLE_SPATIAL_UNITS


class _SkelHubHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults for optional arguments without labelling required inputs."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.required:
            return action.help or ""
        return super()._get_help_string(action)


class _SkelHubArgumentParser(argparse.ArgumentParser):
    """Argument parser that includes configured defaults in help output."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("formatter_class", _SkelHubHelpFormatter)
        super().__init__(*args, **kwargs)


def _add_run_common_arguments(run_parser: argparse.ArgumentParser) -> None:
    """Add the arguments every backend shares that come before backend options."""
    run_parser.add_argument("--algorithm", required=True, choices=list_backends(), help="Backend to execute.")
    run_parser.add_argument("-i", "--input", required=True, help="Path to the input NIfTI volume.")
    run_parser.add_argument("-o", "--output", required=True, help="Path to the output skeleton NIfTI.")


def _add_run_verbose_argument(run_parser: argparse.ArgumentParser) -> None:
    """Add --verbose, listed after the backend options."""
    run_parser.add_argument("--verbose", action="store_true", help="Emit backend progress logs.")


def _add_lee94_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--binarize-threshold",
        type=float,
        default=0.5,
        help="Threshold used by the Lee94 backend to convert non-binary inputs to foreground.",
    )


def _add_mcp_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--root-method",
        choices=("max_fdt", "topmost"),
        default="max_fdt",
        help="MCP root selection method.",
    )
    run_parser.add_argument("--threshold-scale", type=float, default=1.0, help="MCP branch threshold multiplier.")
    run_parser.add_argument(
        "--dilation-factor",
        type=float,
        default=2.0,
        help="MCP dilation factor applied to FDT radii.",
    )
    run_parser.add_argument(
        "--max-iterations",
        "--max-iteration",
        dest="max_iterations",
        type=int,
        default=200,
        help="MCP per-object iteration cap.",
    )
    run_parser.add_argument(
        "--min-object-size",
        type=int,
        default=50,
        help="Ignore connected components smaller than this voxel count.",
    )
    run_parser.add_argument(
        "--label-objects",
        action="store_true",
        help="Write object labels instead of binary skeleton voxels.",
    )


def _add_laplacian_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--graph_output",
        "--graph-output",
        dest="graph_output",
        help="Optional cleaned GraphML output path for graph-native backends such as laplacian.",
    )
    run_parser.add_argument(
        "--graph_original",
        "--graph-original",
        dest="graph_original",
        help="Optional refined pre-cleaning GraphML output path for the laplacian backend.",
    )
    run_parser.add_argument("--speed_param", type=float, default=0.05, help="Laplacian contraction speed gamma.")
    run_parser.add_argument("--dist_param", type=float, default=0.5, help="Laplacian distance weight alpha.")
    run_parser.add_argument("--med_param", type=float, default=0.5, help="Laplacian medial/radius weight beta.")
    run_parser.add_argument(
        "--degree_threshold",
        type=float,
        default=5.0,
        help="Laplacian angle threshold used to detect skeletal nodes.",
    )
    run_parser.add_argument(
        "--sampling",
        type=float,
        default=1.0,
        help="Laplacian initial graph sampling factor.",
    )
    run_parser.add_argument(
        "--clustering_r",
        type=float,
        default=1.0,
        help="Laplacian topology clustering radius.",
    )
    run_parser.add_argument(
        "--stop_param",
        type=float,
        default=0.0015,
        help="Laplacian convergence area scale.",
    )
    run_parser.add_argument(
        "--n_free_iteration",
        type=int,
        default=0,
        help="Laplacian iterations before convergence checks begin.",
    )
    run_parser.add_argument(
        "--area_param",
        type=float,
        default=50.0,
        help="Laplacian small-polygon area refinement threshold.",
    )
    run_parser.add_argument(
        "--poly_param",
        type=int,
        default=10,
        help="Laplacian maximum polygon size considered during refinement.",
    )


def _laplskel_graph_path(option: str) -> Callable[[str], str]:
    """Argparse type for a laplskel graph path: it must end in .graphml or .npz."""

    def parse(value: str) -> str:
        try:
            graph_files(value, option)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        return value

    return parse


def _positive_integer(value: str) -> int:
    """Argparse type for a strictly positive integer."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _add_laplskel_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    """laplskel options, in the order the help lists them."""
    run_parser.add_argument(
        "--graph_output",
        type=_laplskel_graph_path("--graph_output"),
        default=None,
        help=(
            "Also write the final skeleton graph (fitted node coordinates and edge paths). "
            ".graphml writes GraphML; .npz writes the sparse adjacency, with coordinates and "
            "edge paths in <stem>_coords.npz beside it. Missing folders are created."
        ),
    )
    run_parser.add_argument(
        "--graph_original",
        type=_laplskel_graph_path("--graph_original"),
        default=None,
        help=(
            "Also write the contracted graph before thinning, with the same format rules as "
            "--graph_output (its _coords.npz holds coordinates only)."
        ),
    )
    run_parser.add_argument("--w_L", type=float, default=0.5, help="Contraction (Laplacian) weight.")
    run_parser.add_argument("--w_H", type=float, default=0.5, help="Baseline contraction retention weight.")
    run_parser.add_argument(
        "--w_H_medial",
        type=float,
        default=20.0,
        help=(
            "Contraction retention boost at inscribed-sphere centres, raised to each node's "
            "medialness score. 1 disables it. The second fit uses --fit_w_H_medial instead."
        ),
    )
    run_parser.add_argument("--beta_edt", type=float, default=1.0, help="EDT scale of the retention weight.")
    run_parser.add_argument(
        "--max_iter",
        type=_positive_integer,
        default=500,
        help="Maximum iterations of contraction and of the second fit.",
    )
    run_parser.add_argument(
        "--tol_max_drift",
        type=float,
        default=0.05,
        help=(
            "Stop contraction (and the second fit) after three consecutive steps whose largest "
            "node movement is below this, in voxels; also the small-step decimation threshold."
        ),
    )
    run_parser.add_argument(
        "--tol_mean_drift",
        type=float,
        default=0.0025,
        help=(
            "Also stop after three consecutive steps whose mean node movement is below this, "
            "in voxels. 0 disables this test."
        ),
    )
    run_parser.add_argument(
        "--decimate_ratio",
        type=float,
        default=0.93,
        help="Decimate once three consecutive mean-drift ratios lie in [ratio, 1]; must be in (0, 1].",
    )
    run_parser.add_argument(
        "--dec_grid_size",
        type=float,
        default=0.01,
        help="Largest merge-cluster diameter in voxels for contraction-stage decimation.",
    )
    run_parser.add_argument(
        "--auto-prune", action="store_true",
        help="Prune covered terminal twigs on the voxel skeleton before optional fitting.",
    )
    run_parser.add_argument(
        "--sparse-guide-guard", action="store_true",
        help=(
            "Optional experimental flag, disabled by default; not part of the standard method. "
            "During thinning, ignore a contracted node as tie-break guidance when "
            "its fifth-nearest other node is farther than sqrt(2) x the smallest voxel spacing "
            "and the mask EDT exceeds 2 voxels in its 5x5x5 box. The contracted graph is unchanged."
        ),
    )
    run_parser.add_argument(
        "--thinning-edt-mode",
        choices=THINNING_EDT_MODES,
        default="original",
        help=(
            "Experimental. Thinning removal priority. original: EDT, then distance to the nearest "
            "contracted node. tiebreak: EDT, then Gaussian-smoothed EDT, then that distance. "
            "smoothed: smoothed EDT, then that distance. The guard, pruning and fitting use the raw EDT."
        ),
    )
    run_parser.add_argument(
        "--thinning-edt-sigma",
        type=float,
        default=None,
        help="Gaussian sigma in voxels for the smoothed EDT; required by, and only allowed with, tiebreak and smoothed.",
    )
    run_parser.add_argument(
        "--second_fitting",
        action="store_true",
        help=(
            "Smooth skeleton graph node positions with the contraction flow, holding endpoints "
            "and junctions in place (LU solver). Without it, nodes stay at voxel centres."
        ),
    )
    run_parser.add_argument(
        "--fit_w_H",
        type=float,
        default=argparse.SUPPRESS,
        help="Baseline retention weight of the second fit. Requires --second_fitting (then defaults to 0.16).",
    )
    run_parser.add_argument(
        "--fit_w_H_medial",
        type=float,
        default=argparse.SUPPRESS,
        help=(
            "Medial retention boost of the second fit; 1 disables it. Requires --second_fitting "
            "(then defaults to 3)."
        ),
    )
    run_parser.add_argument(
        "--init_graph_adj",
        type=int,
        choices=VALID_CONNECTIVITY,
        default=26,
        help="Voxel connectivity of the initial graph.",
    )
    run_parser.add_argument(
        "--local_pca_hops",
        type=_positive_integer,
        default=1,
        help="Graph hops in each node's local tangent PCA neighbourhood.",
    )
    run_parser.add_argument(
        "--separate_streams",
        action="store_true",
        help="Label connected components and skeletonise each one separately.",
    )
    run_parser.add_argument(
        "--label_connectivity",
        type=int,
        choices=VALID_CONNECTIVITY,
        default=26,
        help="Component labelling connectivity; must be 26 with --separate_streams.",
    )
    run_parser.add_argument(
        "--solver",
        choices=VALID_SOLVER,
        default="CG",
        help=(
            "Contraction linear solver: LU (direct), CG (conjugate gradient) or AMGCG "
            "(CG with an algebraic multigrid preconditioner; needs the 'amg' extra, else falls "
            "back to CG with a warning). The second fit always uses LU."
        ),
    )
    run_parser.add_argument(
        "--n_jobs",
        type=int,
        default=None,
        help="Parallel component workers. Unset or <= 0 uses about 30%% of the CPU cores.",
    )


def _add_l1_skeleton_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--l1-sample-count",
        dest="l1_sample_count",
        type=int,
        default=512,
        help="L1 skeleton maximum number of moving sample points.",
    )
    run_parser.add_argument(
        "--l1-initial-radius",
        dest="l1_initial_radius",
        type=float,
        default=None,
        help="L1 skeleton initial neighborhood radius in physical units; auto-estimated when omitted.",
    )
    run_parser.add_argument(
        "--l1-radius-growth",
        dest="l1_radius_growth",
        type=float,
        default=1.5,
        help="L1 skeleton radius multiplier after each converged stage.",
    )
    run_parser.add_argument(
        "--l1-max-radius",
        dest="l1_max_radius",
        type=float,
        default=None,
        help="L1 skeleton maximum neighborhood radius in physical units; auto-estimated when omitted.",
    )
    run_parser.add_argument(
        "--l1-max-iterations",
        dest="l1_max_iterations",
        type=int,
        default=80,
        help="L1 skeleton total contraction iteration cap.",
    )
    run_parser.add_argument(
        "--l1-stop-error",
        dest="l1_stop_error",
        type=float,
        default=0.01,
        help="L1 skeleton mean movement threshold for stage convergence.",
    )
    run_parser.add_argument(
        "--l1-repulsion-mu",
        dest="l1_repulsion_mu",
        type=float,
        default=0.35,
        help="L1 skeleton maximum conditional repulsion strength.",
    )
    run_parser.add_argument(
        "--l1-repulsion-mu-min",
        dest="l1_repulsion_mu_min",
        type=float,
        default=0.15,
        help="L1 skeleton minimum conditional repulsion strength.",
    )
    run_parser.add_argument(
        "--l1-random-seed",
        dest="l1_random_seed",
        type=int,
        default=0,
        help="L1 skeleton deterministic sample seed.",
    )
    run_parser.add_argument(
        "--l1-output-mode",
        dest="l1_output_mode",
        choices=("branches", "points"),
        default="branches",
        help="L1 skeleton output source: final branch curves or contracted sample points.",
    )
    run_parser.add_argument(
        "--l1-use-density-weighting",
        dest="l1_use_density_weighting",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable L1 inverse local-density weighting during attraction.",
    )
    run_parser.add_argument(
        "--l1-use-recentering",
        dest="l1_use_recentering",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable L1 per-branch ellipse re-centering before rasterization.",
    )


def _add_palagyi_kuba_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--pk-mode",
        dest="pk_mode",
        choices=("curve", "surface"),
        default="curve",
        help="Palagyi-Kuba thinning mode.",
    )
    run_parser.add_argument(
        "--pk-binarize-threshold",
        dest="pk_binarize_threshold",
        type=float,
        default=0.5,
        help="Palagyi-Kuba threshold used to convert non-binary inputs to foreground.",
    )
    run_parser.add_argument(
        "--pk-max-cycles",
        dest="pk_max_cycles",
        type=int,
        default=None,
        help="Optional Palagyi-Kuba full 12-subiteration cycle cap.",
    )


def _add_flux_run_arguments(run_parser: argparse.ArgumentParser) -> None:
    run_parser.add_argument(
        "--flux-threshold",
        dest="flux_threshold",
        type=float,
        default=0.0,
        help="Flux AOF threshold used to preserve endpoint voxels.",
    )
    run_parser.add_argument(
        "--flux-sigma",
        dest="flux_sigma",
        type=float,
        default=0.5,
        help="Flux Gaussian smoothing sigma for the signed-distance image.",
    )
    run_parser.add_argument(
        "--flux-sigma-unit",
        dest="flux_sigma_unit",
        choices=("physical", "voxels"),
        default="physical",
        help="Interpret --flux-sigma in NIfTI physical units or voxel units.",
    )


_RUN_ARGUMENT_HELPERS = {
    "flux": _add_flux_run_arguments,
    "l1_skeleton": _add_l1_skeleton_run_arguments,
    "laplacian": _add_laplacian_run_arguments,
    "laplskel": _add_laplskel_run_arguments,
    "lee94": _add_lee94_run_arguments,
    "mcp": _add_mcp_run_arguments,
    "palagyi_kuba": _add_palagyi_kuba_run_arguments,
}


def _add_run_backend_arguments(run_parser: argparse.ArgumentParser, algorithm: str | None) -> None:
    if algorithm is None:
        return
    helper = _RUN_ARGUMENT_HELPERS.get(algorithm)
    if helper is not None:
        helper(run_parser)


def _selected_run_algorithm(argv: Sequence[str] | None) -> str | None:
    """Return the requested run algorithm before argparse handles --help."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens or tokens[0] != "run":
        return None

    for index, token in enumerate(tokens[1:], start=1):
        if token == "--":
            return None
        if token == "--algorithm":
            return tokens[index + 1] if index + 1 < len(tokens) else None
        if token.startswith("--algorithm="):
            return token.split("=", 1)[1]
    return None


def build_parser(run_algorithm: str | None = None) -> argparse.ArgumentParser:
    """Build the top-level CLI parser."""
    parser = _SkelHubArgumentParser(prog="skelhub", description="Unified skeletonization framework CLI.")
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        parser_class=_SkelHubArgumentParser,
    )

    run_parser = subparsers.add_parser("run", help="Run a skeletonization backend.")
    _add_run_common_arguments(run_parser)
    _add_run_backend_arguments(run_parser, run_algorithm)
    _add_run_verbose_argument(run_parser)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a predicted skeleton against a reference.")
    eval_parser.add_argument(
        "--pred",
        required=True,
        help="Predicted skeleton: a NIfTI (.nii/.nii.gz) or a GraphML (.graphml). Must match --ref.",
    )
    eval_parser.add_argument(
        "--ref",
        required=True,
        help="Reference skeleton: a NIfTI (.nii/.nii.gz) or a GraphML (.graphml). Must match --pred.",
    )
    eval_parser.add_argument(
        "-b",
        "--buffer-radius",
        required=True,
        type=float,
        nargs="+",
        metavar="RADIUS",
        help=(
            "One or more geometry tolerances, each reported separately; the first is primary. "
            "Zero means exact voxel-centre matching (NIfTI) or exact contact (GraphML)."
        ),
    )
    eval_parser.add_argument(
        "--buffer-radius-unit",
        choices=("voxels", "um"),
        default="voxels",
        help=(
            "Unit for --buffer-radius. 'voxels' is converted to um and needs isotropic spacing "
            "(of the coordinate image for GraphML); use 'um' on anisotropic grids."
        ),
    )
    eval_parser.add_argument(
        "--foreground",
        default=None,
        help=(
            "Optional shared binary foreground mask NIfTI on the skeletons' grid. Adds the foreground "
            "EDT-sum agreement; without it that metric is not computed. NIfTI inputs only."
        ),
    )
    eval_parser.add_argument(
        "--coordinate-image",
        default=None,
        help=(
            "GraphML only, required there: the NIfTI whose voxel grid both graphs' voxel_pos and "
            "centerline_voxel_points refer to (e.g. the original image). Only its header is read."
        ),
    )
    eval_parser.add_argument(
        "--sample-step-um",
        type=float,
        default=None,
        metavar="UM",
        help=(
            "GraphML only: maximum curve-sampling interval in um (positive, finite). "
            "Default: 0.1 x the coordinate image's smallest voxel spacing."
        ),
    )
    for role, name in (
        ("pred", "--pred"),
        ("ref", "--ref"),
        ("foreground", "--foreground"),
        ("coordinate", "--coordinate-image"),
    ):
        eval_parser.add_argument(
            f"--{role}-spatial-unit",
            choices=SELECTABLE_SPATIAL_UNITS,
            default=None,
            help=(
                f"Unit of the stored spacing/affine values in {name}, used only when its header unit is "
                "'unknown'. It labels the existing numbers; it does not set new spacing "
                "and cannot override a known header unit. Separate from --buffer-radius-unit."
            ),
        )
    eval_parser.add_argument(
        "--json-output",
        help="Optional path to write a structured JSON evaluation report.",
    )
    eval_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Emit progress logs and a detailed terminal report.",
    )

    graphgen_parser = subparsers.add_parser(
        "graphgen",
        help="Generate a Voreen-style proto-graph GraphML file from a skeleton NIfTI.",
    )
    graphgen_parser.add_argument("-i", "--input", required=True, help="Path to the input skeleton NIfTI.")
    graphgen_parser.add_argument("-o", "--output", required=True, help="Path to the output GraphML file.")
    graphgen_parser.add_argument("--verbose", action="store_true", help="Emit graph generation progress logs.")

    feature_parser = subparsers.add_parser(
        "feature",
        help="Extract Voreen-style vessel branch features into edge and node CSV files.",
    )
    feature_parser.add_argument("--foreground", required=True, help="Path to the binary vessel foreground NIfTI.")
    feature_parser.add_argument("--skeleton", required=True, help="Path to the binary vessel skeleton NIfTI.")
    feature_parser.add_argument("--graph", required=True, help="Path to graphgen or Laplacian GraphML.")
    feature_parser.add_argument("--edge-output", required=True, help="Path to the edge feature CSV output.")
    feature_parser.add_argument("--node-output", required=True, help="Path to the node position CSV output.")
    feature_parser.add_argument(
        "-s",
        "--sampling",
        type=float,
        default=None,
        help=(
            "Maximum spacing in voxels (> 0) of radius samples along centerline_voxel_points; "
            "default 1. Not allowed for graphs that only provide centerline_voxels."
        ),
    )
    feature_parser.add_argument("--verbose", action="store_true", help="Emit feature extraction progress logs.")

    graphviz_parser = subparsers.add_parser(
        "graphviz",
        help="Open a 3D PyVista viewer for GraphML vessel graphs or binary NIfTI volumes.",
    )
    graphviz_parser.add_argument(
        "-i",
        "--input",
        help="Optional path to an input GraphML or binary NIfTI file. If omitted, the viewer opens empty.",
    )
    graphviz_parser.add_argument(
        "--edge_thickness",
        type=float,
        default=1.0,
        help="Rendered edge thickness in the 3D viewer.",
    )
    graphviz_parser.add_argument(
        "--node_size",
        type=float,
        default=2.5,
        help="Rendered node size in the 3D viewer.",
    )
    graphviz_parser.add_argument(
        "--edge_geometry",
        choices=("straight", "continuous", "voxel"),
        default="straight",
        help="GraphML edge geometry: straight endpoints, continuous float centreline, or voxel-centre path.",
    )

    subparsers.add_parser("gui", help="Open the standalone Graph Tools window.")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser(run_algorithm=_selected_run_algorithm(argv))
    args = parser.parse_args(argv)

    if args.command == "run":
        # Check the options before reading the input, so bad options fail fast.
        try:
            get_backend(args.algorithm).build_config(args)
        except ValueError as exc:
            parser.exit(status=2, message=f"skelhub run: error: {exc}\n")
        result = run_algorithm_from_path(
            algorithm=args.algorithm,
            input_path=args.input,
            output_path=args.output,
            config=args,
            log=print if args.verbose else None,
        )
        if args.verbose:
            print(
                f"framework run complete: algorithm={result.algorithm_name}, "
                f"output_voxels={int((result.skeleton > 0).sum())}"
            )
        return 0

    if args.command == "evaluate":
        if args.foreground_spatial_unit is not None and args.foreground is None:
            parser.exit(status=2, message="skelhub evaluate: error: --foreground-spatial-unit requires --foreground.\n")
        if args.coordinate_spatial_unit is not None and args.coordinate_image is None:
            parser.exit(
                status=2,
                message="skelhub evaluate: error: --coordinate-spatial-unit requires --coordinate-image.\n",
            )
        try:
            result = evaluate_prediction_path(
                args.pred,
                args.ref,
                buffer_radius=args.buffer_radius,
                buffer_radius_unit=args.buffer_radius_unit,
                pred_spatial_unit=args.pred_spatial_unit,
                ref_spatial_unit=args.ref_spatial_unit,
                foreground_path=args.foreground,
                foreground_spatial_unit=args.foreground_spatial_unit,
                coordinate_image_path=args.coordinate_image,
                coordinate_spatial_unit=args.coordinate_spatial_unit,
                sample_step_um=args.sample_step_um,
                log=print if args.verbose else None,
            )
            print(format_evaluation_report(result, verbose=args.verbose))
            if args.json_output:
                json_path = write_evaluation_json(result, Path(args.json_output))
                if args.verbose:
                    print(f"JSON report written to {json_path}")
            return 0
        except (FileNotFoundError, OSError, ValueError) as exc:
            parser.exit(status=2, message=f"skelhub evaluate: error: {exc}\n")

    if args.command == "graphgen":
        try:
            graph = generate_graphml_from_skeleton_path(
                args.input,
                args.output,
                log=print if args.verbose else None,
            )
            if args.verbose:
                print(
                    f"graphgen complete: nodes={len(graph.nodes)}, "
                    f"edges={len(graph.edges)}, output={args.output}"
                )
            return 0
        except (FileNotFoundError, OSError, ValueError) as exc:
            parser.exit(status=2, message=f"skelhub graphgen: error: {exc}\n")

    if args.command == "feature":
        try:
            result = extract_features_from_paths(
                args.foreground,
                args.skeleton,
                args.graph,
                args.edge_output,
                args.node_output,
                sampling_step=args.sampling,
                log=print if args.verbose else None,
            )
            geometry = f"geometry={result.geometry_attribute}"
            if result.sampling_step is not None:
                geometry += f", sampling={result.sampling_step:g} voxel"
            print(
                f"feature extraction complete: edges={len(result.edges)}, "
                f"nodes={len(result.nodes)}, unit={result.physical_unit}, {geometry}"
            )
            return 0
        except (FileNotFoundError, OSError, ValueError) as exc:
            parser.exit(status=2, message=f"skelhub feature: error: {exc}\n")

    if args.command == "graphviz":
        try:
            return launch_graph_viewer_from_path(
                args.input,
                edge_thickness=args.edge_thickness,
                node_size=args.node_size,
                edge_geometry=args.edge_geometry,
            )
        except GraphVisualizationError as exc:
            parser.exit(status=2, message=f"skelhub graphviz: error: {exc}\n")

    if args.command == "gui":
        try:
            from skelhub.gui.app import launch
        except ImportError as exc:
            parser.exit(status=2, message=f"skelhub gui: install the GUI dependencies with 'pip install skelhub[gui]' ({exc})\n")
        return launch()

    parser.error(f"Unsupported command: {args.command}")
    return 2
