"""
Tests for the generic geometry input of the mixture of experts.

Covers ``read_geometry()`` (all supported file formats) and the
``BaseSimulation.read_geometry()`` hook, through a mixture-of-experts run
with the toy solver of examples/custom_simulation (no external solver needed).

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: December 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import os
import shutil
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_DIR = os.path.join(REPO_ROOT, "examples", "custom_simulation")
sys.path.insert(0, EXAMPLE_DIR)

from file_modifier import ToyFileModifier  # noqa: E402
from simulation import ToySimulation  # noqa: E402

from ensima.classes.mixture_of_experts import MoEPointNetSystem  # noqa: E402
from ensima.helpers.parse_args import parse_arguments  # noqa: E402
from ensima.helpers.read_data import read_data_type  # noqa: E402
from ensima.helpers.read_geometry import read_geometry  # noqa: E402
from ensima.optimize import main  # noqa: E402

T52 = os.path.join(
    REPO_ROOT, "artifacts", "paper", "TCO-Benchmark", "PartType_04", "Einleger.t52"
)
POINTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 2.0, 1.5]])


# --------------------------------------------------------------------------- #
# file formats
# --------------------------------------------------------------------------- #
def test_csv_with_header_and_comments(tmp_path):
    path = tmp_path / "part.csv"
    path.write_text("# exported points\nx, y, z\n0, 0, 0\n1, 0, 0.5\n0, 2, 1.5\n")
    np.testing.assert_allclose(read_geometry(str(path)), POINTS)


@pytest.mark.parametrize("ext", [".xyz", ".txt", ".dat"])
def test_whitespace_point_table(tmp_path, ext):
    path = tmp_path / f"part{ext}"
    path.write_text("".join(f"{x}  {y}\t{z}\n" for x, y, z in POINTS))
    np.testing.assert_allclose(read_geometry(str(path)), POINTS)


def test_2d_points_get_z_zero(tmp_path):
    path = tmp_path / "outline.csv"
    path.write_text("0;0\n1;0\n0;2\n")
    np.testing.assert_allclose(
        read_geometry(str(path)), [[0, 0, 0], [1, 0, 0], [0, 2, 0]]
    )


def test_npy(tmp_path):
    path = tmp_path / "part.npy"
    np.save(path, POINTS)
    np.testing.assert_allclose(read_geometry(str(path)), POINTS)


def test_ascii_stl(tmp_path):
    path = tmp_path / "part.stl"
    path.write_text(
        "solid part\n facet normal 0 0 1\n  outer loop\n"
        + "".join(f"   vertex {x} {y} {z}\n" for x, y, z in POINTS)
        + "  endloop\n endfacet\nendsolid part\n"
    )
    np.testing.assert_allclose(read_geometry(str(path)), POINTS)


def test_binary_stl(tmp_path):
    path = tmp_path / "part.stl"
    triangle = struct.pack("<3f", 0, 0, 1) + b"".join(
        struct.pack("<3f", *p) for p in POINTS
    )
    # two triangles sharing their vertices: duplicates are removed
    data = b"\0" * 80 + struct.pack("<I", 2) + (triangle + b"\0\0") * 2
    path.write_bytes(data)
    np.testing.assert_allclose(read_geometry(str(path)), POINTS)


def test_obj(tmp_path):
    path = tmp_path / "part.obj"
    path.write_text(
        "# mesh\n" + "".join(f"v {x} {y} {z}\n" for x, y, z in POINTS) + "f 1 2 3\n"
    )
    np.testing.assert_allclose(read_geometry(str(path)), POINTS)


def test_array_input():
    np.testing.assert_allclose(read_geometry(POINTS.tolist()), POINTS)
    with pytest.raises(ValueError, match="shape"):
        read_geometry(np.zeros((4, 5)))


def test_unknown_format(tmp_path):
    path = tmp_path / "part.step"
    path.write_text("ISO-10303-21;")
    with pytest.raises(ValueError, match="read_geometry"):
        read_geometry(str(path))


@pytest.mark.skipif(not os.path.exists(T52), reason="OpenForm artifact not available")
def test_t52_matches_openform_reader():
    from ensima.helpers.read_geometry import read_coordinates_from_file

    np.testing.assert_allclose(read_geometry(T52), read_coordinates_from_file(T52))


# --------------------------------------------------------------------------- #
# the read_geometry() hook in a mixture-of-experts run
# --------------------------------------------------------------------------- #
def _cloud(scale_x, scale_y, n=200, seed=0):
    """A flat rectangular point cloud."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 3))
    pts[:, 0] *= scale_x
    pts[:, 1] *= scale_y
    pts[:, 2] = 0.0
    return pts


# geometries known only to the simulation, looked up by name
GEOMETRIES = {
    "plate_a": _cloud(1.0, 1.0, seed=1),
    "plate_b": _cloud(4.0, 1.0, seed=2),
    "plate_new": _cloud(3.5, 1.0, seed=3),
    "plate": _cloud(3.5, 1.0, seed=3),  # a new part whose name is in the known ones
}
READ = []  # names read through the hook


class NamedGeometryToySimulation(ToySimulation):
    """The toy simulation, with part geometries given by name instead of files."""

    @classmethod
    def read_geometry(cls, source, log_level="INFO"):
        READ.append(source)
        return GEOMETRIES[source]


LABELED_CSV = """$---------------------------------------------------------------
$ Row Format:
$ type , param1 , param2 , output1 , output2 ,
$---------------------------------------------------------------
START
{rows}END
"""


def _toy_outputs(p1, p2):
    return (p1 - 0.7) ** 2 + (p2 - 1.1) ** 2, abs(p1 * p2 - 0.8)


def _run_moe(tmp_path, new_part):
    """Optimize ``new_part`` with a MoE over the known parts plate_a and plate_b."""
    READ.clear()
    shutil.copyfile(os.path.join(EXAMPLE_DIR, "toy.cfg"), tmp_path / f"{new_part}.cfg")
    rows = ""
    for part in ("plate_a", "plate_b"):
        for p1, p2 in [(0.2, 0.4), (1.5, 0.3), (0.8, 1.6), (1.2, 1.1), (0.4, 1.9)]:
            o1, o2 = _toy_outputs(p1, p2)
            rows += f"{part} , {p1} , {p2} , {o1:.6f} , {o2:.6f}\n"
    output = tmp_path / "results.csv"
    output.write_text(LABELED_CSV.format(rows=rows))

    args = parse_arguments(
        [
            "-j", new_part,
            "--x_fields", "param1", "param2",
            "--y_fields", "output1", "output2",
            "--user_constraints", '{"param1": [0.0, 2.0], "param2": [0.0, 2.0]}',
            "--path", str(tmp_path),
            "--output", str(output),
            "--result_folder", str(tmp_path / "results"),
            "--log_file", str(tmp_path / "ensima.log"),
            "--geometry_path", new_part,
            "--new_expert_start", "2",
            "--iterations", "3",
            "--x_space_n_samples", "100",
            "--epochs", "10",
            "--log_level", "WARNING",
        ]  # fmt: skip
    )
    main(
        args=args,
        parts=[("plate_a", "plate_a"), ("plate_b", "plate_b")],
        simulation_class=NamedGeometryToySimulation,
        file_modifier_class=ToyFileModifier,
    )
    return output


def test_moe_reads_geometry_through_simulation_hook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = _run_moe(tmp_path, "plate_new")

    # the known parts and the new part were all read through the hook
    assert {"plate_a", "plate_b", "plate_new"} <= set(READ)
    x, y, types = read_data_type(
        str(output), ["param1", "param2"], ["output1", "output2"], log_level="WARNING"
    )
    new = types == "plate_new"
    assert new.sum() == 3
    for (p1, p2), (o1, o2) in zip(x[new], y[new]):
        assert (o1, o2) == pytest.approx(_toy_outputs(p1, p2), abs=1e-5)


def test_new_part_named_like_part_of_a_known_name(tmp_path, monkeypatch):
    """
    The new part "plate" has no data, although "plate" is part of the known
    names "plate_a" and "plate_b": the MoE must not mistake their rows for
    its own and fall back to a single model.
    """
    monkeypatch.chdir(tmp_path)
    modes = []
    create_experts = MoEPointNetSystem.create_experts

    def spy(self):
        modes.append(self.mode)
        return create_experts(self)

    monkeypatch.setattr(MoEPointNetSystem, "create_experts", spy)
    output = _run_moe(tmp_path, "plate")

    assert modes and "fallback" not in modes
    _, _, types = read_data_type(
        str(output), ["param1", "param2"], ["output1", "output2"], log_level="WARNING"
    )
    assert (types == "plate").sum() == 3
