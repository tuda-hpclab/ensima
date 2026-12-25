"""
Reads and preprocesses 3D point cloud coordinates of part geometries.

``read_geometry()`` reads any supported format (OpenForm ``.t52``, point
tables, NumPy, STL, OBJ); ``read_coordinates_from_file()`` is the OpenForm
``.t52`` reader.

Author: Ahmad Tarraf
Copyright (c) 2025-2026 TU Darmstadt, Germany
Version: 0.0.1
Date: May 2026

Licensed under the BSD 3-Clause License.
For more information, see the LICENSE file in the project root:
https://github.com/tuda-hpclab/ensima/blob/main/LICENSE
"""

import os
import re
import struct

import numpy as np

from ensima.classes.logger import Logger


def read_coordinates_from_file(filename, log_level="INFO", prefix="ReadCoords"):
    logger = Logger(__name__, level=log_level, prefix=prefix).get()
    coordinates = []
    in_geometry = False
    in_begin = False

    with open(filename) as file:
        for line in file:
            stripped = line.strip()

            # sometimes strange spaces appear between these strings, better check it this way
            if "BEGINN" in stripped.upper() and (
                "STEMPEL" in stripped.upper()
                or "BINDER" in stripped.upper()
                or "PART" in stripped.upper()
            ):
                in_begin = True
                logger.debug("BEGINN STEMPEL/BINDER found.")
                continue

            if not in_begin:
                continue

            if stripped == "KNOTENGEOMETRIE":
                in_geometry = True
                logger.debug("KNOTENGEOMETRIE section started.")
                continue
            elif stripped.startswith("LISTENGESTEUERT"):
                continue
            elif stripped.upper() in {"ENDE STEMPEL", "INZIDENZTAFEL", "ENDE BINDER"}:
                logger.debug(f"Terminating at: {stripped}")
                break
            elif in_geometry:
                if stripped == "":
                    continue
                parts = stripped.split(",")
                if len(parts) >= 4:
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        z = float(parts[3])
                        coordinates.append([x, y, z])
                    except ValueError as e:
                        logger.warning(
                            f"Skipping malformed line: '{line.strip()}'. Reason: {e}"
                        )
                        continue

    coords_array = np.array(coordinates)
    logger.info(f"Parsed {len(coordinates)} coordinates from {filename}")
    return coords_array


# --------------------------------------------------------------------------- #
# Generic geometry input (any simulation tool)
# --------------------------------------------------------------------------- #
GEOMETRY_FORMATS = (".t52", ".csv", ".xyz", ".txt", ".dat", ".npy", ".stl", ".obj")


def read_geometry(source, log_level="INFO", prefix="ReadGeometry") -> np.ndarray:
    """
    Read the geometry of a part as an ``(N, 3)`` point cloud.

    ``source`` is either an array of shape ``(N, 3)`` (or ``(N, 2)``, padded
    with z = 0), or a path to a file in one of these formats, chosen by the
    file extension:

    * ``.t52``: OpenForm geometry (nodes of the punch/binder/part block)
    * ``.csv``, ``.xyz``, ``.txt``, ``.dat``: one point per line, with x, y and
      optionally z separated by commas, semicolons or white space; header and
      comment lines (``#``, ``$``, ``//``) are skipped
    * ``.npy``: NumPy array of shape ``(N, 2)`` or ``(N, 3)``
    * ``.stl``: ASCII or binary STL; the unique triangle vertices are used
    * ``.obj``: Wavefront OBJ; the ``v`` vertices are used

    Simulation tools with another format override
    ``BaseSimulation.read_geometry()`` instead.

    Returns:
        np.ndarray of shape ``(N, 3)``; empty (shape ``(0, 3)``) if the file
        holds no points.

    Raises:
        ValueError: for an unknown file extension or an array of the wrong shape.
    """
    logger = Logger(__name__, level=log_level, prefix=prefix).get()
    if isinstance(source, np.ndarray) or isinstance(source, (list, tuple)):
        return _as_points(np.asarray(source, dtype=float), "array")

    path = str(source)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".t52":
        coords = read_coordinates_from_file(path, log_level=log_level)
    elif ext in (".csv", ".xyz", ".txt", ".dat"):
        coords = _read_point_table(path)
    elif ext == ".npy":
        coords = np.load(path)
    elif ext == ".stl":
        coords = _read_stl(path)
    elif ext == ".obj":
        coords = _read_obj(path)
    else:
        raise ValueError(
            f"Unknown geometry format '{ext}' of {path}; use one of "
            f"{', '.join(GEOMETRY_FORMATS)} or override BaseSimulation.read_geometry()"
        )
    coords = _as_points(np.asarray(coords, dtype=float), path)
    logger.info(f"Read {len(coords)} points from {path}")
    return coords


def _as_points(coords: np.ndarray, name: str) -> np.ndarray:
    """Check the shape of a point array and pad 2D points with z = 0."""
    if coords.size == 0:
        return np.empty((0, 3))
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError(
            f"Geometry {name} must have shape (N, 2) or (N, 3), got {coords.shape}"
        )
    if coords.shape[1] == 2:
        coords = np.column_stack([coords, np.zeros(len(coords))])
    return coords


_SEPARATORS = re.compile(r"[,;\s]+")


def _read_point_table(path: str) -> np.ndarray:
    points = []
    with open(path) as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "$", "//")):
                continue
            values = [v for v in _SEPARATORS.split(stripped) if v]
            try:
                numbers = [float(v) for v in values[:3]]
            except ValueError:
                continue  # header line such as "x, y, z"
            if len(numbers) >= 2:
                points.append(numbers if len(numbers) == 3 else numbers + [0.0])
    return np.array(points)


def _read_stl(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data = f.read()
    # binary STL: 80-byte header, uint32 count, 50 bytes per triangle
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n:
            tri = np.frombuffer(
                data,
                dtype=np.dtype(
                    [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]
                ),
                count=n,
                offset=84,
            )
            return _unique_rows(tri["v"].reshape(-1, 3).astype(float))
    points = [
        [float(v) for v in line.split()[1:4]]
        for line in data.decode(errors="replace").splitlines()
        if line.strip().startswith("vertex")
    ]
    return _unique_rows(np.array(points)) if points else np.empty((0, 3))


def _unique_rows(points: np.ndarray) -> np.ndarray:
    """Drop repeated points (shared triangle vertices), keeping the file order."""
    _, first = np.unique(points, axis=0, return_index=True)
    return points[np.sort(first)]


def _read_obj(path: str) -> np.ndarray:
    with open(path) as f:
        points = [
            [float(v) for v in line.split()[1:4]] for line in f if line.startswith("v ")
        ]
    return np.array(points)


def compute_bounding_box_dimensions(coords):
    """
    Compute dimensions (a, b, h) of an axis-aligned bounding box from 3D coordinates.

    Args:
        coords (np.ndarray): Array of shape (N, 3) containing x, y, z coordinates.

    Returns:
        a, b, h (float): Dimensions of the bounding box, rounded to two decimal places.

    Raises:
        ValueError: If the input array is not 2D with 3 columns or is empty.
    """
    import numpy as np

    if not isinstance(coords, np.ndarray):
        raise TypeError("Input must be a NumPy array.")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3), got {coords.shape}")
    if coords.shape[0] == 0:
        raise ValueError("Coordinate array is empty.")

    x_min, y_min, z_min = np.min(coords, axis=0)
    x_max, y_max, z_max = np.max(coords, axis=0)

    a = round(x_max - x_min, 2)  # length along x
    b = round(y_max - y_min, 2)  # length along y
    h = round(z_max - z_min, 2)  # height (z)

    return a, b, h


def extract_points_for_parts(
    parts, log_level="INFO", prefix="ReadCoords"
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, str]]:
    """Extracts 3D coordinate points from files for a list of parts.

    This function reads coordinate data from specified file paths for each part
    and logs the process. It extracts the x, y, and z components of the coordinates
    and stores them in a list along with the part name.

    Args:
        parts (list[tuple[str, str]]): A list of tuples where each tuple contains:
            - part (str): The name of the part.
            - path (str): Geometry file (any format of ``read_geometry()``)
              or an (N, 3) array.
        log_level (str, optional): Logging level. Defaults to "INFO".
        prefix (str, optional): Prefix for log messages. Defaults to "ReadCoords".

    Returns:
        list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, str]]:
        A list of tuples containing x, y, z coordinate arrays and the part name
        for each part that had coordinate data.
    """
    logger = Logger(__name__, level=log_level, prefix=prefix).get()
    points = []
    for part, path in parts:
        logger.info(f"Extracting points for {part}")
        coords = read_geometry(path, log_level=log_level)
        if len(coords) > 0:
            x = coords[:, 0]
            y = coords[:, 1]
            z = coords[:, 2]
            points.append((x, y, z, part))
        else:
            logger.warning(f"No coordinates found for {part}")

    return points


def uniform_vector(x, y, z, n=1024, mode="upsample"):
    """
    Adjust a point cloud to have exactly n points.

    Args:
        x, y, z: Arrays of coordinates.
        n: Target number of points.
        mode: How to adjust points:
            - "upsample": repeat points if len < n
            - "downsample": randomly sample points if len > n

    Returns:
        pc: (n, 3) array of points.
    """
    vector = np.vstack([x, y, z]).T
    num_points = len(vector)

    if mode == "upsample":
        if num_points < n:
            # repeat deterministically
            repeats = n // num_points
            remainder = n % num_points
            pc = np.vstack([vector] * repeats + [vector[:remainder]])
        else:
            # downsample randomly to exactly n
            idx = np.random.choice(num_points, n, replace=False)
            pc = vector[idx]

    elif mode == "downsample":
        if num_points > n:
            # downsample randomly to exactly n
            idx = np.random.choice(num_points, n, replace=False)
            pc = vector[idx]
        else:
            # upsample randomly with replacement to exactly n
            idx = np.random.choice(num_points, n, replace=True)
            pc = vector[idx]
    else:
        raise ValueError(f"Invalid mode: {mode}, choose 'upsample' or 'downsample'")

    return pc


def preprocess_point_cloud(pc: np.ndarray, rotate: bool = False) -> np.ndarray:
    """
    Preprocess a point cloud by centering and optionally applying a random rotation.

    Args:
        pc: (N, 3) array of points.
        rotate: If True, apply a random rotation around the Z-axis.

    Returns:
        pc: Preprocessed (N, 3) point cloud array.
    """
    # -------------------------------
    # Centering to remove translation offsets
    # -------------------------------
    pc = pc - pc.mean(axis=0)

    # -------------------------------
    # Optional random rotation for rotation invariance
    # -------------------------------
    if rotate:
        theta = np.random.uniform(0, 2 * np.pi)
        rotation_matrix = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ]
        )
        pc = pc @ rotation_matrix.T

    return pc


if __name__ == "__main__":
    path = "/d/github/ENSIMA/artifacts/paper/TCO-Benchmark/PartType_04/Einleger.t52"
    coords = read_coordinates_from_file(path, log_level="DEBUG")
    a, b, h = compute_bounding_box_dimensions(coords)
    logger = Logger(__name__).get()
    logger.debug(f"Dimensions: a={a}, b={b}, h={h}")
