"""
Readers for Rockstar halo catalogs.

:func:`load_rockstar_halos` loads an ASCII Rockstar catalog as a structured array, and
:func:`process_rockstar_halos` converts it to the compact standard lightcone catalog format.
"""

import numpy as np

__all__ = ["load_rockstar_halos", "process_rockstar_halos"]


_DEFAULT_SAVE_COLS = ("r_s", "Vmax", "M500c", "Mvir", "M2500c", "M200c")
_FIELD_ALIASES     = {"r_s": "Rs", "rs": "Rs"}


def _mangle_duplicate_names(names):
    """Return field names with duplicate occurrences renamed as name_1, name_2, ..."""
    counts = {}
    out = []
    for name in names:
        if name not in counts:
            counts[name] = 0
            out.append(name)
        else:
            counts[name] += 1
            out.append(f"{name}_{counts[name]}")
    return out


def _read_rockstar_header(filename):
    """Read the Rockstar column-name header from an ASCII halo catalog."""
    with open(filename, "r") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped.startswith("#"):
                break

            tokens = stripped.lstrip("#").strip().split()
            if len(tokens) > 1 and tokens[0] == "ID" and tokens[1] == "DescID":
                return _mangle_duplicate_names(tokens)

    raise ValueError(
        "Could not find the Rockstar column header. Expected a line like "
        "'#ID DescID M200c ... PID'."
    )


def _first_data_tokens(filename):
    """Return tokens from the first non-comment, non-empty data row."""
    with open(filename, "r") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            return stripped.split()

    raise ValueError(f"No data rows found in Rockstar catalog {filename!r}.")


def _token_is_int_like(token):
    """True for ordinary integer tokens such as '12' or '-1'."""
    try:
        int(token, 10)
    except ValueError:
        return False
    return True


def _infer_dtype_from_first_row(names, tokens):
    """
    Infer a simple structured dtype from one data row.

    This intentionally does *not* do expensive whole-file inference. Integer-like
    columns are stored as int64 and everything else is stored as float64.
    """
    if len(tokens) != len(names):
        raise ValueError(
            f"Rockstar header has {len(names)} columns but the first data row "
            f"has {len(tokens)} entries."
        )

    formats = [np.int64 if _token_is_int_like(tok) else np.float64 for tok in tokens]
    return np.dtype(list(zip(names, formats)))


def _structured_view_from_matrix(data, names):
    """Return a named structured view of a dense 2D loadtxt array."""
    data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] != len(names):
        raise ValueError(
            f"Expected {len(names)} columns from Rockstar header, got "
            f"{data.shape[1]} columns from np.loadtxt."
        )

    data = np.ascontiguousarray(data)
    dtype = np.dtype([(name, data.dtype) for name in names])
    return data.view(dtype).reshape(data.shape[0])


def load_rockstar_halos(filename, *, dtype="auto", preserve_ints=True):
    r"""
    Load an ASCII Rockstar halo catalog as a structured NumPy array.

    This uses ``np.loadtxt`` rather than ``np.genfromtxt``. The Rockstar header
    provides the column names, so by default this function only reads the first
    data row to infer a cheap dtype, then parses the full file with that explicit
    dtype. This avoids ``genfromtxt``'s slow missing-value handling and whole-file
    type inference.

    Parameters
    ----------
    filename : str or path-like
        Path to the Rockstar halo catalog.
    dtype : {"auto", None, numpy dtype}, optional
        If ``"auto"`` or ``None``, infer the dtype from the first data row only:
        integer-looking columns become ``int64`` and all other columns become
        ``float64``. If a scalar dtype like ``np.float64`` is supplied, every
        Rockstar column is loaded with that dtype. If a full structured dtype is
        supplied, it is passed directly to ``np.loadtxt``.
    preserve_ints : bool, optional
        Only used when ``dtype`` is ``"auto"`` or ``None``. If True, integer-like
        columns such as ``ID``, ``DescID``, ``Np``, and ``PID`` are loaded as
        ``int64``. If False, the full catalog is loaded as a dense ``float64``
        matrix and returned as a structured *view*, which is usually fastest but
        can lose exact precision for very large integer IDs.

    Returns
    -------
    halos : numpy.ndarray
        Structured array containing every column in the Rockstar file. Duplicate
        column names are preserved by appending suffixes: for example, if the
        header contains two ``M200c`` columns, the second becomes ``M200c_1``.
    """
    names = _read_rockstar_header(filename)

    if dtype is None:
        dtype = "auto"

    # Fastest mode: one homogeneous loadtxt call, then a cheap structured view.
    # This is useful when exact integer IDs are not needed downstream.
    if isinstance(dtype, str) and dtype.lower() == "auto" and not preserve_ints:
        data = np.loadtxt(filename, comments="#", dtype=np.float64, ndmin=2)
        return _structured_view_from_matrix(data, names)

    # Default mode: infer from a single row, not from the whole file.
    if isinstance(dtype, str) and dtype.lower() == "auto":
        tokens = _first_data_tokens(filename)
        dtype = _infer_dtype_from_first_row(names, tokens)
    else:
        dtype = np.dtype(dtype)
        if dtype.names is None:
            data = np.loadtxt(filename, comments="#", dtype=dtype, ndmin=2)
            return _structured_view_from_matrix(data, names)

    halos = np.loadtxt(filename, comments="#", dtype=dtype)
    return np.atleast_1d(halos)

def _require_structured_array(halos):
    halos = np.asarray(halos)
    if halos.dtype.names is None:
        raise TypeError(
            "halos must be a structured NumPy array with named Rockstar fields. "
            "Use load_rockstar_halos(...) for the ASCII Rockstar catalog."
        )
    return np.atleast_1d(halos)


def _resolve_field(dtype_names, requested):
    """Resolve a requested field name, allowing aliases and case-insensitive fallback."""
    requested = str(requested)

    if requested in dtype_names:
        return requested

    aliased = _FIELD_ALIASES.get(requested, _FIELD_ALIASES.get(requested.lower()))
    if aliased in dtype_names:
        return aliased

    lower_map = {name.lower(): name for name in dtype_names}
    key = requested.lower()
    if key in lower_map:
        return lower_map[key]

    if aliased is not None and aliased.lower() in lower_map:
        return lower_map[aliased.lower()]

    raise KeyError(
        f"Field {requested!r} not found in halo catalog. "
        f"Available fields include: {', '.join(dtype_names[:20])}"
        + (" ..." if len(dtype_names) > 20 else "")
    )


def _normalize_save_cols(save_cols):
    """
    Normalize save_cols.

    Returns
    -------
    all_columns : bool
        Whether to preserve every input column.
    save_cols : tuple[str]
        Requested additional columns, excluding the reserved standard aliases.
    """
    if save_cols is None:
        save_cols = _DEFAULT_SAVE_COLS

    if isinstance(save_cols, str):
        if save_cols.lower() == "all":
            return True, ()
        save_cols = (save_cols,)

    reserved = {"x", "y", "z", "m"}
    out = []
    seen = set()
    for col in save_cols:
        col = str(col)
        if col.lower() in reserved:
            continue
        if col not in seen:
            out.append(col)
            seen.add(col)
    return False, tuple(out)


def _copy_field_name(requested, src, existing_names):
    """
    Choose the output name for a saved source column.

    Friendly aliases such as ``r_s`` are kept as requested. Ordinary Rockstar
    fields are saved under their source name, preserving the catalog spelling.
    """
    if requested in _FIELD_ALIASES or requested.lower() in _FIELD_ALIASES:
        return requested

    # If the requested name differs only by case, use the actual input name.
    return src


def process_rockstar_halos(
    halos,
    h,
    *,
    mass_col="M200c",
    x_col="X",
    y_col="Y",
    z_col="Z",
    save_cols=None,
):
    r"""
    Convert a Rockstar halo catalog to a compact standard lightcone catalog.

    The returned catalog always contains explicit lowercase ``x``, ``y``, ``z``
    aliases and an explicit ``M`` alias. To keep output arrays small, only the
    additional Rockstar fields listed in ``save_cols`` are also saved.

    Parameters
    ----------
    halos : structured array
        Rockstar halo catalog. This may be the output of ``load_rockstar_halos``
        or any structured array with named Rockstar columns.
    h : float
        Dimensionless Hubble parameter. Rockstar masses are in ``Msun / h``;
        the added ``M`` field is converted to ``Msun`` by dividing by ``h``.
    mass_col : str, optional
        Rockstar mass column to use for the added ``M`` field. The default is
        ``"M200c"``. If the ASCII file has duplicate column names and was loaded
        with ``load_rockstar_halos``, duplicates are suffixed as ``_1``, ``_2``,
        etc., so you can choose e.g. ``mass_col="M200c_1"``.
    x_col, y_col, z_col : str, optional
        Rockstar position columns to copy into lowercase ``x``, ``y``, and ``z``.
        The defaults are ``"X"``, ``"Y"``, and ``"Z"``.
    save_cols : sequence of str, str, or None, optional
        Additional Rockstar columns to retain in the final output. By default,
        this keeps ``("r_s", "Vmax", "M500c", "Mvir", "M2500c", "M200c")``.
        The friendly name ``"r_s"`` maps to Rockstar's ``"Rs"`` column and is
        saved as ``"r_s"``. Pass ``save_cols=()`` to keep only ``x``, ``y``,
        ``z``, and ``M``. Pass ``save_cols="all"`` to preserve every input
        Rockstar column, matching the older behavior.

    Returns
    -------
    Catalog : numpy.ndarray
        Structured halo catalog containing ``x``, ``y``, ``z``, ``M``, and the
        columns requested through ``save_cols``. Original Rockstar masses and
        positions in ``save_cols`` are left untouched. The added ``M`` field is
        in ``Msun``. The added ``x``, ``y``, and ``z`` fields copy the Rockstar
        positions, so for the standard Rockstar header they remain in comoving
        ``Mpc``.

    Notes
    -----
    The Rockstar header in the question states:

    * Masses are in ``Msun / h``.
    * Positions are in comoving ``Mpc``.

    Therefore only the added ``M`` field is converted here, as requested. If you
    want physical-Mpc position aliases instead, divide the returned ``x``, ``y``,
    and ``z`` fields by ``h`` in your analysis code.
    """
    halos = _require_structured_array(halos)

    if h is None or h <= 0:
        raise ValueError("h must be a positive number because M = mass_col / h.")

    names = halos.dtype.names
    mass_src = _resolve_field(names, mass_col)
    x_src = _resolve_field(names, x_col)
    y_src = _resolve_field(names, y_col)
    z_src = _resolve_field(names, z_col)
    keep_all, save_cols = _normalize_save_cols(save_cols)

    descr = [("x", np.float64), ("y", np.float64), ("z", np.float64), ("M", np.float64)]
    out_names = {"x", "y", "z", "M"}
    columns_to_copy = []

    if keep_all:
        for src in names:
            if src in out_names:
                continue
            descr.append((src, halos.dtype.fields[src][0]))
            out_names.add(src)
            columns_to_copy.append((src, src))
    else:
        for requested in save_cols:
            src = _resolve_field(names, requested)
            out_name = _copy_field_name(requested, src, out_names)

            if out_name in out_names:
                continue

            descr.append((out_name, halos.dtype.fields[src][0]))
            out_names.add(out_name)
            columns_to_copy.append((out_name, src))

    Catalog = np.empty(halos.shape, dtype=np.dtype(descr))

    # Add explicit standard aliases used downstream.
    Catalog["x"] = np.asarray(halos[x_src], dtype=np.float64) / float(h)
    Catalog["y"] = np.asarray(halos[y_src], dtype=np.float64) / float(h)
    Catalog["z"] = np.asarray(halos[z_src], dtype=np.float64) / float(h)

    # Rockstar masses are Msun / h. Store only the standardized M alias in Msun.
    Catalog["M"] = np.asarray(halos[mass_src], dtype=np.float64) / float(h)

    # Copy only requested additional Rockstar fields, without unit conversion.
    for out_name, src in columns_to_copy:
        Catalog[out_name] = halos[src]

    return Catalog