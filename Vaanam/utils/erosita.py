"""
Helpers for eROSITA instrument response files.

:func:`make_erOSITA_rsp` combines an RMF and an ARF file into a single RSP file.
"""

import gzip
import shutil
import struct
import numpy as np

__all__ = ['make_erOSITA_rsp']

def _parse_fits_value(card):
    if card[8:10] != "= ":
        return None, None
    key = card[:8].strip()
    val = card[10:80].split("/")[0].strip()
    return key, val


def _read_header_and_datainfo(fobj):
    cards = []

    while True:
        block = fobj.read(2880)
        if not block:
            return None

        for i in range(0, 2880, 80):
            card = block[i:i+80].decode("ascii", "replace")
            cards.append(card)
            if card.startswith("END"):
                break
        else:
            continue
        break

    header_end = fobj.tell()

    hdr = {}
    for card in cards:
        key, val = _parse_fits_value(card)
        if key is not None:
            hdr[key] = val

    xtension = hdr.get("XTENSION", "").strip("' ")
    naxis = int(hdr.get("NAXIS", "0"))

    if xtension == "BINTABLE":
        naxis1 = int(hdr["NAXIS1"])
        naxis2 = int(hdr["NAXIS2"])
        pcount = int(hdr.get("PCOUNT", "0"))
        gcount = int(hdr.get("GCOUNT", "1"))
        data_size = (naxis1 * naxis2 + pcount) * gcount
    else:
        bitpix = int(hdr.get("BITPIX", "8"))
        if naxis == 0:
            data_size = 0
        else:
            dims = 1
            for j in range(1, naxis + 1):
                dims *= int(hdr[f"NAXIS{j}"])
            data_size = dims * abs(bitpix) // 8

    pad = (2880 - (data_size % 2880)) % 2880

    return {
        "header": hdr,
        "header_end": header_end,
        "data_size": data_size,
        "pad": pad,
    }


def _read_arf_specresp(arf_file):
    with gzip.open(arf_file, "rb") as f:
        # Primary HDU
        info = _read_header_and_datainfo(f)
        f.seek(info["data_size"] + info["pad"], 1)

        # SPECRESP extension
        info = _read_header_and_datainfo(f)
        hdr = info["header"]

        extname = hdr.get("EXTNAME", "").strip("' ")
        if extname != "SPECRESP":
            raise ValueError(f"Expected SPECRESP extension, got {extname!r}")

        naxis1 = int(hdr["NAXIS1"])
        naxis2 = int(hdr["NAXIS2"])

        table = f.read(naxis1 * naxis2)

    energ_lo = np.empty(naxis2, dtype=np.float32)
    energ_hi = np.empty(naxis2, dtype=np.float32)
    specresp = np.empty(naxis2, dtype=np.float32)

    for i in range(naxis2):
        row = table[i*naxis1:(i+1)*naxis1]
        energ_lo[i], energ_hi[i], specresp[i] = struct.unpack(">fff", row[:12])

    return energ_lo, energ_hi, specresp


def make_erOSITA_rsp(rmf_file, arf_file, rsp_file=None, gzip_output=False):
    """
    Create an eROSITA RSP file by multiplying each RMF MATRIX row by
    the matching ARF SPECRESP value, while preserving the original
    variable-length FITS table structure.

    Parameters
    ----------
    rmf_file : str
        Path to input RMF (.fits.gz).
    arf_file : str
        Path to input ARF (.fits.gz).
    rsp_file : str or None
        Output path. If None, derived from rmf_file by replacing rmf->rsp
        and writing an uncompressed .fits file.
    gzip_output : bool
        If True, also write rsp_file + ".gz".
    """
    if rsp_file is None:
        rsp_file = rmf_file.replace("_rmf_", "_rsp_").replace(".fits.gz", ".fits")
        if rsp_file == rmf_file:
            rsp_file = rmf_file.replace("rmf", "rsp").replace(".fits.gz", ".fits")

    # Copy compressed RMF to editable uncompressed FITS
    with gzip.open(rmf_file, "rb") as fin, open(rsp_file, "wb") as fout:
        shutil.copyfileobj(fin, fout)

    arf_elo, arf_ehi, specresp = _read_arf_specresp(arf_file)

    with open(rsp_file, "r+b") as f:
        while True:
            info = _read_header_and_datainfo(f)
            if info is None:
                raise RuntimeError("Could not find MATRIX extension in RMF")

            hdr = info["header"]
            extname = hdr.get("EXTNAME", "").strip("' ")

            if hdr.get("XTENSION", "").strip("' ") == "BINTABLE" and extname == "MATRIX":
                naxis1 = int(hdr["NAXIS1"])
                naxis2 = int(hdr["NAXIS2"])
                pcount = int(hdr["PCOUNT"])

                if naxis2 != len(specresp):
                    raise ValueError(
                        f"Row mismatch: RMF MATRIX has {naxis2} rows, "
                        f"ARF SPECRESP has {len(specresp)} rows"
                    )

                table_start = info["header_end"]
                heap_start = table_start + naxis1 * naxis2

                # Check energy alignment
                for i in range(naxis2):
                    row_off = table_start + i * naxis1
                    f.seek(row_off)
                    row = f.read(8)
                    rmf_elo, rmf_ehi = struct.unpack(">ff", row)

                    if not np.isclose(rmf_elo, arf_elo[i], rtol=0, atol=1e-6):
                        raise ValueError(f"ENERG_LO mismatch at row {i}: {rmf_elo} vs {arf_elo[i]}")
                    if not np.isclose(rmf_ehi, arf_ehi[i], rtol=0, atol=1e-6):
                        raise ValueError(f"ENERG_HI mismatch at row {i}: {rmf_ehi} vs {arf_ehi[i]}")

                # Patch MATRIX heap values in place.
                # Column layout in this RMF is:
                # ENERG_LO (4), ENERG_HI (4), N_GRP (2), F_CHAN (8), N_CHAN (8), MATRIX (8)
                # so MATRIX descriptor starts at byte offset 26 within each row.
                for i in range(naxis2):
                    desc_off = table_start + i * naxis1 + 26
                    f.seek(desc_off)
                    count, offset = struct.unpack(">ii", f.read(8))

                    vec_off = heap_start + offset
                    f.seek(vec_off)
                    raw = f.read(4 * count)

                    arr = np.frombuffer(raw, dtype=">f4").astype(np.float32)
                    arr *= specresp[i]

                    f.seek(vec_off)
                    f.write(arr.astype(">f4").tobytes())

                break

            # Skip this HDU's data and continue
            f.seek(info["data_size"] + info["pad"], 1)

    if gzip_output:
        rsp_gz = rsp_file + ".gz"
        with open(rsp_file, "rb") as fin, gzip.open(rsp_gz, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        return rsp_file, rsp_gz

    return rsp_file