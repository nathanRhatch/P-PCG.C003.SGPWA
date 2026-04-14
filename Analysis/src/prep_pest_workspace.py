"""
prep_pest_workspace.py - Flatten upper + lower model into a single PEST directory
=================================================================================
Copies and renames all input files from the dual-directory extended model layout
into a single flat workspace with standardised lowercase naming (u_/l_ prefixes).
Rewrites .nam files and any OPEN/CLOSE references so that the workspace is
immediately runnable and ready for pyemu PstFrom.

Usage (standalone):
    python src/prep_pest_workspace.py

Usage (from another script):
    from src.prep_pest_workspace import prep_pest_workspace
    prep_pest_workspace()
"""
from pathlib import Path
import shutil
import re
import textwrap
import os 

# ---------------------------------------------------------------------------
# Rename maps  {original_filename: new_filename}
# Keys are *as they appear on disk* (case-sensitive).
# Values are the clean, lowercase target names.
# ---------------------------------------------------------------------------

# ---- Upper model top-level files ----
UPPER_PKG_MAP = {
    "Upper.nam":                "upper.nam",
    "BAS_Cab_5L_TR.bas":       "u_bas.bas",
    "DIS_extended.dis":        "u_dis.dis",
    "OC_extended.txt":         "u_oc.oc",
    "UPW_CabZN.upw":          "u_upw.upw",
    "HFB.hfb":                "u_hfb.hfb",
    "RCH_extended.rch":        "u_rch.rch",
    "SFR_extended.sfr":        "u_sfr.sfr",
    "WEL_extended.wel":        "u_wel.wel",
    "MNW_extended.mnw":        "u_mnw.mnw",
    "UpperDRN.txt":            "u_drn.drn",
    "newt_rth.txt":            "u_nwt.nwt",
    "PVAL.txt":                "u_pval.txt",
}

# ---- Upper model arrays (Model_arrays/) ----
UPPER_ARRAY_MAP = {
    "Top.txt":                                      "u_top.txt",
    "BotLay1.txt":                                  "u_bot_lay1.txt",
    "BotLay2.txt":                                  "u_bot_lay2.txt",
    "HkLay1.txt":                                   "u_hk_lay1.txt",
    "HkLay2.txt":                                   "u_hk_lay2.txt",
    "VkLay1.txt":                                   "u_vk_lay1.txt",
    "VkLay2.txt":                                   "u_vk_lay2.txt",
    "IboundLay1.txt":                               "u_ibound_lay1.txt",
    "IboundLay2.txt":                               "u_ibound_lay2.txt",
    "SsLay1.txt":                                   "u_ss_lay1.txt",
    "SsLay2.txt":                                   "u_ss_lay2.txt",
    "SyLay1.txt":                                   "u_sy_lay1.txt",
    "SyLay2.txt":                                   "u_sy_lay2.txt",
    "W_C_InitialHeads_Lay1.txt":                    "u_strt_lay1.txt",
    "INFIL_AveRCH_1970To2019_Modified_Base.txt":    "u_infil_ave_rch.txt",
}

# ---- Lower model top-level files ----
LOWER_PKG_MAP = {
    "LowerNWT.nam":                   "lower.nam",
    "BAS_Cab_3Lower_TR.bas":          "l_bas.bas",
    "DIS_extended.dis":               "l_dis.dis",
    "OC_extended.txt":                "l_oc.oc",
    "UPW_CabZN.upw":                 "l_upw.upw",
    "HFB_Modified_4_28_2021.hfb":    "l_hfb.hfb",
    "GHB_extended.ghb":              "l_ghb.ghb",
    "UZF_extended.uzf":              "l_uzf.uzf",
    "WEL_extended.wel":              "l_wel.wel",
    "MNW_extended.mnw":              "l_mnw.mnw",
    "newt_rth.txt":                  "l_nwt.nwt",
    "PVAL_Base.txt":                 "l_pval.txt",
}

# ---- Lower model arrays (Model_arrays/) ----
LOWER_ARRAY_MAP = {
    "Top.txt":                       "l_top.txt",
    "BotLay1.txt":                   "l_bot_lay1.txt",
    "BotLay2.txt":                   "l_bot_lay2.txt",
    "BotLay3.txt":                   "l_bot_lay3.txt",
    "HkLay1.txt":                    "l_hk_lay1.txt",
    "HkLay2.txt":                    "l_hk_lay2.txt",
    "HkLay3.txt":                    "l_hk_lay3.txt",
    "VkLay1.txt":                    "l_vk_lay1.txt",
    "VkLay2.txt":                    "l_vk_lay2.txt",
    "VkLay3.txt":                    "l_vk_lay3.txt",
    "IboundLay1.txt":                "l_ibound_lay1.txt",
    "IboundLay2.txt":                "l_ibound_lay2.txt",
    "IboundLay3.txt":                "l_ibound_lay3.txt",
    "SsLay1.txt":                    "l_ss_lay1.txt",
    "SsLay2.txt":                    "l_ss_lay2.txt",
    "SsLay3.txt":                    "l_ss_lay3.txt",
    "SyLay1.txt":                    "l_sy_lay1.txt",
    "SyLay2.txt":                    "l_sy_lay2.txt",
    "SyLay3.txt":                    "l_sy_lay3.txt",
    "W_C_InitialHeads_Lay2.txt":     "l_strt_lay2.txt",
    "W_C_InitialHeads_Lay3.txt":     "l_strt_lay3.txt",
    "W_C_InitialHeads_Lay4.txt":     "l_strt_lay4.txt",
    "IB_uz.txt":                     "l_ib_uz.txt",
    "UZF_vk.txt":                    "l_uzf_vk.txt",
}

# ---- Executables (no prefix, copy as-is) ----
EXECUTABLES = [
    "MF_OWHM_x64.exe",
    "MODFLOW-NWT_64.exe",
]

# ---- Output patterns to skip ----
SKIP_PATTERNS = {
    "*.hds", "*.cbb", "*.lst", "fort.*", "UZFSummary", "SFR_out.txt",
    "sim_head*.csv", "sim_*.csv", "*.png",
    "GHB_ExpandedModified_Base.ghb", "UZF_CAB_rch_Base.uzf",
}

# ---- Subdirectory renames ----
SUBDIR_RENAMES = {
    # (model, old_subdir): new_subdir
    ("upper", "recharge_arrays"): "u_rech_arrays",
    ("lower", "RCHArrays"):      "l_rech_arrays",
}

# ---- Output file mappings (referenced in .nam but created at runtime) ----
UPPER_OUTPUT_MAP = {
    "Upper.hds":      "u_upper.hds",
    "Upper.cbb":      "u_upper.cbb",
    "SFR_out.txt":    "u_sfr_out.txt",
    "UpperList.lst":  "u_upper.lst",
}

LOWER_OUTPUT_MAP = {
    "Lower.hds":      "l_lower.hds",
    "Lower.cbb":      "l_lower.cbb",
    "UZFSummary":     "l_uzfsummary",
    "Lower.lst":      "l_lower.lst",
}


def _should_skip(filename):
    """Check if a file matches any skip pattern."""
    from fnmatch import fnmatch
    name = filename.lower()
    for pat in SKIP_PATTERNS:
        if fnmatch(name, pat.lower()):
            return True
    return False


def _copy_file(src, dest):
    """Copy a single file, creating parent dirs as needed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def _build_full_rename_map(model, pkg_map, array_map, output_map):
    """Build a combined {old_ref: new_name} map for all string replacements.

    Includes both input files and output files (for .nam rewriting).
    Handles Model_arrays\\ prefix variants for array files.
    """
    rmap = {}

    # Package files: direct filename replacement
    for old, new in pkg_map.items():
        rmap[old] = new

    # Array files: both with and without Model_arrays\\ prefix
    for old, new in array_map.items():
        rmap[f"Model_arrays\\{old}"] = new
        rmap[f"Model_arrays/{old}"] = new
        # Also bare name (in case referenced without subdir)
        rmap[old] = new

    # Output files referenced in .nam
    for old, new in output_map.items():
        rmap[old] = new

    return rmap


def _rewrite_nam(nam_path, rename_map):
    """Rewrite a .nam file, replacing filenames on each line.

    NAM format: PACKAGE  UNIT  FILENAME  [optional comments]
    Lines starting with # are comments (pass through unchanged).
    """
    lines = nam_path.read_text().splitlines(keepends=True)
    new_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            new_lines.append(line)
            continue

        # Replace any known filename on this line
        new_line = line
        for old, new in rename_map.items():
            # Use word-boundary-aware replacement to avoid partial matches
            # But filenames can contain dots, underscores, etc.
            if old in new_line:
                new_line = new_line.replace(old, new)

        new_lines.append(new_line)

    nam_path.write_text("".join(new_lines))


def _rewrite_open_close(file_path, rename_map):
    """Rewrite OPEN/CLOSE references and any other filename references in a
    package file (.bas, .upw, .dis, .rch, .uzf, etc.).

    Handles:
      - OPEN/CLOSE Model_arrays\\filename  ->  OPEN/CLOSE new_name
      - OPEN/CLOSE recharge_arrays\\...    ->  OPEN/CLOSE u_rech_arrays\\...
      - OPEN/CLOSE RCHArrays\\...          ->  OPEN/CLOSE l_rech_arrays\\...
      - open/close (case-insensitive)      ->  same treatment
    """
    text = file_path.read_text()

    # Apply rename map (longest keys first to avoid partial matches)
    for old in sorted(rename_map.keys(), key=len, reverse=True):
        if old in text:
            text = text.replace(old, rename_map[old])

    # Subdirectory renames (recharge_arrays -> u_rech_arrays, etc.)
    text = text.replace("recharge_arrays\\", "u_rech_arrays/")
    text = text.replace("recharge_arrays/", "u_rech_arrays/")
    text = text.replace("RCHArrays\\", "l_rech_arrays/")
    text = text.replace("RCHArrays/", "l_rech_arrays/")

    # Convert any remaining backslashes in OPEN/CLOSE paths to forward
    # slashes so the workspace is portable to Linux.
    text = text.replace("l_rech_arrays\\", "l_rech_arrays/")
    text = text.replace("u_rech_arrays\\", "u_rech_arrays/")

    file_path.write_text(text)


def _write_forward_run(dest_dir):
    """Write the forward_run.py template into the workspace."""
    script = textwrap.dedent("""\
        \"\"\"
        forward_run.py - PEST++IES forward model runner
        ================================================
        Runs linked upper -> lower MODFLOW models for a single realisation.

        Steps:
          1. Run upper model (MF-OWHM)
          2. Process upper CBB to generate lower-model boundary inputs
          3. Run lower model (MODFLOW-NWT)
          4. Extract simulated observations from lower model outputs

        This file is auto-generated by prep_pest_workspace.py.
        \"\"\"
        import os
        import subprocess
        import sys

        def run():
            # --- Step 1: Run upper model ---
            print("Running upper model...")
            ret = subprocess.run(
                ["MF_OWHM_x64.exe", "upper.nam"],
                capture_output=True, text=True,
            )
            if ret.returncode != 0:
                print(f"Upper model FAILED (rc={ret.returncode})")
                print(ret.stdout[-2000:] if ret.stdout else "")
                print(ret.stderr[-2000:] if ret.stderr else "")
                sys.exit(1)
            print("Upper model complete.")

            # --- Step 2: Process upper CBB for lower model boundaries ---
            # TODO: Add CBB processing step here
            # This extracts stream leakage / drain flows from upper model
            # and writes them as GHB/UZF inputs for the lower model.
            print("CBB processing step (placeholder)...")

            # --- Step 3: Run lower model ---
            print("Running lower model...")
            ret = subprocess.run(
                ["MODFLOW-NWT_64.exe", "lower.nam"],
                capture_output=True, text=True,
            )
            if ret.returncode != 0:
                print(f"Lower model FAILED (rc={ret.returncode})")
                print(ret.stdout[-2000:] if ret.stdout else "")
                print(ret.stderr[-2000:] if ret.stderr else "")
                sys.exit(1)
            print("Lower model complete.")

            # --- Step 4: Extract observations ---
            from pest_observations import (
                create_sim_head_csv,
                extract_head_trends,
                extract_rolling_avg_heads,
                extract_lateral_diffs,
            )
            print("Extracting simulated heads from .hds...")
            create_sim_head_csv(ws=".", hds_file="l_lower.hds")
            print("Computing derived observation groups...")
            extract_head_trends(ws=".")
            extract_rolling_avg_heads(ws=".")
            extract_lateral_diffs(ws=".")
            print("Observation extraction complete.")

        if __name__ == "__main__":
            run()
    """)
    (dest_dir / "forward_run.py").write_text(script)


def _verify_workspace(dest_dir):
    """Verify that all internal references in .nam and OPEN/CLOSE files resolve."""
    issues = []
    manifest = []

    # Check .nam files
    for nam in ["upper.nam", "lower.nam"]:
        nam_path = dest_dir / nam
        if not nam_path.exists():
            issues.append(f"MISSING: {nam}")
            continue

        for line in nam_path.read_text().splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) >= 3:
                pkg = parts[0]
                fname = parts[2]
                # DATA(binary) and LIST files are outputs - they don't need to
                # exist yet, but their names should be noted
                if pkg.upper() in ("DATA(BINARY)", "DATA", "LIST"):
                    manifest.append((nam, fname, "output"))
                else:
                    if not (dest_dir / fname).exists():
                        issues.append(f"NAM ref missing: {nam} -> {fname}")
                    else:
                        manifest.append((nam, fname, "input"))

    # Check OPEN/CLOSE references in all text files
    # Only match OPEN/CLOSE at the start of a line (possibly with leading spaces)
    # to avoid matching comment text like "OPEN/CLOSE FNAME CNSTNT..."
    oc_pattern = re.compile(r"^\s*OPEN/CLOSE\s+(\S+)", re.IGNORECASE | re.MULTILINE)
    text_extensions = {".bas", ".dis", ".upw", ".rch", ".sfr", ".uzf",
                       ".ghb", ".drn", ".wel", ".mnw", ".hfb", ".oc", ".nwt"}

    for f in sorted(dest_dir.iterdir()):
        if f.suffix.lower() in text_extensions:
            try:
                text = f.read_text()
            except (UnicodeDecodeError, PermissionError):
                continue
            for m in oc_pattern.finditer(text):
                ref = m.group(1)
                ref_path = dest_dir / ref
                if not ref_path.exists():
                    issues.append(f"OPEN/CLOSE missing: {f.name} -> {ref}")

    # Check for stale Model_arrays references
    for f in sorted(dest_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in text_extensions:
            try:
                text = f.read_text()
            except (UnicodeDecodeError, PermissionError):
                continue
            if "Model_arrays" in text:
                issues.append(f"STALE ref: {f.name} still contains 'Model_arrays'")

    return issues, manifest


def prep_pest_workspace(
    src_dir="models/calibration/2021 extended model",
    dest_dir="pest/org",
    clean=True,
):
    """Flatten upper + lower model directories into a single PEST workspace.

    Parameters
    ----------
    src_dir : str or Path
        Root of the extended model (contains upper/ and lower/ subdirs).
    dest_dir : str or Path
        Destination flat workspace directory.
    clean : bool
        If True, remove dest_dir before copying (default True).

    Returns
    -------
    Path
        The destination directory.
    """
    src_dir = Path(src_dir)
    dest_dir = Path(dest_dir)
    upper_dir = src_dir / "upper"
    lower_dir = src_dir / "lower"

    if not upper_dir.exists():
        raise FileNotFoundError(f"Upper model directory not found: {upper_dir}")
    if not lower_dir.exists():
        raise FileNotFoundError(f"Lower model directory not found: {lower_dir}")

    # ---- Clean / create destination ----
    if clean and dest_dir.exists():
        print(f"Cleaning existing workspace: {dest_dir}")
        import stat, time

        def _on_rm_error(func, path, exc_info):
            """Handle read-only / locked files on Windows."""
            os.chmod(path, stat.S_IWRITE)
            func(path)

        shutil.rmtree(dest_dir, onerror=_on_rm_error)
    dest_dir.mkdir(parents=True, exist_ok=True)

    counts = {"upper_pkg": 0, "upper_arr": 0, "lower_pkg": 0, "lower_arr": 0,
              "exe": 0, "subdir_files": 0}

    # ================================================================
    # Step 1: Copy upper model files
    # ================================================================
    print("Copying upper model files...")

    # Package files
    for old_name, new_name in UPPER_PKG_MAP.items():
        src = upper_dir / old_name
        if src.exists():
            _copy_file(src, dest_dir / new_name)
            counts["upper_pkg"] += 1
        else:
            print(f"  WARNING: {src} not found, skipping")

    # Array files (from Model_arrays/)
    for old_name, new_name in UPPER_ARRAY_MAP.items():
        src = upper_dir / "Model_arrays" / old_name
        if src.exists():
            _copy_file(src, dest_dir / new_name)
            counts["upper_arr"] += 1
        else:
            print(f"  WARNING: {src} not found, skipping")

    # ================================================================
    # Step 2: Copy lower model files
    # ================================================================
    print("Copying lower model files...")

    # Package files
    for old_name, new_name in LOWER_PKG_MAP.items():
        src = lower_dir / old_name
        if src.exists():
            _copy_file(src, dest_dir / new_name)
            counts["lower_pkg"] += 1
        else:
            print(f"  WARNING: {src} not found, skipping")

    # Array files (from Model_arrays/)
    for old_name, new_name in LOWER_ARRAY_MAP.items():
        src = lower_dir / "Model_arrays" / old_name
        if src.exists():
            _copy_file(src, dest_dir / new_name)
            counts["lower_arr"] += 1
        else:
            print(f"  WARNING: {src} not found, skipping")

    # ================================================================
    # Step 3: Copy executables
    # ================================================================
    print("Copying executables...")
    for exe in EXECUTABLES:
        # Try upper first, then lower
        for model_dir in [upper_dir, lower_dir]:
            src = model_dir / exe
            if src.exists():
                _copy_file(src, dest_dir / exe)
                counts["exe"] += 1
                break

    # ================================================================
    # Step 4: Copy recharge subdirectories (with rename)
    # ================================================================
    print("Copying recharge array subdirectories...")

    # Upper: recharge_arrays/ -> u_rech_arrays/
    rch_src = upper_dir / "recharge_arrays"
    rch_dst = dest_dir / "u_rech_arrays"
    if rch_src.exists():
        shutil.copytree(rch_src, rch_dst)
        n = sum(1 for f in rch_dst.iterdir() if f.is_file())
        counts["subdir_files"] += n
        print(f"  u_rech_arrays/: {n} files")
    else:
        print(f"  WARNING: {rch_src} not found")

    # Lower: RCHArrays/ -> l_rech_arrays/
    rch_src = lower_dir / "RCHArrays"
    rch_dst = dest_dir / "l_rech_arrays"
    if rch_src.exists():
        shutil.copytree(rch_src, rch_dst)
        n = sum(1 for f in rch_dst.iterdir() if f.is_file())
        counts["subdir_files"] += n
        print(f"  l_rech_arrays/: {n} files")
    else:
        print(f"  WARNING: {rch_src} not found")

    # ================================================================
    # Step 5: Rewrite internal references
    # ================================================================
    print("Rewriting internal file references...")

    # Build rename maps for string replacement
    upper_rename = _build_full_rename_map(
        "upper", UPPER_PKG_MAP, UPPER_ARRAY_MAP, UPPER_OUTPUT_MAP
    )
    lower_rename = _build_full_rename_map(
        "lower", LOWER_PKG_MAP, LOWER_ARRAY_MAP, LOWER_OUTPUT_MAP
    )

    # Rewrite upper .nam file
    _rewrite_nam(dest_dir / "upper.nam", upper_rename)
    print("  upper.nam rewritten")

    # Rewrite lower .nam file
    _rewrite_nam(dest_dir / "lower.nam", lower_rename)
    print("  lower.nam rewritten")

    # Rewrite upper package files with OPEN/CLOSE references
    upper_oc_files = ["u_bas.bas", "u_upw.upw", "u_dis.dis", "u_rch.rch"]
    for fname in upper_oc_files:
        fpath = dest_dir / fname
        if fpath.exists():
            _rewrite_open_close(fpath, upper_rename)
            print(f"  {fname} rewritten")

    # Rewrite lower package files with OPEN/CLOSE references
    lower_oc_files = ["l_bas.bas", "l_upw.upw", "l_dis.dis", "l_uzf.uzf"]
    for fname in lower_oc_files:
        fpath = dest_dir / fname
        if fpath.exists():
            _rewrite_open_close(fpath, lower_rename)
            print(f"  {fname} rewritten")

    # ================================================================
    # Step 6: Write forward_run.py
    # ================================================================
    print("Writing forward_run.py...")
    _write_forward_run(dest_dir)

    # ================================================================
    # Step 7: Verify
    # ================================================================
    print("\nVerifying workspace...")
    issues, manifest = _verify_workspace(dest_dir)

    if issues:
        print(f"\n  ISSUES FOUND ({len(issues)}):")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print("  All references verified OK.")

    # ================================================================
    # Print manifest
    # ================================================================
    print(f"\n{'='*70}")
    print(f"PEST workspace created: {dest_dir}")
    print(f"{'='*70}")
    print(f"  Upper package files:  {counts['upper_pkg']}")
    print(f"  Upper array files:    {counts['upper_arr']}")
    print(f"  Lower package files:  {counts['lower_pkg']}")
    print(f"  Lower array files:    {counts['lower_arr']}")
    print(f"  Executables:          {counts['exe']}")
    print(f"  Recharge array files: {counts['subdir_files']}")

    total_files = sum(1 for f in dest_dir.rglob("*") if f.is_file())
    print(f"  Total files:          {total_files}")

    print(f"\nManifest (NAM references):")
    for nam, fname, ftype in manifest:
        status = "OK" if (dest_dir / fname).exists() else "MISSING"
        if ftype == "output":
            status = "(output - created at runtime)"
        print(f"  {nam:12s} -> {fname:30s}  [{status}]")

    return dest_dir


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    prep_pest_workspace()
