"""Credentials, the first-run setup wizard, and dataset/credential discovery."""

import glob
import logging
import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from datetime import datetime
from typing import Optional

from firedataforge.constants import (
    DEFAULT_FIRELIST_CACHE, FEDS_CACHE_DIR, FEDS_DIR,
    FEDS_MTBS_FIRELIST_NAME, FEDS_MTBS_ZENODO_URL, FEDS_MTBS_ZIP_NAME,
    _default_env_path, _load_env_early, _parse_env_file,
)

log = logging.getLogger(__name__)


ENV_PATH = _default_env_path(for_write=True)

# Which credential / dependency unlocks which output features, so the wizard can
# tell the user exactly what skipping a step would cost. Keep in sync with the
# layer registry in ``process_single_fire`` and the README feature table.
GEE_FEATURES = [
    "elevation", "terrain_rgb", "building_height", "landcover", "lai",
    "sentinel2_rgb",
]
FIRMS_FEATURES = ["frp_daytime", "frp_nighttime"]
FEDS_FEATURES = ["burn_perimeter", "fireline", "fireline_max_frp"]
# Features that need no credentials at all (shown for reassurance).
FREE_FEATURES = [
    "canopy_bulk_density", "canopy_cover", "wui", "recent_burn", "r2", "u10", "v10",
]

# Name/acreage lookup chain chosen in step [5/5], persisted in ``.env`` as a
# comma-separated list of source keys in priority order.
METADATA_PRIORITY_VAR = "FIREDATAFORGE_METADATA_PRIORITY"
METADATA_SOURCES = ("feds", "mtbs", "live")
# The live mtbs.gov lookup stages nothing and is always available, so it is the
# forced fallback: the wizard locks it on and :func:`metadata_priority` re-appends
# it if a hand-edited ``.env`` leaves it out.
METADATA_FALLBACK = "live"


def metadata_priority() -> list[str]:
    """Return the name/acreage source order chosen in step [5/5].

    Unset or unparseable values fall back to every source in the documented
    default order. ``live`` is always present as the last resort.
    """
    raw = os.environ.get(METADATA_PRIORITY_VAR, "")
    order = [
        key for key in (p.strip().lower() for p in raw.split(","))
        if key in METADATA_SOURCES
    ]
    # De-duplicate while keeping the first occurrence of each source.
    order = list(dict.fromkeys(order))
    if not order:
        return list(METADATA_SOURCES)
    if METADATA_FALLBACK not in order:
        order.append(METADATA_FALLBACK)
    return order


def load_env(path: Optional[str] = None) -> None:
    """Load values from ``path`` into ``os.environ`` without overriding existing.

    Safe to call multiple times and at import; the real environment always takes
    precedence over the persisted file.
    """
    _load_env_early(path)


def ensure_ca_bundle() -> None:
    """Point OpenSSL/requests at certifi's CA bundle when the system store is unusable.

    Some Python builds (e.g. uv-managed CPython on HPC nodes) ship no CA bundle,
    so OpenSSL's default ``cafile`` is missing and every HTTPS call fails with
    ``CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate``. When
    the user has not already chosen a bundle and the default one is absent, fall
    back to the certifi bundle that ships with our dependencies. Exported via the
    environment so child processes (notably ``earthengine authenticate``) inherit it.
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return  # respect an explicit user choice
    import ssl

    default_cafile = ssl.get_default_verify_paths().cafile
    if default_cafile and os.path.exists(default_cafile):
        return  # the system store already works
    try:
        import certifi
    except ImportError:
        return
    bundle = certifi.where()
    if not os.path.exists(bundle):
        return
    os.environ["SSL_CERT_FILE"] = bundle
    os.environ.setdefault("REQUESTS_CA_BUNDLE", bundle)


def set_env_var(key: str, value: str, path: Optional[str] = None) -> None:
    """Upsert ``key=value`` into the ``.env`` file and the live environment."""
    resolved = path if path is not None else _default_env_path(for_write=True)
    lines: list[str] = []
    if os.path.exists(resolved):
        with open(resolved, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

    out: list[str] = []
    found = False
    for line in lines:
        stripped = line.strip()
        is_assignment = (
            stripped and not stripped.startswith("#") and "=" in stripped
            and stripped.split("=", 1)[0].strip() == key
        )
        if is_assignment:
            out.append(f"{key}={value}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"{key}={value}")

    os.makedirs(os.path.dirname(os.path.abspath(resolved)) or ".", exist_ok=True)
    with open(resolved, "w", encoding="utf-8") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    os.environ[key] = value


def is_first_run(path: Optional[str] = None) -> bool:
    """First run if no ``.env`` file exists yet."""
    resolved = path if path is not None else _default_env_path(for_write=False)
    return not os.path.exists(resolved)


def is_interactive() -> bool:
    """True when both stdin and stdout are attached to a terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _prompt(message: str, default: str = "") -> str:
    try:
        answer = input(message).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return answer or default


def _yes_no(message: str, default: bool = True) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    answer = _prompt(message + suffix).lower()
    if not answer:
        return default
    return answer.startswith("y")


Option = tuple[str, Sequence[str]]

_INDENT = " " * 6  # the wizard's body indent, matched by the menu's "?" marker


def _menu_capable() -> bool:
    """True when prompt_toolkit can render a menu on this terminal."""
    return is_interactive() and os.environ.get("TERM", "") not in ("", "dumb")


def _menu(message: str, options: Sequence[Option], checked: Sequence[int] = (),
          locked: Sequence[int] = (), pointed: int = 0, multi: bool = False):
    """Show a questionary menu; returns its raw answer (``None`` if aborted)."""
    # Imported lazily: only the wizard needs it, so plain runs never pay for it.
    import questionary

    choices = [
        questionary.Choice(
            title=label, value=i, description=" ".join(details) or None,
            checked=i in checked, disabled="always on" if i in locked else None,
        )
        for i, (label, details) in enumerate(options)
    ]
    kind = questionary.checkbox if multi else questionary.select
    extra = {} if multi else {"default": choices[pointed]}
    return kind(
        message, choices=choices, qmark=_INDENT[:-1] + "?", pointer=">",
        instruction=("(up/down to move, Space to toggle, Enter to confirm)" if multi
                     else "(up/down to move, Enter to confirm)"),
        **extra,
    ).ask()


def _numbered(options: Sequence[Option]) -> None:
    """Print the option list used by the non-interactive fallback."""
    for i, (label, details) in enumerate(options, start=1):
        print(f"{_INDENT} {i}) {label}")
        for detail in details:
            print(f"{_INDENT}      {detail}")


def _select_one(message: str, options: Sequence[Option], default: int = 0) -> int:
    """Radio menu. Returns the chosen index, or ``default`` if aborted."""
    default = max(0, min(default, len(options) - 1))
    if not _menu_capable():
        _numbered(options)
        numbers = "/".join(str(i) for i in range(1, len(options) + 1))
        answer = _prompt(f"{_INDENT}{message} {numbers} [{default + 1}]: ")
        valid = answer.isdigit() and 1 <= int(answer) <= len(options)
        return int(answer) - 1 if valid else default
    picked = _menu(message, options, pointed=default)
    return default if picked is None else picked


def _select_many(message: str, options: Sequence[Option],
                 preselected: Sequence[int] = (), locked: Sequence[int] = ()) -> list[int]:
    """Checkbox menu. Returns the ticked indices in **top-to-bottom order**.

    ``locked`` entries are ticked and disabled, so questionary's cursor skips
    them and Space can never turn them off -- that is how a mandatory fallback
    option is expressed. They are re-added to the result unconditionally, which
    also covers questionary's "invert selection" shortcut. Callers rely on the
    returned order, so the display order of ``options`` *is* the priority order.
    """
    locked_set = {i for i in locked if 0 <= i < len(options)}
    checked = {i for i in preselected if 0 <= i < len(options)} | locked_set
    if not _menu_capable():
        _numbered(options)
        shown = ",".join(str(i + 1) for i in sorted(checked))
        answer = _prompt(f"{_INDENT}{message} (comma-separated, e.g. 1,3) [{shown}]: ")
        picked = {
            int(p) - 1 for p in answer.replace(" ", ",").split(",")
            if p.strip().isdigit() and 1 <= int(p) <= len(options)
        }
        return sorted(picked | locked_set) if picked else sorted(checked)
    answer = _menu(message, options, checked=sorted(checked), locked=sorted(locked_set),
                   multi=True)
    return sorted(checked if answer is None else set(answer) | locked_set)


def _confirm(message: str, default: bool = True) -> bool:
    """Yes/no as a two-entry radio menu, so it matches the other prompts."""
    return _select_one(message, [("Yes", []), ("No", [])], default=0 if default else 1) == 0


def gee_ready(project: Optional[str] = None) -> bool:
    """Return True if Earth Engine can initialize and answer a trivial query now."""
    import ee  # imported lazily so this module stays light for metadata-only use
    project = project or os.environ.get("EARTHENGINE_PROJECT")
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        ee.Number(1).getInfo()
        return True
    except Exception:
        return False


def firms_key_valid(map_key: str) -> Optional[bool]:
    """Best-effort online check of a FIRMS MAP_KEY.

    Returns True/False when it could be determined, or None if the check itself
    failed (e.g. no network) so the caller can treat it as "unknown".
    """
    url = f"https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY={map_key}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            body = resp.read().decode("utf-8", "replace").lower()
    except urllib.error.HTTPError:
        return False
    except Exception:
        return None
    if "invalid" in body or "error" in body:
        return False
    return "current_transactions" in body or "transaction" in body or "map_key" in body


def find_feds_firelists(feds_dir: str = FEDS_DIR) -> list[str]:
    """Locate all FEDS-MTBS fire lists in ``feds_dir``, full archive first.

    Returns matching ``*fire*list*`` files (``.geojson``, ``.gpkg``, ``.csv``)
    ordered with full lists first and bundled ``*example*`` lists last so callers
    can merge them (full archive as base, example overrides for curated ``ted``
    dates) without the 8-fire example CSV shadowing the full 7,739-fire archive.
    """
    if not os.path.isdir(feds_dir):
        return []
    candidates = []
    for ext in ("geojson", "gpkg", "csv"):
        candidates += [
            f for f in glob.glob(os.path.join(feds_dir, f"*.{ext}"))
            if "list" in os.path.basename(f).lower()
            and "fire" in os.path.basename(f).lower()
        ]
    ext_rank = {".geojson": 0, ".gpkg": 0, ".csv": 1}

    def _key(f: str) -> tuple:
        base = os.path.basename(f).lower()
        _, ext = os.path.splitext(base)
        is_example = "example" in base  # full lists first (False < True)
        named = "firelist" not in base and "fireslist" not in base
        return (is_example, ext_rank.get(ext, 2), named, base)

    candidates.sort(key=_key)
    return candidates


def find_feds_firelist(feds_dir: str = FEDS_DIR) -> Optional[str]:
    """Locate the primary FEDS-MTBS fire list in ``feds_dir``, if present.

    Prefers the released full list (``fireslist_FEDS25MTBS_2012-2024.geojson`` /
    ``.gpkg``) over the 8-fire bundled ``fireslist_examples.csv``. Use
    :func:`find_feds_firelists` when merging both.
    """
    lists = find_feds_firelists(feds_dir)
    return lists[0] if lists else None


def count_feds_gpkgs(base_dir: str = FEDS_DIR) -> int:
    """Count FEDS perimeter GeoPackages available anywhere under ``base_dir``."""
    if not os.path.isdir(base_dir):
        return 0
    return sum(len(files) for files in (
        [f for f in fs if f.lower().endswith(".gpkg")]
        for _, _, fs in os.walk(base_dir)
    ))


def feds_available() -> bool:
    """True when FEDS25MTBS data (fire list or GeoPackages) is present locally.

    Checks both the user archive (``datasets/``) and the software cache
    (``cache/``), so a run that has already lazily fetched fires still counts.
    """
    return (find_feds_firelist() is not None
            or count_feds_gpkgs(FEDS_DIR) > 0
            or count_feds_gpkgs(FEDS_CACHE_DIR) > 0)


def _setup_gee(path: str) -> None:
    print("\n[1/5] Google Earth Engine")
    print("      Unlocks: " + ", ".join(GEE_FEATURES))
    print("      Get access: enable Earth Engine on a Google Cloud project at "
          "https://console.cloud.google.com/")
    if gee_ready():
        print("      OK  Already authenticated and initialized.")
        return
    if not _yes_no("      Configure Earth Engine now?"):
        print("      --  Skipped. Disabled features: " + ", ".join(GEE_FEATURES))
        return
    print("      Launching 'earthengine authenticate'...")
    print("      A URL will be printed; open it, authorize, and paste the code back.")
    try:
        # auth_mode=notebook prints a URL + accepts a pasted verification code,
        # so it works on headless/HPC nodes with no browser and no gcloud CLI.
        subprocess.run(
            ["earthengine", "authenticate", "--auth_mode=notebook"], check=False
        )
    except FileNotFoundError:
        print("      !  'earthengine' CLI not found. Install with: pip install earthengine-api")
    print("      To get a project ID:")
    print("        1. Go to Google Cloud Console: https://console.cloud.google.com/")
    print("        2. Create or select a project with Earth Engine enabled:")
    print("           https://developers.google.com/earth-engine/guides/access")
    print("        3. Copy the project ID")
    project = _prompt("      Google Cloud project ID (blank to skip): ")
    if project:
        try:
            subprocess.run(["earthengine", "set_project", project], check=False)
        except FileNotFoundError:
            pass
        set_env_var("EARTHENGINE_PROJECT", project, path)
    if gee_ready(project or None):
        print("      OK  Earth Engine is ready.")
    else:
        print("      !  Earth Engine still not initialized; GEE features will be "
              "skipped until setup is finished (rerun: python main.py --setup).")


def _setup_firms(path: str) -> None:
    print("\n[2/5] NASA FIRMS map key  (VIIRS active fire / FRP)")
    print("      Unlocks: " + ", ".join(FIRMS_FEATURES))
    print("      Get access (free, instant): https://firms.modaps.eosdis.nasa.gov/api/map_key/")
    print("      Each fire's FRP is streamed from the Area API and cached per")
    print("      event under cache/FIRMS/ (no bulk download). To work fully")
    print("      offline instead, drop archive CSVs into datasets/FIRMS/.")
    if _firms_map_key():
        print("      OK  A FIRMS key is already configured.")
        return
    key = _prompt("      Paste your FIRMS MAP_KEY (blank to skip): ")
    if not key:
        print("      --  Skipped. FRP needs either a FIRMS key or the local FEDS "
              "firepix archive (pre-2025).")
        return
    valid = firms_key_valid(key)
    if valid is False:
        if not _yes_no("      !  That key looks invalid. Save it anyway?", default=False):
            print("      Skipped.")
            return
    elif valid is None:
        print("      (could not verify the key online -- saving it as given)")
    else:
        print("      OK  Key verified.")
    set_env_var("FIRMS_MAP_KEY", key, path)


def _setup_feds() -> None:
    print("\n[3/5] FEDS-MTBS archive  (Zenodo: Chen et al. -- perimeter GeoPackages")
    print("      + firepix; geometry, active-fire window, and bounds per fire)")
    print("      Unlocks: " + ", ".join(FEDS_FEATURES) + " (and perimeter-masked FRP)")
    print(f"      Full dataset (7,739 fires, 2012-2024): {FEDS_MTBS_ZENODO_URL}")
    print("      (Fire NAME + acreage are configured separately in step [5/5].)")
    firelist = find_feds_firelist()
    n_gpkg = count_feds_gpkgs(FEDS_DIR)
    if firelist or n_gpkg:
        print(f"      OK  Found a local FEDS archive in {FEDS_DIR} "
              f"(fire list: {'yes' if firelist else 'no'}, {n_gpkg} GeoPackage(s)).")
        return
    options: list[Option] = [
        ("On-the-fly     (recommended, saves disk)", [
            "each requested fire is range-pulled from Zenodo into",
            f"{FEDS_CACHE_DIR}/ as needed; nothing staged now",
        ]),
        ("Full download  (~370 MB zip into datasets/)", [
            "saves bandwidth on repeated runs; all fires resolve",
            "offline afterwards",
        ]),
        ("Manual         (I will unzip it myself)", [
            f"unzip {FEDS_MTBS_ZIP_NAME} into {FEDS_DIR}/ yourself;",
            "the wizard downloads nothing",
        ]),
    ]
    choice = _select_one("How should the perimeter data be obtained?", options)
    if choice == 1:
        # Imported lazily to avoid a config -> remote_archive import at load.
        from firedataforge.remote_archive import download_full_feds_archive
        try:
            download_full_feds_archive()  # zip only; fire list is step [5/5]
            print(f"      OK  Full FEDS-MTBS archive unpacked into {FEDS_DIR}.")
            return
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"      !  Could not download the full archive ({exc}); "
                  "falling back to on-the-fly fetching.")
    elif choice == 2:
        print(f"      --  Manual: unzip {FEDS_MTBS_ZIP_NAME} into {FEDS_DIR}/ "
              "when convenient; until then fires stream on demand.")
    else:
        print(f"      --  On-the-fly: fires stream into {FEDS_CACHE_DIR}/ as needed.")
    # Nothing staged locally (or the full download failed): offer the tiny example
    # bundle so the demos/benchmark/validation can run without any large download.
    from firedataforge.examples import examples_record_configured, fetch_examples
    if examples_record_configured() and _confirm(
            "Also download the 8 example fires now (~22 MB, lets the demos run)?"):
        try:
            fetch_examples()
            print(f"      OK  Example fires downloaded to {FEDS_DIR}.")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"      !  Could not fetch examples ({exc}); skipping.")


def _setup_globalwui() -> None:
    print("\n[4/5] Global WUI  (wildland-urban interface)")
    print("      Unlocks: wui")
    # Imported lazily: wui pulls in rioxarray/rasterio, heavy for metadata-only use.
    from firedataforge.sources.wui import (
        DEFAULT_GLOBALWUI_DIR, download_globalwui_archive,
    )
    if os.path.isdir(DEFAULT_GLOBALWUI_DIR) and any(
            f.endswith(".tif")
            for _, _, fs in os.walk(DEFAULT_GLOBALWUI_DIR) for f in fs):
        print(f"      OK  Found a local Global WUI archive in {DEFAULT_GLOBALWUI_DIR}.")
        return
    options: list[Option] = [
        ("On-the-fly     (recommended, saves disk)", [
            "only the ~32 KB tiles each fire needs are streamed",
            "into cache/GlobalWUI/",
        ]),
        ("Full download  (~3.8 GB into datasets/)", [
            "the whole North America archive; every fire resolves",
            "offline afterwards",
        ]),
    ]
    if _select_one("How should the WUI raster be obtained?", options) == 1:
        try:
            download_globalwui_archive()
            print(f"      OK  Full Global WUI archive unpacked into {DEFAULT_GLOBALWUI_DIR}.")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"      !  Could not download the full archive ({exc}); "
                  "tiles will stream on demand instead.")
    else:
        print("      --  On-the-fly: tiles stream into cache/GlobalWUI/ as needed.")


def _setup_fire_metadata(path: str) -> None:
    """Let the user choose which sources supply the fire NAME + acreage, and in
    what order.

    The GeoPackage of step [3/5] already supplies each fire's geometry, active-fire
    window, and bounds; only the human-readable name + acreage are missing, and the
    three sources trade off accuracy, recency, and reliability differently. This is
    a multi-select: every ticked source is staged, and the *display order of the
    ticked boxes* becomes the runtime lookup order, persisted as
    ``FIREDATAFORGE_METADATA_PRIORITY`` and honoured by :func:`get_fire_info`.
    On-the-fly mtbs.gov is locked on as the last-resort fallback (it stages
    nothing), so the chain can never end up empty.
    """
    print("\n[5/5] Fire name & acreage  (event metadata only -- geometry/window/")
    print("      bounds already come from the FEDS GeoPackage)")
    full_feds_lists = [
        p for p in find_feds_firelists()
        if "example" not in os.path.basename(p).lower()
    ]
    feds_fl = full_feds_lists[0] if full_feds_lists else None
    mtbs_fl = os.path.exists(DEFAULT_FIRELIST_CACHE)
    print("      The gpkg still drives geometry whichever sources you pick.")
    options: list[Option] = [
        ("FEDS-MTBS fire list" + ("   [already staged]" if feds_fl else ""), [
            f"{FEDS_MTBS_FIRELIST_NAME} from Zenodo (~280 MB).",
            "Acreage aligned to FEDS; 2012-2024 only; offline",
            "and most reliable.",
        ]),
        ("MTBS fire list" + ("        [already staged]" if mtbs_fl else ""), [
            "built from mtbs.gov (~30k fires, ~30 s). Covers the",
            "years FEDS-MTBS does not (pre-2012 / post-2024), where",
            "only perimeter/fireline layers are lost and the grid",
            "falls back to the MTBS bbox; acreage NOT FEDS-aligned.",
        ]),
        ("On-the-fly (mtbs.gov)  [always on]", [
            "nothing staged; resolved live per fire. Most up-to-date,",
            "but needs network per event and is the least reliable --",
            "kept as the mandatory fallback.",
        ]),
    ]
    preselected = [i for i, present in ((0, feds_fl), (1, mtbs_fl)) if present]
    chosen = _select_many(
        "Tick every source to use; top-to-bottom order is the lookup priority",
        options, preselected=preselected, locked=[2])

    keys = {0: "feds", 1: "mtbs", 2: "live"}
    if 0 in chosen and not feds_fl:
        from firedataforge.remote_archive import download_feds_firelist
        try:
            dest = download_feds_firelist(FEDS_DIR)
            if dest:
                print(f"      OK  FEDS-MTBS fire list saved to {dest}")
            else:
                print("      !  Could not download the FEDS-MTBS fire list; "
                      "names will fall back to the next source in the chain.")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"      !  Could not download the FEDS-MTBS fire list ({exc}); skipping.")
    if 1 in chosen and not mtbs_fl:
        # Imported lazily to avoid a config -> events import cycle at module load.
        from firedataforge.events import build_firelist
        try:
            build_firelist(DEFAULT_FIRELIST_CACHE)
            print(f"      OK  Saved offline MTBS fire list to {DEFAULT_FIRELIST_CACHE}")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"      !  Could not build the MTBS fire list ({exc}); skipping.")

    order = [keys[i] for i in chosen]
    set_env_var(METADATA_PRIORITY_VAR, ",".join(order), path)
    print(f"      OK  Lookup order: {' > '.join(order)} > Event ID.")
    if order == ["live"]:
        print("      (Stage a list later with `python main.py --build-firelist`.)")


def run_setup_wizard(path: Optional[str] = None) -> None:
    """Run the interactive first-run setup and persist results to ``.env``."""
    resolved = path if path is not None else _default_env_path(for_write=True)
    print("=" * 70)
    print("  FireDataForge -- first-run setup")
    print("=" * 70)
    print("All steps are optional; skip any and rerun later with:  python main.py --setup")
    print("Features needing no setup: " + ", ".join(FREE_FEATURES))

    _setup_gee(resolved)
    _setup_firms(resolved)
    _setup_feds()
    _setup_globalwui()
    _setup_fire_metadata(resolved)

    # Write the marker so .env exists and we don't nag on the next run.
    set_env_var("FIREDATAFORGE_SETUP", datetime.now().strftime("%Y-%m-%dT%H:%M:%S"), resolved)
    print(f"\nSettings saved to {resolved}. Setup complete.\n")


def ensure_setup(interactive: Optional[bool] = None, path: Optional[str] = None) -> None:
    """Load persisted settings and run the wizard on the first interactive run."""
    if interactive is None:
        interactive = is_interactive()
    if is_first_run(path) and interactive:
        run_setup_wizard(path)
    load_env(path)


def _firms_map_key() -> Optional[str]:
    """Return the NASA FIRMS MAP_KEY from the environment, if configured."""
    key = os.environ.get("FIRMS_MAP_KEY") or os.environ.get("MAP_KEY")
    return key.strip() if key else None
