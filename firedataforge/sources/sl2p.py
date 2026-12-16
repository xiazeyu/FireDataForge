"""SL2P leaf area index retrieval for HLS v2.0 (LEAF-Toolbox generic Landsat-8 network).

The LAI network (8 inputs, 5 tanh units) and its DOMAIN table are embedded below, so
runs depend on no personal Earth Engine asset. Inputs are
``[cosVZA, cosSZA, cosRAA, green, red, nir, swir1, swir2]`` with plain cosines and
surface reflectance in ``(0, 1]``. HLS v2.0 reflectance is NBAR-adjusted to nadir
view (HLS v2.0 User Guide 4.4), so ``cosVZA = 1``, ``cosRAA = 0`` and ``cosSZA`` is
``cos(NBAR_SOLAR_ZENITH)``, clamped to the network's training range.

The Earth Engine forward pass uses explicit per-band arithmetic followed by
``updateMask(all_inputs_valid)``: a pixel with any masked input stays masked
(``Reducer.sum()`` over bands would silently skip it and return a value).
"""

import math

import numpy as np

# --- Provenance -------------------------------------------------------------

LEAF_SOURCE = {
    "repository": "https://github.com/rfernand387/LEAF-Toolbox",
    "commit": "607a3c3b0b2864840bca162b9ea3a50f5bc91c86",
    "commit_date": "2024-07-10",
    "license": "MIT",
    "copyright": ("Copyright (c) Her Majesty the Queen in Right of Canada, as represented "
                  "by the Treasury Board of Canada Secretariat, 2018"),
    "code_ref": "Source-Python/production/SL2PV0.py:108-121 (l8 generic network)",
    "asset": "projects/ee-modis250/assets/SL2P/l8_sl2p_weiss_or_prosail_NNT1_Single_0_1",
    "asset_update_time": "2023-08-04T14:42:08Z",
    "asset_sha256": "f1eb36d82c98a9a0b1ad8c4190f853085e98b24b193de3821c3f74259928aed0",
    "lai_network_sha256": "c03d174037881497b39d1cd448f2493f9560229d22c0d86c11595219a4312f8d",
}

DOMAIN_SOURCE = {
    "name": "l8_sl2p_weiss_or_prosail_domain",
    "asset": "projects/ee-modis250/assets/SL2P/l8_sl2p_weiss_or_prosail_domain",
    "asset_update_time": "2023-08-04T14:42:14Z",
    "asset_sha256": "e8cfbe3f43302db2e9ac8ed8737a3f6f9923329dec4b56f937b0c5e66f75e9ab",
    "n_codes": 353,
}

ALGORITHM = "SL2P_L8_NNT1"

# --- Inputs -----------------------------------------------------------------

INPUTS = ("cosVZA", "cosSZA", "cosRAA", "green", "red", "nir", "swir1", "swir2")
REFL = INPUTS[3:]

HLS_L30 = "NASA/HLS/HLSL30/v002"
HLS_S30 = "NASA/HLS/HLSS30/v002"
# Sentinel-2 B8A (narrow NIR) stands in for Landsat OLI B5.
HLS_BANDS = {
    HLS_L30: ("B3", "B4", "B5", "B6", "B7"),
    HLS_S30: ("B3", "B4", "B8A", "B11", "B12"),
}

COS_VZA = 1.0
COS_RAA = 0.0
LAI_RANGE = (0.0, 10.0)

# Fmask bits 1-5: cloud, adjacent to cloud/shadow, cloud shadow, snow/ice, water.
FMASK_EXCLUDE = 0b111110
FMASK_WATER = 1 << 5

# --- LAI network (estimate, variable 1) ---------------------------------------

_INP_SLOPE = (189.372902924449, 3.4469605119255, 1.00000001023496, 8.97413999628059,
              6.73094615890143, 2.70488542169921, 4.24085130545421, 4.00934669451654)
_INP_OFFSET = (-188.372902924431, -2.17899534036466, 8.22361068131272e-09,
               -0.844714846995872, -0.798409874823986, -1.08169464940163,
               -1.17183759599307, -0.929169473202595)
# Hidden-layer weights, (5, 8) row-major: row j holds unit j's weights on INPUTS.
_W1 = (
    (0.0140559625250518, 0.0182617322546741, -0.0076458233151213, 0.161547454109365,
     -0.00853620369463283, 1.43675317793637, 0.294130188163962, -0.912348459082432),
    (-0.724369371313697, 0.461888783451033, 0.564797188391177, -0.520904557903149,
     0.790908319157485, -0.803890751439457, 1.02161120572115, 0.0658293941055318),
    (0.00242464500145403, 0.00543860613389379, 0.00251004837341755, -0.372001868259808,
     -0.350062370118696, 1.33991494332064, -1.09008120604205, 0.158736057775328),
    (0.639759680998962, 0.249315911261197, 0.388116651052087, -0.0039800781263377,
     -0.405823910637415, -1.39753084145941, 0.0215659722181344, -0.215326250881991),
    (-0.200256820378269, -0.32137879649298, 0.344120399694455, 0.504118143022944,
     0.0370187848344296, 0.81457978649644, 0.195963661464, -0.50030851575387),
)
_B1 = (1.25936518969724, -0.471452224079341, -1.30806171676321, 1.13399697926808,
       -2.50532695787087)
_W2 = (0.287327467312347, -0.00534663698284025, 1.05400368414893, -0.0311147528640274,
       0.0526478612760444)
_B2 = 0.0236084074351794
_OUT_SLOPE = 0.215153206924726
_OUT_BIAS = -1.01491420139054

# Inputs are normalized to [-1, 1] during training, so cosSZA was seen only inside
# this interval (about [0.342, 0.922], i.e. SZA 22.7-70 degrees).
COS_SZA_RANGE = ((-1.0 - _INP_OFFSET[1]) / _INP_SLOPE[1], (1.0 - _INP_OFFSET[1]) / _INP_SLOPE[1])

# Paired NNT1 DOMAIN table: digit_i = ceil(10 * refl_i) mod 10 over (green, red, nir,
# swir1, swir2), code = sum(digit_i * 10**i), green being the units digit.
DOMAIN_CODES = (
    11111, 11211, 11212, 11311, 11312, 11411, 11412, 11511, 11512, 11611, 11612, 11711, 12111,
    12121, 12211, 12212, 12221, 12222, 12311, 12312, 12321, 12322, 12411, 12412, 12421, 12422,
    12511, 12512, 12521, 12522, 12611, 12612, 12621, 12622, 12711, 12712, 12811, 12812, 13211,
    13311, 13312, 13321, 13322, 13411, 13412, 13421, 13511, 13512, 13521, 13522, 13611, 13612,
    13621, 13622, 13711, 13712, 13722, 13811, 13812, 13911, 14511, 14611, 14612, 14711, 14712,
    14811, 14812, 21111, 21211, 21311, 21312, 22111, 22112, 22121, 22122, 22211, 22212, 22221,
    22222, 22311, 22312, 22321, 22322, 22411, 22412, 22421, 22422, 22511, 22512, 22521, 22522,
    22611, 22612, 22622, 22711, 22712, 22812, 23211, 23212, 23221, 23222, 23311, 23312, 23321,
    23322, 23411, 23412, 23421, 23422, 23511, 23512, 23521, 23522, 23611, 23612, 23621, 23622,
    23623, 23711, 23712, 23721, 23722, 23811, 23812, 24311, 24312, 24321, 24322, 24411, 24412,
    24421, 24422, 24511, 24512, 24521, 24522, 24611, 24612, 24613, 24621, 24622, 24623, 24711,
    24712, 24721, 24722, 24811, 24812, 24813, 24911, 24912, 25522, 25611, 25612, 25621, 25711,
    25712, 25721, 25812, 32111, 32121, 32211, 32212, 32221, 32222, 32311, 32312, 32321, 32322,
    32411, 32412, 33111, 33211, 33212, 33221, 33222, 33311, 33312, 33321, 33322, 33332, 33333,
    33411, 33412, 33421, 33422, 33423, 33432, 33511, 33512, 33521, 33522, 33532, 33611, 33612,
    33622, 34211, 34221, 34222, 34311, 34312, 34321, 34322, 34323, 34331, 34332, 34411, 34412,
    34421, 34422, 34423, 34431, 34432, 34433, 34511, 34512, 34521, 34522, 34523, 34531, 34532,
    34533, 34611, 34612, 34621, 34622, 34623, 34711, 34712, 34721, 34722, 34812, 35321, 35322,
    35332, 35411, 35412, 35421, 35422, 35431, 35432, 35511, 35512, 35521, 35522, 35523, 35532,
    35611, 35612, 35621, 35622, 35711, 35712, 35721, 35722, 36522, 36622, 43211, 43212, 43221,
    43222, 43311, 43312, 43321, 43322, 43323, 43332, 43412, 43421, 43422, 43423, 43432, 44211,
    44221, 44222, 44311, 44312, 44321, 44322, 44323, 44332, 44333, 44411, 44412, 44421, 44422,
    44423, 44431, 44432, 44433, 44511, 44512, 44521, 44522, 44523, 44532, 44533, 44622, 45311,
    45321, 45322, 45332, 45411, 45412, 45421, 45422, 45423, 45431, 45432, 45433, 45442, 45511,
    45512, 45521, 45522, 45523, 45532, 45533, 45621, 45622, 45632, 46431, 46432, 46522, 46532,
    46542, 46622, 46632, 54222, 54312, 54321, 54322, 54332, 54422, 54432, 55321, 55322, 55332,
    55421, 55422, 55432, 55433, 55522, 55532, 55533, 56422, 56432, 56532, 56542, 64322, 65322,
    65422, 65432,
)


def cos_sza(sza_deg: float) -> tuple[float, bool]:
    """``cos(sza)`` clamped to :data:`COS_SZA_RANGE`, and whether it was clamped."""
    value = math.cos(math.radians(sza_deg))
    lo, hi = COS_SZA_RANGE
    clamped = min(max(value, lo), hi)
    return clamped, clamped != value


# --- NumPy ------------------------------------------------------------------

def sl2p_np(x: np.ndarray) -> np.ndarray:
    """Raw network output for ``x[..., 8]`` in :data:`INPUTS` order (not clamped)."""
    x = np.asarray(x, dtype=np.float64)
    xn = x * np.asarray(_INP_SLOPE) + np.asarray(_INP_OFFSET)
    hidden = np.tanh(xn @ np.asarray(_W1).T + np.asarray(_B1))
    y = hidden @ np.asarray(_W2) + _B2
    return (y - _OUT_BIAS) / _OUT_SLOPE


def lai_np(x: np.ndarray) -> np.ndarray:
    """LAI clamped to :data:`LAI_RANGE`; NaN unless all 8 inputs are finite."""
    x = np.asarray(x, dtype=np.float64)
    valid = np.all(np.isfinite(x), axis=-1)
    raw = sl2p_np(np.where(np.isfinite(x), x, 0.0))
    return np.where(valid, np.clip(raw, *LAI_RANGE), np.nan)


def domain_code_np(refl: np.ndarray) -> np.ndarray:
    """DOMAIN code of ``refl[..., 5]`` (green, red, nir, swir1, swir2)."""
    digits = np.mod(np.ceil(np.asarray(refl, dtype=np.float64) * 10.0), 10).astype(np.int64)
    return (digits * (10 ** np.arange(5))).sum(axis=-1)


def in_domain_np(refl: np.ndarray) -> np.ndarray:
    """True where the reflectance combination is inside the network's training domain."""
    return np.isin(domain_code_np(refl), np.asarray(DOMAIN_CODES))


# --- Earth Engine -----------------------------------------------------------

def sl2p_ee(img):
    """One-band raw output ``sl2p`` of an ``ee.Image`` with bands :data:`INPUTS`.

    Masked wherever any input is masked.
    """
    import ee

    valid = ee.Image.constant(1)
    for band in INPUTS:
        valid = valid.And(img.select(band).mask().gt(0))
    xs = [img.select(band).multiply(_INP_SLOPE[i]).add(_INP_OFFSET[i])
          for i, band in enumerate(INPUTS)]
    y = ee.Image.constant(_B2)
    for j, bias in enumerate(_B1):
        a = ee.Image.constant(bias)
        for i, x in enumerate(xs):
            a = a.add(x.multiply(_W1[j][i]))
        y = y.add(a.tanh().multiply(_W2[j]))
    out = y.subtract(_OUT_BIAS).divide(_OUT_SLOPE)
    return out.updateMask(valid).rename("sl2p").toFloat()


def domain_ok_ee(img):
    """1 where bands :data:`REFL` of ``img`` fall inside the DOMAIN table, else 0."""
    import ee

    code = ee.Image.constant(0)
    for i, band in enumerate(REFL):
        code = code.add(img.select(band).multiply(10).ceil().mod(10).int().multiply(10 ** i))
    return code.int().remap(list(DOMAIN_CODES), [1] * len(DOMAIN_CODES), 0).rename("in_domain")


def network_inputs_ee(refl, cos_sza_img):
    """Stack constant NBAR geometry with ``cosSZA`` and the five reflectances."""
    import ee

    return (ee.Image.constant(COS_VZA).rename("cosVZA")
            .addBands(cos_sza_img.rename("cosSZA"))
            .addBands(ee.Image.constant(COS_RAA).rename("cosRAA"))
            .addBands(refl.select(list(REFL))))


def lai_ee(inputs):
    """LAI from :func:`sl2p_ee`, clamped to :data:`LAI_RANGE`."""
    return sl2p_ee(inputs).max(LAI_RANGE[0]).min(LAI_RANGE[1]).rename("lai")


# Bands returned by prep_hls: values masked to valid observations, then 0/1 counts.
OBS_VALUES = ("lai", *REFL, "cosSZA")
OBS_FLAGS = ("clear", "valid", "water")


def prep_hls(img):
    """Per-granule HLS observation for :func:`lai_ee` composites.

    ``img`` carries bands :data:`REFL` plus ``Fmask`` (common names) and the
    clamped ``cos_sza`` property. An observation is ``valid`` when Fmask bits 1-5
    are clear, all five reflectances lie in ``(0, 1]`` and the combination is
    inside the DOMAIN table. ``water`` counts clear Fmask water.
    """
    import ee

    img = ee.Image(img)
    refl = img.select(list(REFL))
    fmask = img.select("Fmask")
    in_range = ee.Image.constant(1)
    for band in REFL:  # per-band And: one masked band masks the result
        in_range = in_range.And(refl.select(band).gt(0)).And(refl.select(band).lte(1))
    clear = fmask.bitwiseAnd(FMASK_EXCLUDE).eq(0).And(in_range)
    water = fmask.bitwiseAnd(FMASK_WATER).neq(0).And(
        fmask.bitwiseAnd(FMASK_EXCLUDE & ~FMASK_WATER).eq(0))
    valid = clear.And(domain_ok_ee(refl))
    cos_img = ee.Image.constant(ee.Number(img.get("cos_sza"))).toFloat()
    lai = lai_ee(network_inputs_ee(refl, cos_img))
    values = lai.addBands(refl).addBands(cos_img.rename("cosSZA")).updateMask(valid)
    flags = ee.Image.cat([clear.rename("clear"), valid.rename("valid"),
                          water.rename("water")]).unmask(0)
    return values.toFloat().addBands(flags.toFloat())
