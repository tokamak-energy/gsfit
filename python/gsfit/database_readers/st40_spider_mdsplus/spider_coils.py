from dataclasses import dataclass

import mdsthin
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, kw_only=True)
class SpiderCoil:
    """
    One of SPIDER's PF coils, as its `EFIT/coil.dat` describes it, with the power supply which feeds it.

    :param centre_r: Major radius of the coil's centre, `RC` [metre]
    :param centre_z: Height of the coil's centre, `ZC` [metre]
    :param width: Radial width of the coil, `WC` [metre]
    :param height: Vertical height of the coil, `HC` [metre]
    :param n_cell_approximate: Approximate number of cells the coil is divided into, `NDIV` [count]
    :param turns: Number of turns [count]
    :param psu_name: The power supply which feeds the coil, as SPIDER's `COILS.PSU2PF:PSU_NAMES` names it, e.g. "BVL"
    """

    centre_r: float  # [metre]
    centre_z: float  # [metre]
    width: float  # [metre]
    height: float  # [metre]
    n_cell_approximate: int  # [count]
    turns: int  # [count]
    psu_name: str


# SPIDER's PF coils, from `https://tokamak-devlin.tokamak.local/gitlab/physics/SPIDER/-/blob/main/EFIT/coil.dat?ref_type=heads`, in the order they are
# added to `pf_active`. SPIDER's own names are kept, except for its central solenoid, "CS", which is named "SOL", as in ST40's ELMAG.
# The turns, and the power supply which feeds each coil, are SPIDER's `COILS:TURNS` and `COILS.PSU2PF:PSU2PF_TABLE`.
# `coil.dat` describes the poloidal shaping coils, PSHT1, PSHB1, PSHT2 and PSHB2, as parallelograms, whose sides are at 120 degrees (top) and
# 60 degrees (bottom) to the R axis; they are taken here, as every other coil, as rectangles
SPIDER_COILS: dict[str, SpiderCoil] = {
    "BVLB": SpiderCoil(centre_r=1.3860, centre_z=-0.43, width=0.11, height=0.1156, n_cell_approximate=12, turns=16, psu_name="BVL"),
    "BVLT": SpiderCoil(centre_r=1.3860, centre_z=0.408, width=0.11, height=0.1156, n_cell_approximate=12, turns=16, psu_name="BVL"),
    "BVUB": SpiderCoil(centre_r=1.0470, centre_z=-1.0390, width=0.0552, height=0.1382, n_cell_approximate=20, turns=24, psu_name="BVUB"),
    "BVUT": SpiderCoil(centre_r=1.0470, centre_z=1.0390, width=0.0552, height=0.1382, n_cell_approximate=20, turns=24, psu_name="BVUT"),
    "SOL": SpiderCoil(centre_r=0.1295, centre_z=0.0000, width=0.0161, height=1.4711, n_cell_approximate=64, turns=190, psu_name="CS"),
    "DIVT": SpiderCoil(centre_r=0.1930, centre_z=0.7907, width=0.0566, height=0.1351, n_cell_approximate=20, turns=28, psu_name="DIV"),
    "DIVB": SpiderCoil(centre_r=0.1930, centre_z=-0.7907, width=0.0566, height=0.1351, n_cell_approximate=20, turns=28, psu_name="DIV"),
    "MCT": SpiderCoil(centre_r=0.7500, centre_z=0.3550, width=0.0407, height=0.0467, n_cell_approximate=12, turns=11, psu_name="MC"),
    "MCB": SpiderCoil(centre_r=0.7500, centre_z=-0.3550, width=0.0407, height=0.0467, n_cell_approximate=12, turns=11, psu_name="MC"),
    "PSHT1": SpiderCoil(centre_r=0.8518, centre_z=0.669, width=0.007, height=0.0232, n_cell_approximate=4, turns=4, psu_name="PSH"),
    "PSHB1": SpiderCoil(centre_r=0.8518, centre_z=-0.669, width=0.007, height=0.0232, n_cell_approximate=4, turns=4, psu_name="PSH"),
    "PSHT2": SpiderCoil(centre_r=0.833, centre_z=0.7016, width=0.007, height=0.0232, n_cell_approximate=4, turns=4, psu_name="PSH"),
    "PSHB2": SpiderCoil(centre_r=0.833, centre_z=-0.7016, width=0.007, height=0.0232, n_cell_approximate=4, turns=4, psu_name="PSH"),
}


def divide_spider_coil(
    coil: SpiderCoil,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Divide a coil's rectangular cross-section into cells, as SPIDER's `DIVPAR` does, in `SPIDER/SRC/Trecur_2.f` of the `equil_spider_tepm` GitLab
    repository, for a parallelogram whose sides are along R and Z, `AWC = 0` and `AHC = 90` degrees.

    :param coil: The coil to divide
    :return: Each cell's centre, R and Z [metre], and its width and height [metre]

    ```
    C   RC,ZC - CILINDER COORDINATES OF CENTER OF PARALLELOGRAM
    C   WC    - PROJECTION OF THE FIRST SIDE OF PARALLELOGRAM ON AXIS "R" (IN METER)
    C   HC    - PROJECTION OF THE SECOND SIDE OF PARALLELOGRAM ON AXIS "Z" (IN METER)
    C   NDIV  - APPROXIMATE NUMBER OF CELLS OF DIVIDING
           R0    = RC - 0.5*( WC + HC * COS(AHCR)/SIN(AHCR) )
           Z0    = ZC - 0.5*( HC + WC * SIN(AWCR)/COS(AWCR) )
           SW    = SQRT( NDIVA*WSIZE/HSIZE ) + 0.5
           SH    = SQRT( NDIVA*HSIZE/WSIZE ) + 0.5
           NDIVW = IDINT(SW)
           NDIVH = IDINT(SH)
           IF(NDIVW.EQ.0)  NDIVW = 1
           IF(NDIVH.EQ.0)  NDIVH = 1
           RS(L) = RS(1) + (I-1)*WR + (J-1)*HR,  L = (I-1)*NDIVH + J
           ZS(L) = ZS(1) + (I-1)*WZ + (J-1)*HZ
    ```
    """

    # The number of cells along R and along Z
    n_cell_r: int = max(1, int(np.sqrt(coil.n_cell_approximate * coil.width / coil.height) + 0.5))
    n_cell_z: int = max(1, int(np.sqrt(coil.n_cell_approximate * coil.height / coil.width) + 0.5))

    # One cell's size, and the corner the cells are counted from
    cell_width: float = coil.width / n_cell_r  # [metre]
    cell_height: float = coil.height / n_cell_z  # [metre]
    corner_r: float = coil.centre_r - 0.5 * coil.width  # [metre]
    corner_z: float = coil.centre_z - 0.5 * coil.height  # [metre]

    # The cells' centres, in DIVPAR's order
    n_cell: int = n_cell_r * n_cell_z
    cells_r: npt.NDArray[np.float64] = np.full(n_cell, np.nan)  # [metre]
    cells_z: npt.NDArray[np.float64] = np.full(n_cell, np.nan)  # [metre]
    for i_cell_r in range(n_cell_r):
        for i_cell_z in range(n_cell_z):
            i_cell: int = i_cell_r * n_cell_z + i_cell_z
            cells_r[i_cell] = corner_r + (i_cell_r + 0.5) * cell_width
            cells_z[i_cell] = corner_z + (i_cell_z + 0.5) * cell_height

    cells_width: npt.NDArray[np.float64] = np.full(n_cell, cell_width)  # [metre]
    cells_height: npt.NDArray[np.float64] = np.full(n_cell, cell_height)  # [metre]

    return cells_r, cells_z, cells_width, cells_height


def read_spider_psus_current(
    conn: mdsthin.Connection,
    run_path: str,
) -> dict[str, npt.NDArray[np.float64]]:
    """
    Read the currents of the power supplies which SPIDER's equilibrium was made with, `COILS.PSU2PF:I`.

    :param conn: Connection to MDSplus, with the SPIDER tree open
    :param run_path: The SPIDER run, e.g. "\\SPIDER::TOP.RUN4"
    :return: Each power supply's current, on SPIDER's timebase, `TIME`, by its name in `COILS.PSU2PF:PSU_NAMES`, e.g. "BVL" [ampere]
    """

    psus_name: npt.NDArray[np.str_] = np.asarray(conn.get(f"{run_path}.COILS.PSU2PF:PSU_NAMES").data())
    # SPIDER stores the currents as float32, in mega-ampere; GSFit uses float64, in ampere
    psus_current: npt.NDArray[np.float64] = conn.get(f"{run_path}.COILS.PSU2PF:I").data().astype(np.float64) * 1.0e6  # [n_time, n_psu] [ampere]

    psus_current_by_name: dict[str, npt.NDArray[np.float64]] = {}
    n_psu: int = len(psus_name)
    for i_psu in range(n_psu):
        # mdsthin can return the names padded with spaces
        psu_name: str = str(psus_name[i_psu]).strip()
        psus_current_by_name[psu_name] = psus_current[:, i_psu]

    return psus_current_by_name


def spider_coil_current(
    coil_name: str,
    psus_current: dict[str, npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """
    The current of one of SPIDER's PF coils, through every turn: its power supply's current times its number of turns.

    :param coil_name: The coil, as `SPIDER_COILS` names it, e.g. "BVLT"
    :param psus_current: Each power supply's current, by name, from `read_spider_psus_current` [ampere]
    :return: The coil's current, through every turn, on SPIDER's timebase [ampere]
    """

    coil: SpiderCoil = SPIDER_COILS[coil_name]
    if coil.psu_name not in psus_current:
        raise ValueError(f"SPIDER's `COILS.PSU2PF:PSU_NAMES` has no {coil.psu_name}, the power supply which feeds the {coil_name} coil")
    coil_current: npt.NDArray[np.float64] = psus_current[coil.psu_name] * coil.turns  # [ampere]

    return coil_current
