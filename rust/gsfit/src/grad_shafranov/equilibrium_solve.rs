//! Grad-Shafranov solver writing into the IMAS `Equilibrium` IDS.
//!
//! `EquilibriumSolver` solves a single time-slice, mutating the `time_slice`
//! Equilibrium structure during iterations.

use super::Error;
use super::nonlinear_solvers::SharedNonlinearSolver;
use super::point_constraints::PointConstraints;
use crate::greens_storage::{
    GreensBFieldPolProbe, GreensFluxLoop, GreensGridPfActive, GreensGridPfPassiveDof, GreensGridPlasma, GreensRogowskiCoil, GreensTables,
};
use crate::plasma_geometry;
use crate::plasma_geometry::BoundaryContour;
use crate::plasma_geometry::MagneticAxis;
use crate::plasma_geometry::StationaryPoint;
use crate::plasma_geometry::bicubic_interpolator::{BicubicInterpolator, BicubicWeights};
use crate::plasma_geometry::find_boundary;
use crate::plasma_geometry::find_magnetic_axis;
use crate::plasma_geometry::find_stationary_points_using_winding_number;
use crate::settings::settings_equilibrium::{SettingsEquilibrium, SettingsEquilibriumEquilibriumConstraints, SettingsEquilibriumPressureEdge};
use crate::source_functions::SourceFunctionTraits;
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::{SolveLstsq, Svd as FaerSvd};
use faer::mat::MatRef;
use faer::{Accum, Par};
use imas::EMPTY_INT;
use imas::{
    EquilibriumConstraints0d, EquilibriumConstraints0dB0Like, EquilibriumConstraints0dIpLike, EquilibriumConstraints0dOneLike,
    EquilibriumConstraints0dPosition, EquilibriumContourTreeNode, EquilibriumLimiter, EquilibriumProfiles2d, EquilibriumProfiles2dGrid, EquilibriumTimeSlice,
};
use ndarray::Axis;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3, concatenate, s};
use ndarray_stats::QuantileExt;
use std::f64::consts::PI;
use std::sync::Arc;

const MU_0: f64 = physical_constants::VACUUM_MAG_PERMEABILITY;

/// Convergence status values, from the data dictionary's `equilibrium_convergence_status`
/// enumeration, stored in `equilibrium/time_slice/convergence/result`
pub(crate) const CONVERGENCE_STATUS_CONVERGED: i32 = 1;
const CONVERGENCE_STATUS_UNCONVERGED: i32 = 10;
const CONVERGENCE_STATUS_FATAL_ERROR: i32 = 20;

/// The radial position of every grid node, in the order the 2D fields are flattened.
///
/// The 2D fields have shape `[n_z, n_r]` and are flattened row-major, so for a rectangular
/// grid this is `dim1` tiled once per `dim2` entry.
///
/// It is built from the grid rather than by flattening `profiles_2d/r`, because the data
/// dictionary says of the position arrays that "in case of rectangular grids, the position
/// arrays should not be filled since they are redundant with grid/dim1 and dim2" - so this
/// keeps working when those are dropped.
fn flatten_grid_r(r: &Array1<f64>, n_z: usize) -> Array1<f64> {
    let n_r: usize = r.len();
    let mut flat_r: Array1<f64> = Array1::from_elem(n_r * n_z, f64::NAN);

    for i_z in 0..n_z {
        for i_r in 0..n_r {
            flat_r[i_z * n_r + i_r] = r[i_r];
        }
    }

    flat_r
}

/// Greens tables reorganised for `calculate_psi_and_derivatives`.
///
/// Precomputed **once per time-slice** (the tables do not change between Picard iterations),
/// while `calculate_psi_and_derivatives` is called **every** iteration.
///
/// The expensive part of `calculate_psi_and_derivatives` is the plasma grid-to-grid convolution:
/// ```text
///     field[(i_z, i_r)] = sum_{i_cur_z, i_cur_r} g[(|i_z - i_cur_z|, i_r, i_cur_r)] * j_2d[(i_cur_z, i_cur_r)] * d_area
/// ```
/// Because the Greens table only depends on the **vertical offset** `i_offset_z = |i_z - i_cur_z|`,
/// the convolution can be reorganised into a single matrix multiplication:
/// ```text
///     field = w @ g_plasma_by_offset
/// ```
/// where row `i_z` of `w` gathers, for each `(i_offset_z, i_cur_r)`, the (at most two) current
/// sources which see grid point `i_z` at that offset: `j_2d[(i_z - i_offset_z, i_cur_r)]` and
/// `j_2d[(i_z + i_offset_z, i_cur_r)]`. Kernels which are **even** in `z - z_current_source`
/// (`psi`, `d_psi_d_r`, `d2_psi_d_r2`, `d2_psi_d_z2`, `d3_psi_d_r_d_z2`) take the sum of the two
/// sources; kernels which are **odd** (`d_psi_d_z`, `d2_psi_d_r_d_z`, `d3_psi_d_r2_d_z`,
/// `d3_psi_d_z3`) take the difference. `w` is filled fresh each iteration (it depends on `j_2d`);
/// the GEMM is done with `faer`.
///
/// The even kernels and the odd kernels are each concatenated column-wise, so the plasma
/// contribution to all nine fields costs exactly two GEMMs.
pub struct PsiAndDerivativesGreens {
    /// Plasma grid-to-grid, even kernels, concatenated column-wise in the order
    /// [`psi`, `d_psi_d_r`, `d2_psi_d_r2`, `d2_psi_d_z2`, `d3_psi_d_r_d_z2`];
    /// rows = (i_offset_z * n_r + i_cur_r); shape = (n_z * n_r, 5 * n_r)
    g_even_plasma_by_offset: Array2<f64>,
    /// Plasma grid-to-grid, odd kernels, concatenated column-wise in the order
    /// [`d_psi_d_z`, `d2_psi_d_r_d_z`, `d3_psi_d_r2_d_z`, `d3_psi_d_z3`];
    /// rows = (i_offset_z * n_r + i_cur_r); shape = (n_z * n_r, 4 * n_r)
    g_odd_plasma_by_offset: Array2<f64>,
    /// PF coils; each shape = (n_z * n_r, n_pf)
    g_d_psi_d_r_coils_matrix: Array2<f64>,
    g_d_psi_d_z_coils_matrix: Array2<f64>,
    g_d2_psi_d_r2_coils_matrix: Array2<f64>,
    g_d2_psi_d_r_d_z_coils_matrix: Array2<f64>,
    g_d2_psi_d_z2_coils_matrix: Array2<f64>,
    g_d3_psi_d_r2_d_z_coils_matrix: Array2<f64>,
    g_d3_psi_d_r_d_z2_coils_matrix: Array2<f64>,
    g_d3_psi_d_z3_coils_matrix: Array2<f64>,
    /// Passives; each shape = (n_z * n_r, n_passive_dof)
    g_psi_passives_matrix: Array2<f64>,
    g_d_psi_d_r_passives_matrix: Array2<f64>,
    g_d_psi_d_z_passives_matrix: Array2<f64>,
    g_d2_psi_d_r2_passives_matrix: Array2<f64>,
    g_d2_psi_d_r_d_z_passives_matrix: Array2<f64>,
    g_d2_psi_d_z2_passives_matrix: Array2<f64>,
    g_d3_psi_d_r2_d_z_passives_matrix: Array2<f64>,
    g_d3_psi_d_r_d_z2_passives_matrix: Array2<f64>,
    g_d3_psi_d_z3_passives_matrix: Array2<f64>,
}

impl PsiAndDerivativesGreens {
    /// Reorganise the Greens tables, which the equilibrium holds in `greens_tables`, into the matrix shapes the
    /// per-iteration GEMMs want.
    ///
    /// `n_r` and `n_z` are recovered from the grid-to-grid table's own shape rather than read from
    /// anywhere else, so this cannot be handed a table which disagrees with the grid it was
    /// calculated on.
    pub fn new(greens: &GreensTables) -> Self {
        let grid_plasma_psi: &Array3<f64> = &greens.grid.plasma.psi;
        let (n_z, n_r, n_r_source): (usize, usize, usize) = grid_plasma_psi.dim();
        if n_r == 0 || n_r_source != n_r {
            panic!("PsiAndDerivativesGreens: `greens_tables/grid/plasma/psi` has shape ({n_z}, {n_r}, {n_r_source}), which is not (n_z, n_r, n_r)");
        }

        // Plasma grid-to-grid tables; stored shape = (n_z, n_r, n_r), which is (i_z_sensor, i_r_sensor, i_r_conductor). The conductors
        // are in the lowest row, so a sensor's row is its offset above the conductor, `i_offset_z`, and `i_r_conductor` is `i_cur_r`.
        // Permute to (i_offset_z, i_cur_r, i_r) and flatten so that rows = (i_offset_z, i_cur_r) match
        // the columns of `w`, and columns = i_r
        let grid_plasma = |table: &Array3<f64>, key: &str| -> Array2<f64> {
            if table.is_empty() {
                panic!("PsiAndDerivativesGreens: `greens_tables/grid/plasma/{key}` unset");
            }
            let table_permuted: ArrayView3<f64> = table.view().permuted_axes([0, 2, 1]);
            let g_by_offset: Array2<f64> = table_permuted.as_standard_layout().to_shape((n_z * n_r, n_r)).unwrap().to_owned();
            g_by_offset
        };
        let g_psi_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.psi, "psi");
        let g_d_psi_d_r_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d_psi_d_r, "d_psi_d_r");
        let g_d_psi_d_z_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d_psi_d_z, "d_psi_d_z");
        let g_d2_psi_d_r2_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d2_psi_d_r2, "d2_psi_d_r2");
        let g_d2_psi_d_r_d_z_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d2_psi_d_r_d_z, "d2_psi_d_r_d_z");
        let g_d2_psi_d_z2_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d2_psi_d_z2, "d2_psi_d_z2");
        let g_d3_psi_d_r2_d_z_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d3_psi_d_r2_d_z, "d3_psi_d_r2_d_z");
        let g_d3_psi_d_r_d_z2_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d3_psi_d_r_d_z2, "d3_psi_d_r_d_z2");
        let g_d3_psi_d_z3_plasma_by_offset: Array2<f64> = grid_plasma(&greens.grid.plasma.d3_psi_d_z3, "d3_psi_d_z3");

        // Concatenate per parity, so each parity is a single GEMM
        // (`as_standard_layout` because `concatenate` does not guarantee a C-contiguous result)
        let g_even_plasma_by_offset: Array2<f64> = concatenate(
            Axis(1),
            &[
                g_psi_plasma_by_offset.view(),
                g_d_psi_d_r_plasma_by_offset.view(),
                g_d2_psi_d_r2_plasma_by_offset.view(),
                g_d2_psi_d_z2_plasma_by_offset.view(),
                g_d3_psi_d_r_d_z2_plasma_by_offset.view(),
            ],
        )
        .unwrap()
        .as_standard_layout()
        .to_owned();
        let g_odd_plasma_by_offset: Array2<f64> = concatenate(
            Axis(1),
            &[
                g_d_psi_d_z_plasma_by_offset.view(),
                g_d2_psi_d_r_d_z_plasma_by_offset.view(),
                g_d3_psi_d_r2_d_z_plasma_by_offset.view(),
                g_d3_psi_d_z3_plasma_by_offset.view(),
            ],
        )
        .unwrap()
        .as_standard_layout()
        .to_owned();

        // PF coils: each table is (n_z, n_r), gathered into one column per coil. The coils keep the
        // order they sit in on the IDS, which is the order the measured currents are in
        let n_pf: usize = greens.grid.pf_active.len();
        let coils_matrix = |select: fn(&GreensGridPfActive) -> &Array2<f64>, key: &str| -> Array2<f64> {
            let mut g_coils: Array2<f64> = Array2::from_elem((n_z * n_r, n_pf), f64::NAN);
            for i_pf in 0..n_pf {
                let coil: &GreensGridPfActive = &greens.grid.pf_active[i_pf];
                let table: &Array2<f64> = select(coil);
                if table.is_empty() {
                    panic!("PsiAndDerivativesGreens: `greens_tables/grid/pf_active({i_pf})/{key}` unset");
                }
                let table_flat: Array1<f64> = table
                    .to_shape(n_z * n_r)
                    .unwrap_or_else(|_| panic!("PsiAndDerivativesGreens: `greens_tables/grid/pf_active({i_pf})/{key}` is not (n_z, n_r)"))
                    .to_owned();
                g_coils.slice_mut(s![.., i_pf]).assign(&table_flat);
            }
            g_coils
        };
        let g_d_psi_d_r_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d_psi_d_r, "d_psi_d_r");
        let g_d_psi_d_z_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d_psi_d_z, "d_psi_d_z");
        let g_d2_psi_d_r2_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d2_psi_d_r2, "d2_psi_d_r2");
        let g_d2_psi_d_r_d_z_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d2_psi_d_r_d_z, "d2_psi_d_r_d_z");
        let g_d2_psi_d_z2_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d2_psi_d_z2, "d2_psi_d_z2");
        let g_d3_psi_d_r2_d_z_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d3_psi_d_r2_d_z, "d3_psi_d_r2_d_z");
        let g_d3_psi_d_r_d_z2_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d3_psi_d_r_d_z2, "d3_psi_d_r_d_z2");
        let g_d3_psi_d_z3_coils_matrix: Array2<f64> = coils_matrix(|coil| &coil.d3_psi_d_z3, "d3_psi_d_z3");

        // Passives: each table is (n_z, n_r), gathered into one column per degree of freedom. The
        // degrees of freedom are laid out conductor by conductor, in IDS order, which is the order
        // `passive_dof_values` and the regularisation matrices are in
        let n_passives: usize = greens.grid.pf_passive.len();
        let mut n_passive_dof: usize = 0;
        for i_passive in 0..n_passives {
            n_passive_dof += greens.grid.pf_passive[i_passive].dof.len();
        }
        let passives_matrix = |select: fn(&GreensGridPfPassiveDof) -> &Array2<f64>, key: &str| -> Array2<f64> {
            let mut g_passives: Array2<f64> = Array2::from_elem((n_z * n_r, n_passive_dof), f64::NAN);
            let mut i_dof_total: usize = 0;
            for i_passive in 0..n_passives {
                let n_dof_this_passive: usize = greens.grid.pf_passive[i_passive].dof.len();
                for i_dof in 0..n_dof_this_passive {
                    let dof: &GreensGridPfPassiveDof = &greens.grid.pf_passive[i_passive].dof[i_dof];
                    let table: &Array2<f64> = select(dof);
                    if table.is_empty() {
                        panic!("PsiAndDerivativesGreens: `greens_tables/grid/pf_passive({i_passive})/dof({i_dof})/{key}` unset");
                    }
                    let table_flat: Array1<f64> = table
                        .to_shape(n_z * n_r)
                        .unwrap_or_else(|_| {
                            panic!("PsiAndDerivativesGreens: `greens_tables/grid/pf_passive({i_passive})/dof({i_dof})/{key}` is not (n_z, n_r)")
                        })
                        .to_owned();
                    g_passives.slice_mut(s![.., i_dof_total]).assign(&table_flat);
                    i_dof_total += 1;
                }
            }
            g_passives
        };
        let g_psi_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.psi, "psi");
        let g_d_psi_d_r_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d_psi_d_r, "d_psi_d_r");
        let g_d_psi_d_z_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d_psi_d_z, "d_psi_d_z");
        let g_d2_psi_d_r2_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d2_psi_d_r2, "d2_psi_d_r2");
        let g_d2_psi_d_r_d_z_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d2_psi_d_r_d_z, "d2_psi_d_r_d_z");
        let g_d2_psi_d_z2_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d2_psi_d_z2, "d2_psi_d_z2");
        let g_d3_psi_d_r2_d_z_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d3_psi_d_r2_d_z, "d3_psi_d_r2_d_z");
        let g_d3_psi_d_r_d_z2_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d3_psi_d_r_d_z2, "d3_psi_d_r_d_z2");
        let g_d3_psi_d_z3_passives_matrix: Array2<f64> = passives_matrix(|dof| &dof.d3_psi_d_z3, "d3_psi_d_z3");

        Self {
            g_even_plasma_by_offset,
            g_odd_plasma_by_offset,
            g_d_psi_d_r_coils_matrix,
            g_d_psi_d_z_coils_matrix,
            g_d2_psi_d_r2_coils_matrix,
            g_d2_psi_d_r_d_z_coils_matrix,
            g_d2_psi_d_z2_coils_matrix,
            g_d3_psi_d_r2_d_z_coils_matrix,
            g_d3_psi_d_r_d_z2_coils_matrix,
            g_d3_psi_d_z3_coils_matrix,
            g_psi_passives_matrix,
            g_d_psi_d_r_passives_matrix,
            g_d_psi_d_z_passives_matrix,
            g_d2_psi_d_r2_passives_matrix,
            g_d2_psi_d_r_d_z_passives_matrix,
            g_d2_psi_d_z2_passives_matrix,
            g_d3_psi_d_r2_d_z_passives_matrix,
            g_d3_psi_d_r_d_z2_passives_matrix,
            g_d3_psi_d_z3_passives_matrix,
        }
    }
}

/// Grad-Shafranov solution, at single time-slice
pub struct EquilibriumSolver<'a> {
    // Object inputs
    /// The IDS time-slice being solved. Results live here as they are calculated, rather than
    /// being accumulated on this struct and copied over at the end
    pub(super) time_slice: &'a mut EquilibriumTimeSlice,
    /// GSFit's settings, which are the same for every time-slice
    pub(super) settings_equilibrium: &'a SettingsEquilibrium,
    /// Greens tables, shared by every time-slice because they are geometry only
    greens_tables: &'a GreensTables,
    /// The same Greens tables, reorganised into the shapes `calculate_psi_and_derivatives` wants.
    /// Built once by the caller and shared, because the reorganisation depends only on the
    /// geometry - see `PsiAndDerivativesGreens`
    psi_and_derivatives_greens: &'a PsiAndDerivativesGreens,
    /// The initial current-density guess, or the reason it could not be built. It is the same for
    /// every time-slice, so the caller builds it once; the `Result` is carried in so that a bad
    /// initial guess still fails every slice in the way it did when each built its own
    initial_j_2d: &'a Result<Array2<f64>, String>,
    /// `vacuum_toroidal_field/r0` and `vacuum_toroidal_field/b0` at this time-slice. `b0` is
    /// indexed by time on the IDS, so the caller hands in this slice's value rather than the array
    vacuum_toroidal_field_r0: f64,
    vacuum_toroidal_field_b0: f64,
    /// The limiter, `equilibrium/limiter`, which is the same for every time-slice, so it sits on the
    /// IDS itself rather than inside `time_slice`. Its `unit(0)` is the vacuum vessel contour; see the
    /// documentation of `equilibrium/limiter/unit` for the unit ordering
    limiter: &'a EquilibriumLimiter,
    /// The candidate limit points: every point of every limiter unit, in unit order, which the caller
    /// gathers once for every time-slice
    limit_pts_r: &'a Array1<f64>,
    limit_pts_z: &'a Array1<f64>,
    /// The constraints at points which can move, fitted at this time-slice, with their Greens tables at it
    isoflux: &'a PointConstraints,
    isoflux_boundary: &'a PointConstraints,
    stationary_point: &'a PointConstraints,
    /// The nonlinear solver, which `solve` hands this solver to. Which one it is, and its settings, were chosen by `GradShafranov::new`
    nonlinear_solver: SharedNonlinearSolver,
    // Results
    pub passive_dof_values: Array1<f64>,
    pub p_prime_source_function: Arc<dyn SourceFunctionTraits + Send + Sync>,
    pub ff_prime_source_function: Arc<dyn SourceFunctionTraits + Send + Sync>,
    /// The number of calls to `update_psi_and_geometry`, whichever nonlinear solver makes them.
    /// Written to `convergence/flux_evaluations_n` when the solve finishes
    n_flux_evaluations: usize,
}

impl<'a> EquilibriumSolver<'a> {
    pub fn new(
        time_slice: &'a mut EquilibriumTimeSlice,
        settings_equilibrium: &'a SettingsEquilibrium,
        greens_tables: &'a GreensTables,
        limiter: &'a EquilibriumLimiter,
        vacuum_toroidal_field_r0: f64,
        vacuum_toroidal_field_b0: f64,
        inputs: &GradShafranovInputs<'a>,
    ) -> Self {
        // The solver writes `psi` straight into the IDS, so `profiles_2d` has to exist before the
        // first iteration. GSFit solves on a single rectangular (R, Z) grid, so there is exactly
        // one entry in this array of structures. It is only allocated when absent:
        // `GradShafranov::new` has normally already put the grid there, and
        // replacing the entry would discard it
        if time_slice.profiles_2d.is_empty() {
            time_slice.profiles_2d = vec![EquilibriumProfiles2d::default()];
        }

        EquilibriumSolver {
            // Object inputs
            time_slice,
            settings_equilibrium,
            greens_tables,
            psi_and_derivatives_greens: inputs.psi_and_derivatives_greens,
            initial_j_2d: inputs.initial_j_2d,
            limit_pts_r: inputs.limit_pts_r,
            limit_pts_z: inputs.limit_pts_z,
            vacuum_toroidal_field_r0,
            vacuum_toroidal_field_b0,
            limiter,
            isoflux: inputs.isoflux,
            isoflux_boundary: inputs.isoflux_boundary,
            stationary_point: inputs.stationary_point,
            nonlinear_solver: inputs.nonlinear_solver.clone(),
            // Results
            passive_dof_values: Array1::zeros(0),
            p_prime_source_function: inputs.p_prime_source_function.clone(),
            ff_prime_source_function: inputs.ff_prime_source_function.clone(),
            n_flux_evaluations: 0,
        }
    }

    /// Record that the solver has converged, after `n_iter` iterations
    pub(super) fn set_to_converged_time_slice(&mut self, n_iter: usize) {
        self.time_slice.convergence.iterations_n = n_iter as i32;
        self.time_slice.convergence.flux_evaluations_n = self.n_flux_evaluations as i32;
        self.time_slice.convergence.result.name = "converged".to_string();
        self.time_slice.convergence.result.index = CONVERGENCE_STATUS_CONVERGED;
    }

    /// If the solver fails to converge, this function will set the solution to NAN values (but with the correct shape).
    pub(super) fn set_to_failed_time_slice(&mut self, error: Error) {
        // Classified against the data dictionary's convergence status enumeration. Listed
        // variant by variant rather than with a catch-all, so that a new `Error` fails to
        // compile until it has been classified
        let (result_name, result_index): (&str, i32) = match &error {
            Error::MaxIterReached => ("unconverged", CONVERGENCE_STATUS_UNCONVERGED),
            Error::InvalidInitialCurrent(_) | Error::NoBoundaryFound { .. } | Error::NoMagneticAxisFound | Error::NoStationaryPointsFound => {
                ("fatal_error", CONVERGENCE_STATUS_FATAL_ERROR)
            }
        };
        println!("{:?}", error);
        self.time_slice.convergence.result.name = result_name.to_string();
        self.time_slice.convergence.result.index = result_index;
        self.time_slice.convergence.result.description = format!("{:?}", error);
        // Kept, unlike the rest of the solution: it is what the failed solve cost
        self.time_slice.convergence.flux_evaluations_n = self.n_flux_evaluations as i32;

        self.time_slice.convergence.grad_shafranov_deviation_value = f64::NAN;
        self.time_slice.source_functions.ff_prime.coefficients *= f64::NAN;
        self.time_slice.source_functions.p_prime.coefficients *= f64::NAN;
        self.time_slice.source_functions.pressure_edge = f64::NAN;
        self.passive_dof_values *= f64::NAN;
        self.time_slice.profiles_2d[0].psi *= f64::NAN;
        self.time_slice.profiles_2d[0].d_psi_d_r *= f64::NAN;
        self.time_slice.profiles_2d[0].d_psi_d_z *= f64::NAN;
        self.time_slice.profiles_2d[0].d2_psi_d_r2 *= f64::NAN;
        self.time_slice.profiles_2d[0].d2_psi_d_r_d_z *= f64::NAN;
        self.time_slice.profiles_2d[0].d2_psi_d_z2 *= f64::NAN;
        self.time_slice.profiles_2d[0].psi_norm *= f64::NAN;
        self.time_slice.profiles_2d[0].j_phi *= f64::NAN;
        self.time_slice.profiles_2d[0].mask *= f64::NAN;
        self.time_slice.profiles_2d[0].psi_coils *= f64::NAN;
        self.time_slice.boundary.psi = f64::NAN;
        self.time_slice.global_quantities.psi_magnetic_axis = f64::NAN;
        self.time_slice.global_quantities.ip = f64::NAN;
        self.time_slice.boundary.bounding.r = f64::NAN;
        self.time_slice.boundary.bounding.z = f64::NAN;
        self.time_slice.convergence.delta_z = f64::NAN;
        self.time_slice.convergence.iterations_n = EMPTY_INT;
        self.time_slice.global_quantities.magnetic_axis.r = f64::NAN;
        self.time_slice.global_quantities.magnetic_axis.z = f64::NAN;
        // The stationary points of the flux which has just been discarded. An array of structures
        // cannot be set to NaN, so it is emptied: a failed time-slice has no nodes
        self.time_slice.contour_tree.node.clear();
        // A boundary which does not exist is neither limited nor diverted, and IMAS spells that out
        // with its reserved value, the integer counterpart of the `NaN` every float above is set to
        self.time_slice.boundary.r#type = EMPTY_INT;
    }

    /// Solve the Grad-Shafranov equation at this time-slice, with the nonlinear solver, which makes
    /// the flux and the current density consistent with each other. Every nonlinear solver is built
    /// from the same two halves of a Picard iteration, `update_psi_and_geometry` and
    /// `fit_and_update_current`; see `nonlinear_solvers`.
    pub fn solve(&mut self) {
        // The nonlinear solver is handed `self` mutably, so it is cloned out of `self` first. Only the
        // reference count is copied
        let nonlinear_solver: SharedNonlinearSolver = self.nonlinear_solver.clone();
        nonlinear_solver.solve(self);
    }

    /// Set up the first iteration: the passive currents are zero, and the current density is the
    /// initial guess
    pub(super) fn initialise(&mut self) -> Result<(), Error> {
        // The passive degrees of freedom, `greens_tables/grid/pf_passive(:)/dof(:)`
        let mut n_passive_dof: usize = 0;
        let n_loop: usize = self.greens_tables.grid.pf_passive.len();
        for i_loop in 0..n_loop {
            n_passive_dof += self.greens_tables.grid.pf_passive[i_loop].dof.len();
        }

        // TODO: IDEA- change the normalisation so that it does represent current. But this won't work for the IVC eigenvalues
        self.passive_dof_values = Array1::zeros(n_passive_dof);

        // Initialise the plasma.
        // Note: the initial seed is the same for all time-slices
        self.initialise_plasma_with_quadratic_current_density().map_err(Error::InvalidInitialCurrent)
    }

    /// The first half of a Picard iteration: the flux from the current density, and from the flux
    /// the magnetic axis, the plasma boundary and `psi_norm`.
    ///
    /// The flux is calculated from `j_phi`, `passive_dof_values` and `convergence/delta_z`, which
    /// is everything the nonlinear solvers iterate on. The magnetic axis is searched for starting
    /// from the one already in the IDS.
    ///
    /// On failure the time-slice is left as it is, so that the caller can decide what to do.
    pub(super) fn update_psi_and_geometry(&mut self) -> Result<(), Error> {
        self.n_flux_evaluations += 1;

        // Limiter, from `equilibrium/limiter`: the candidate limit points, every point of every unit, and the
        // vacuum vessel, `unit(0)` alone, which `solve_grad_shafranov` checked is there before solving anything.
        // The references are copied out of `self`, so that they do not keep it borrowed while the flux is calculated
        let limiter: &EquilibriumLimiter = self.limiter;
        let limit_pts_r: &Array1<f64> = self.limit_pts_r;
        let limit_pts_z: &Array1<f64> = self.limit_pts_z;
        let vessel_r: &Array1<f64> = &limiter.unit[0].outline.r;
        let vessel_z: &Array1<f64> = &limiter.unit[0].outline.z;

        // Updates `psi` and all of its derivatives (including the `delta_z` vertical stability correction);
        // timing: 350ms, with [n_r, n_z]=[81, 321]
        self.calculate_psi_and_derivatives();

        // Construct pointers to the grid, to psi and to psi's derivatives, for convenience.
        // These borrow out of the IDS rather than copying out of it, so nothing is cloned each
        // iteration. The names match the parameters of the functions they are passed into.
        //
        // The single `&mut` to `profiles_2d[0]` matters: borrowing each field off it lets the
        // solver hold `psi` while it writes `mask` and `psi_norm` further down, because those
        // are disjoint fields of one struct. Writing `self.time_slice.profiles_2d[0]` out in
        // full at each site would not compile - the compiler cannot tell two index expressions
        // refer to the same element, so it treats the borrows as overlapping.
        let profiles_2d: &mut EquilibriumProfiles2d = &mut self.time_slice.profiles_2d[0];
        let psi_2d: &Array2<f64> = &profiles_2d.psi;
        let d_psi_d_r_2d: &Array2<f64> = &profiles_2d.d_psi_d_r;
        let d_psi_d_z_2d: &Array2<f64> = &profiles_2d.d_psi_d_z;
        let d2_psi_d_r2_2d: &Array2<f64> = &profiles_2d.d2_psi_d_r2;
        let d2_psi_d_r_d_z_2d: &Array2<f64> = &profiles_2d.d2_psi_d_r_d_z;
        let d2_psi_d_z2_2d: &Array2<f64> = &profiles_2d.d2_psi_d_z2;
        let r: &Array1<f64> = &profiles_2d.grid.dim1;
        let z: &Array1<f64> = &profiles_2d.grid.dim2;
        // Find stationary points in `psi` (magnetic axis and x-points)
        let stationary_points: Vec<StationaryPoint> = find_stationary_points_using_winding_number(
            r.view(),
            z.view(),
            psi_2d.view(),
            d_psi_d_r_2d.view(),
            d_psi_d_z_2d.view(),
            d2_psi_d_r2_2d.view(),
            d2_psi_d_r_d_z_2d.view(),
            d2_psi_d_z2_2d.view(),
        );
        // At a minimum we should have found the magnetic axis
        if stationary_points.is_empty() {
            return Err(Error::NoStationaryPointsFound);
        }

        // Store the stationary points in the IDS
        self.time_slice.contour_tree.node = contour_tree_nodes(&stationary_points);

        // Find the magnetic axis (o-point).
        // The search starts from the magnetic axis found on the previous iteration, which is
        // still what the IDS holds at this point; it is overwritten a few lines below.
        let mag_r_previous: f64 = self.time_slice.global_quantities.magnetic_axis.r;
        let mag_z_previous: f64 = self.time_slice.global_quantities.magnetic_axis.z;
        let magnetic_axis_or_error: Result<MagneticAxis, String> = find_magnetic_axis(&stationary_points, mag_r_previous, mag_z_previous, vessel_r, vessel_z);
        // Test if we have found the magnetic axis
        if magnetic_axis_or_error.is_err() {
            return Err(Error::NoMagneticAxisFound);
        }
        // Unwrap and get results out of `magnetic_axis_or_error`
        let magnetic_axis: MagneticAxis = magnetic_axis_or_error.unwrap();
        let mag_r: f64 = magnetic_axis.r;
        let mag_z: f64 = magnetic_axis.z;
        let psi_a: f64 = magnetic_axis.psi;
        self.time_slice.global_quantities.magnetic_axis.r = mag_r;
        self.time_slice.global_quantities.magnetic_axis.z = mag_z;
        self.time_slice.global_quantities.psi_magnetic_axis = psi_a;

        // Find boundary
        let plasma_boundary_or_error: Result<BoundaryContour, plasma_geometry::Error> = find_boundary(
            r,
            z,
            psi_2d,
            d_psi_d_r_2d,
            d_psi_d_z_2d,
            d2_psi_d_r_d_z_2d,
            &stationary_points,
            limit_pts_r,
            limit_pts_z,
            vessel_r,
            vessel_z,
            mag_r,
            mag_z,
        );
        // Test if we have found a plasma boundary
        if plasma_boundary_or_error.is_err() {
            // Extract the reasons for no boundary found
            let plasma_boundary_error: plasma_geometry::Error = plasma_boundary_or_error.err().unwrap();
            let (no_xpt_reason, no_limit_point_reason) = match plasma_boundary_error {
                plasma_geometry::Error::NoBoundaryFound {
                    no_xpt_reason,
                    no_limit_point_reason,
                } => (no_xpt_reason, no_limit_point_reason),
            };
            // Stored in this module's own Error enum
            return Err(Error::NoBoundaryFound {
                no_xpt_reason,
                no_limit_point_reason,
            });
        }
        // Unwrap and store the plasma boundary
        let plasma_boundary: BoundaryContour = plasma_boundary_or_error.unwrap();
        profiles_2d.mask = plasma_boundary.mask.unwrap();
        self.time_slice.boundary.psi = plasma_boundary.bounding_psi;
        self.time_slice.boundary.bounding.r = plasma_boundary.bounding_r;
        self.time_slice.boundary.bounding.z = plasma_boundary.bounding_z;
        let mask: &Array2<f64> = &profiles_2d.mask;
        let psi_b: f64 = self.time_slice.boundary.psi;
        // "type" is a Rust key word, so we need to use the "raw identifier" = `r#` to access it.
        self.time_slice.boundary.r#type = plasma_boundary.xpt_diverted as i32;

        // Calculate psi_norm_2d
        profiles_2d.psi_norm = mask * (psi_2d - psi_a) / (psi_b - psi_a);

        Ok(())
    }

    /// The second half of a Picard iteration: fit the source functions, the passive currents and
    /// `delta_z` to the constraints, using the flux, magnetic axis and boundary left in the IDS by
    /// `update_psi_and_geometry`, then calculate the new current density.
    ///
    /// `vertical_feedback` switches on the fitting of `delta_z`; when it is off, `delta_z` is 0.
    ///
    /// When a source function is "exact" (see `SourceFunctionTraits::source_function_exact_dof_values`)
    /// its coefficients are held fixed rather than fitted, so it has `n_dof = 0`. With both `p_prime`
    /// and `ff_prime` exact this is a forward solve, which needs no magnetic diagnostics:
    /// * a `StationaryPoint` constraint at the magnetic axis, whose `d(psi)/d(z) = 0` fixes `delta_z`, the vertical position
    /// * a plasma current constraint (a Rogowski coil) fixes a common amplitude for `p_prime` and
    ///   `ff_prime`, which holds the plasma radially. Their shapes stay exactly as given, and the
    ///   coefficients written to the IDS are the given ones times this amplitude
    ///
    /// Without the plasma current constraint the amplitude stays at 1, and the Picard iteration is
    /// free to drift radially to a different equilibrium.
    pub(super) fn fit_and_update_current(&mut self, vertical_feedback: bool) {
        let p_prime_source_function: Arc<dyn SourceFunctionTraits + Send + Sync> = self.p_prime_source_function.clone();
        let ff_prime_source_function: Arc<dyn SourceFunctionTraits + Send + Sync> = self.ff_prime_source_function.clone();

        // The constraints at points which can move, gathered for this time-slice with their Greens tables at it. The magnetic sensors and the
        // pressure constraints are read from the IDS, below
        let isoflux: &PointConstraints = self.isoflux;
        let isoflux_boundary: &PointConstraints = self.isoflux_boundary;
        let stationary_point: &PointConstraints = self.stationary_point;

        // The Greens tables, which `GradShafranov.greens_with_pf_active`, `GradShafranov.greens_with_pf_passive` and
        // `GradShafranov.greens_with_magnetics` calculated
        let greens_tables: &GreensTables = self.greens_tables;

        // Plasma grid. The grid never changes while the solver runs, so it is read out of the IDS
        // rather than copied out of it
        let grid: &EquilibriumProfiles2dGrid = &self.time_slice.profiles_2d[0].grid;
        let d_area: f64 = grid.d_area;
        let flat_r: Array1<f64> = flatten_grid_r(&grid.dim1, grid.dim2.len());

        // Degrees of freedom
        // The passive degrees of freedom, `greens_tables/grid/pf_passive(:)/dof(:)`
        let mut n_passive_dof: usize = 0;
        let n_greens_pf_passive: usize = greens_tables.grid.pf_passive.len();
        for i_greens_pf_passive in 0..n_greens_pf_passive {
            n_passive_dof += greens_tables.grid.pf_passive[i_greens_pf_passive].dof.len();
        }
        // 0 for an "exact" source function, whose coefficients are known rather than fitted
        let n_p_prime_dof: usize = p_prime_source_function.source_function_n_dof();
        let n_ff_prime_dof: usize = ff_prime_source_function.source_function_n_dof();
        let p_prime_exact_dof_values: Option<Array1<f64>> = p_prime_source_function.source_function_exact_dof_values();
        let ff_prime_exact_dof_values: Option<Array1<f64>> = ff_prime_source_function.source_function_exact_dof_values();
        // The pressure on the plasma boundary, `source_functions/pressure_edge`. The Grad-Shafranov equation only involves `p'`, so
        // integrating it leaves the pressure defined up to a constant, in the same way that integrating `ff'` leaves `f ** 2 / 2` defined
        // up to `f_vac ** 2 / 2`. That constant is fixed so that `p(psi_norm = 1) = 0`, unless the settings,
        // `equilibrium_settings/source_function_p_prime/pressure_edge`, make it a free parameter of the fit
        let settings_pressure_edge: &SettingsEquilibriumPressureEdge = &self.settings_equilibrium.source_function_p_prime.pressure_edge;
        let pressure_edge_free: bool = settings_pressure_edge.free;
        let n_pressure_edge_dof: usize = if pressure_edge_free { 1 } else { 0 };
        // The edge pressure's column is empty when no pressure constraint lies inside the plasma, so it always has a prior pulling it
        // towards zero
        let n_pressure_edge_regularisation: usize = n_pressure_edge_dof;

        // Constraints
        // The magnetic sensors fitted: those whose fit settings, `equilibrium_settings/constraints/<sensor>/<sensor>(i1)`, include them,
        // found by the name of their constraint, `time_slice(itime)/constraints/<sensor>(i1)`. Each is fitted with its constraint's
        // `measured`, which `GradShafranov.copy_from_magnetics_ids` copied in, and the `weight` and `expected_value` which `GradShafranov::new`
        // set from its fit settings
        let settings_constraints: &SettingsEquilibriumEquilibriumConstraints = &self.settings_equilibrium.constraints;
        let b_field_pol_probe_constraints: &Vec<EquilibriumConstraints0dOneLike> = &self.time_slice.constraints.b_field_pol_probe;
        let mut i_b_field_pol_probe_fitted: Vec<usize> = Vec::new();
        let n_b_field_pol_probe: usize = b_field_pol_probe_constraints.len();
        let n_b_field_pol_probe_settings: usize = settings_constraints.b_field_pol_probe.len();
        for i_b_field_pol_probe in 0..n_b_field_pol_probe {
            for i_settings in 0..n_b_field_pol_probe_settings {
                if settings_constraints.b_field_pol_probe[i_settings].name == b_field_pol_probe_constraints[i_b_field_pol_probe].name
                    && settings_constraints.b_field_pol_probe[i_settings].include
                {
                    i_b_field_pol_probe_fitted.push(i_b_field_pol_probe);
                }
            }
        }
        let flux_loop_constraints: &Vec<EquilibriumConstraints0d> = &self.time_slice.constraints.flux_loop;
        let mut i_flux_loop_fitted: Vec<usize> = Vec::new();
        let n_flux_loop: usize = flux_loop_constraints.len();
        let n_flux_loop_settings: usize = settings_constraints.flux_loop.len();
        for i_flux_loop in 0..n_flux_loop {
            for i_settings in 0..n_flux_loop_settings {
                if settings_constraints.flux_loop[i_settings].name == flux_loop_constraints[i_flux_loop].name
                    && settings_constraints.flux_loop[i_settings].include
                {
                    i_flux_loop_fitted.push(i_flux_loop);
                }
            }
        }
        let rogowski_coil_constraints: &Vec<EquilibriumConstraints0dIpLike> = &self.time_slice.constraints.rogowski_coil;
        let mut i_rogowski_coil_fitted: Vec<usize> = Vec::new();
        let n_rogowski_coil: usize = rogowski_coil_constraints.len();
        let n_rogowski_coil_settings: usize = settings_constraints.rogowski_coil.len();
        for i_rogowski_coil in 0..n_rogowski_coil {
            for i_settings in 0..n_rogowski_coil_settings {
                if settings_constraints.rogowski_coil[i_settings].name == rogowski_coil_constraints[i_rogowski_coil].name
                    && settings_constraints.rogowski_coil[i_settings].include
                {
                    i_rogowski_coil_fitted.push(i_rogowski_coil);
                }
            }
        }
        // The diamagnetic flux: a single constraint, as the data dictionary has one, with no name. It is fitted when its own fit settings,
        // `equilibrium_settings/constraints/diamagnetic_flux/diamagnetic_flux`, which are optional, include it
        let diamagnetic_flux_constraint: &EquilibriumConstraints0dB0Like = &self.time_slice.constraints.diamagnetic_flux;
        let diamagnetic_flux_fitted: bool = match &settings_constraints.diamagnetic_flux {
            Some(settings_diamagnetic_flux) => settings_diamagnetic_flux.include,
            None => false,
        };
        let n_dialoop: usize = if diamagnetic_flux_fitted { 1 } else { 0 };
        // The pressure constraints fitted: when the fit settings, `equilibrium_settings/constraints/pressure/pressure`, include pressure, those
        // whose `measured` is finite, as a NaN was not measured, or is not physical. Each is fitted with its constraint's `measured`, `position`,
        // `weight` and `expected_value`, which `GradShafranov.copy_from_core_profiles_ids` set
        let pressure_constraints: &Vec<EquilibriumConstraints0dPosition> = &self.time_slice.constraints.pressure;
        let mut i_pressure_fitted: Vec<usize> = Vec::new();
        if settings_constraints.pressure.include {
            let n_pressure: usize = pressure_constraints.len();
            for i_pressure in 0..n_pressure {
                if pressure_constraints[i_pressure].measured.is_finite() {
                    i_pressure_fitted.push(i_pressure);
                }
            }
        }
        // The flux-surface averaged parallel current constraints fitted: those which `GradShafranov::new` put on this time-slice, each on its flux
        // surface, `position/psi_norm`, with the `f` and `gm5` which make it linear in the source functions, whose fit settings,
        // `equilibrium_settings/constraints/j_parallel(:)`, include it. Its settings are the ones with its name and time, `time_measurement`,
        // which `GradShafranov::new` copied from them
        let j_parallel_constraints: &Vec<EquilibriumConstraints0dPosition> = &self.time_slice.constraints.j_parallel;
        let mut i_j_parallel_fitted: Vec<usize> = Vec::new();
        let n_j_parallel: usize = j_parallel_constraints.len();
        let n_j_parallel_settings: usize = settings_constraints.j_parallel.len();
        for i_j_parallel in 0..n_j_parallel {
            let constraint: &EquilibriumConstraints0dPosition = &j_parallel_constraints[i_j_parallel];
            for i_settings in 0..n_j_parallel_settings {
                if settings_constraints.j_parallel[i_settings].name == constraint.name
                    && settings_constraints.j_parallel[i_settings].time == constraint.time_measurement
                    && settings_constraints.j_parallel[i_settings].include
                {
                    i_j_parallel_fitted.push(i_j_parallel);
                }
            }
        }
        let n_bp: usize = i_b_field_pol_probe_fitted.len();
        let n_fl: usize = i_flux_loop_fitted.len();
        let n_rog: usize = i_rogowski_coil_fitted.len();
        let n_isoflux: usize = isoflux.measured.len();
        let n_isoflux_boundary: usize = isoflux_boundary.measured.len();
        let n_pressure_sensors: usize = i_pressure_fitted.len();
        let n_j_parallel_constraints: usize = i_j_parallel_fitted.len();
        // Two per stationary point, `d(psi)/d(r) = 0` and `d(psi)/d(z) = 0`
        let n_stationary_point_constraints: usize = stationary_point.measured.len();
        let n_p_prime_regularisation: usize = p_prime_source_function.source_function_regularisation().shape()[0];
        let n_ff_prime_regularisation: usize = ff_prime_source_function.source_function_regularisation().shape()[0];
        // The passive loops, which `GradShafranov.copy_from_pf_passive_ids` copied onto this time-slice, in the same order as the Greens
        // tables, and with the same degrees of freedom, which `solve_grad_shafranov` checked
        let pf_passive_currents: &Vec<EquilibriumConstraints0d> = &self.time_slice.constraints.pf_passive_current;
        let n_loop: usize = pf_passive_currents.len();
        let mut n_passive_regularisation: usize = 0;
        for i_loop in 0..n_loop {
            n_passive_regularisation += pf_passive_currents[i_loop].regularisations.nrows();
        }
        let n_delta_z_regularisation: usize = 0; // initially set to 0 because we don't have previous iteration
        let n_constraints: usize = n_bp
            + n_fl
            + n_dialoop
            + n_rog
            + n_isoflux
            + n_isoflux_boundary
            + n_pressure_sensors
            + n_j_parallel_constraints
            + n_stationary_point_constraints
            + n_p_prime_regularisation
            + n_ff_prime_regularisation
            + n_passive_regularisation
            + n_pressure_edge_regularisation
            + n_delta_z_regularisation;

        // With nothing to fit in `p_prime` or `ff_prime` (a forward solve) the Picard iteration is
        // radially unstable: nothing holds the plasma current, so the plasma drifts in or out to a
        // different equilibrium. Their shapes are therefore kept, but a common amplitude is fitted,
        // whenever there is a constraint besides the stationary points to fit it to - normally the
        // plasma current from a Rogowski coil. The amplitude is the last degree of freedom
        let n_constraints_besides_stationary_points: usize =
            n_bp + n_fl + n_dialoop + n_rog + n_isoflux + n_isoflux_boundary + n_pressure_sensors + n_j_parallel_constraints;
        let n_exact_amplitude_dof: usize = if n_p_prime_dof + n_ff_prime_dof == 0 && n_constraints_besides_stationary_points > 0 {
            1
        } else {
            0
        };

        // The Greens tables of the constraints at points which can move, at this time-slice. The magnetic sensors' are read from `greens_tables`
        // below, by name
        let greens_isoflux_grid: &Array2<f64> = &isoflux.greens_with_grid; // shape = [n_z*n_r, n_isoflux]
        let greens_d_isoflux_dz: &Array2<f64> = &isoflux.greens_d_sensor_dz; // shape = [n_z*n_r, n_isoflux]
        let greens_isoflux_pf: &Array2<f64> = &isoflux.greens_with_pf; // shape = [n_pf, n_isoflux]
        let greens_isoflux_passives: &Array2<f64> = &isoflux.greens_with_passives; // shape = [n_passive_dof, n_isoflux]

        let greens_isoflux_boundary_grid: &Array2<f64> = &isoflux_boundary.greens_with_grid; // shape = [n_z*n_r, n_isoflux_boundary]
        let greens_d_isoflux_boundary_dz: &Array2<f64> = &isoflux_boundary.greens_d_sensor_dz; // shape = [n_z*n_r, n_isoflux_boundary]
        let greens_isoflux_boundary_pf: &Array2<f64> = &isoflux_boundary.greens_with_pf; // shape = [n_pf, n_isoflux_boundary]
        let greens_isoflux_boundary_passives: &Array2<f64> = &isoflux_boundary.greens_with_passives; // shape = [n_passive_dof, n_isoflux_boundary]

        // The stationary points' are of `d(psi)/d(r)` and `d(psi)/d(z)`, two columns per stationary point
        let greens_stationary_point_grid: &Array2<f64> = &stationary_point.greens_with_grid; // shape = [n_z*n_r, n_stationary_point_constraints]
        let greens_d_stationary_point_dz: &Array2<f64> = &stationary_point.greens_d_sensor_dz; // shape = [n_z*n_r, n_stationary_point_constraints]
        let greens_stationary_point_pf: &Array2<f64> = &stationary_point.greens_with_pf; // shape = [n_pf, n_stationary_point_constraints]
        let greens_stationary_point_passives: &Array2<f64> = &stationary_point.greens_with_passives; // shape = [n_passive_dof, n_stationary_point_constraints]

        // The PF coil currents, which `GradShafranov.copy_from_pf_active_ids` copied onto this time-slice, in the same order
        // as the Greens tables, which `solve_grad_shafranov` checked
        let pf_coil_currents: Array1<f64> = self.time_slice.constraints.pf_current(..).measured.to_array();

        // The flux, magnetic axis and boundary, from `update_psi_and_geometry`. These borrow out of
        // the IDS rather than copying out of it
        let psi_a: f64 = self.time_slice.global_quantities.psi_magnetic_axis;
        let psi_b: f64 = self.time_slice.boundary.psi;
        let profiles_2d: &EquilibriumProfiles2d = &self.time_slice.profiles_2d[0];
        let psi_2d: &Array2<f64> = &profiles_2d.psi;
        let d_psi_d_r_2d: &Array2<f64> = &profiles_2d.d_psi_d_r;
        let d_psi_d_z_2d: &Array2<f64> = &profiles_2d.d_psi_d_z;
        let d2_psi_d_r_d_z_2d: &Array2<f64> = &profiles_2d.d2_psi_d_r_d_z;
        let r: &Array1<f64> = &profiles_2d.grid.dim1;
        let z: &Array1<f64> = &profiles_2d.grid.dim2;
        let mask: &Array2<f64> = &profiles_2d.mask;
        let psi_norm_2d: &Array2<f64> = &profiles_2d.psi_norm;
        // `j_phi` is the current density the flux was calculated from, which is the previous
        // iteration's: `calculate_psi_and_derivatives` reads it but never writes it
        let j_2d: &Array2<f64> = &profiles_2d.j_phi;

        // Grid spacing
        let d_r: f64 = r[1] - r[0];
        let d_z: f64 = z[1] - z[0];

        // Flatten variables
        let mask_flat: Array1<f64> = mask.flatten().to_owned();
        let psi_norm_flat: Array1<f64> = psi_norm_2d.flatten().to_owned();
        let j_2d_flat: Array1<f64> = j_2d.flatten().to_owned();
        let n_grid: usize = j_2d_flat.len();

        // The current density from the exact source functions. Their coefficients are known, so
        // their contribution to each constraint is known too, and it is not fitted
        let mut j_exact_flat: Array1<f64> = Array1::zeros(mask_flat.len());
        if let Some(p_prime_exact) = &p_prime_exact_dof_values {
            j_exact_flat += &(2.0 * PI * &flat_r * &mask_flat * p_prime_source_function.source_function_value(&psi_norm_flat, p_prime_exact));
        }
        if let Some(ff_prime_exact) = &ff_prime_exact_dof_values {
            j_exact_flat += &(2.0 * PI * &mask_flat * ff_prime_source_function.source_function_value(&psi_norm_flat, ff_prime_exact) / (MU_0 * &flat_r));
        }

        let n_vertical_stabilisation: usize = if vertical_feedback { 1 } else { 0 };

        let n_dof: usize = n_p_prime_dof + n_ff_prime_dof + n_passive_dof + n_vertical_stabilisation + n_pressure_edge_dof + n_exact_amplitude_dof;
        // The edge pressure's degree of freedom follows `delta_z`'s, whose presence depends on the iteration, and comes before the exact
        // source functions' amplitude, which is always the last
        let i_dof_pressure_edge: usize = n_p_prime_dof + n_ff_prime_dof + n_passive_dof + n_vertical_stabilisation;
        // Create the fitting matrix
        let mut fitting_matrix: Array2<f64> = Array2::zeros((n_constraints, n_dof));
        let mut constraint_weights: Array1<f64> = Array1::zeros(n_constraints);
        let mut constraint_values_from_coils: Array1<f64> = Array1::zeros(n_constraints);
        let mut constraint_values_from_exact_source_functions: Array1<f64> = Array1::zeros(n_constraints);
        let mut s_measured: Array1<f64> = Array1::zeros(n_constraints);

        // Counter for the constraints
        let mut i_constraint: usize = 0;

        // Add bp_probes to fitting matrix
        for i_sensor in 0..n_bp {
            let constraint: &EquilibriumConstraints0dOneLike = &b_field_pol_probe_constraints[i_b_field_pol_probe_fitted[i_sensor]];

            // This probe's Greens tables, which `GradShafranov.greens_with_magnetics` calculated, found by the name of its constraint
            let greens: &GreensBFieldPolProbe = greens_tables.b_field_pol_probe(&constraint.name);
            let greens_plasma: ArrayView1<f64> = greens
                .plasma
                .view()
                .into_shape_with_order(n_grid)
                .expect("fit_and_update_current: `greens_tables/b_field_pol_probe(:)/plasma` is not (n_z, n_r)"); // shape = [n_z * n_r]
            let greens_d_plasma_d_z: ArrayView1<f64> = greens
                .d_plasma_d_z
                .view()
                .into_shape_with_order(n_grid)
                .expect("fit_and_update_current: `greens_tables/b_field_pol_probe(:)/d_plasma_d_z` is not (n_z, n_r)"); // shape = [n_z * n_r]

            // j = 2.0 * pi * r * p_prime + 2.0 * pi * ff_prime / (mu_0 * r)

            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                fitting_matrix[(i_constraint, i_p_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_plasma * &mask_flat * p_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_p_prime_dof) * &flat_r).sum();
            }

            // ff_prime degrees of freedom
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_plasma * &mask_flat * ff_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_ff_prime_dof)
                        / (MU_0 * &flat_r))
                        .sum();
            }

            // Add passive degrees of freedom
            for i_passive_dof in 0..n_passive_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + i_passive_dof)] = greens.pf_passive[i_passive_dof];
            }

            // Vertical stability (using previous iteration)
            // j_2d is not consistent with mask. This inconsistency is how the plasma can "move" from iteration to iteration
            if vertical_feedback {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + n_passive_dof)] = d_area * (&greens_d_plasma_d_z * &j_2d_flat).sum();
            }

            // PF coil component
            let tmp: Array1<f64> = &greens.pf_active * &pf_coil_currents;
            constraint_values_from_coils[i_constraint] = tmp.sum();

            // Exact source function component
            constraint_values_from_exact_source_functions[i_constraint] = d_area * (&greens_plasma * &j_exact_flat).sum();

            // Store sensor values: the measurement which `GradShafranov.copy_from_magnetics_ids` copied onto this time-slice
            s_measured[i_constraint] = constraint.measured;

            // Store weights
            constraint_weights[i_constraint] = constraint.weight / constraint.expected_value;

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add flux_loops to fitting matrix
        for i_sensor in 0..n_fl {
            let constraint: &EquilibriumConstraints0d = &flux_loop_constraints[i_flux_loop_fitted[i_sensor]];

            // This flux loop's Greens tables, which `GradShafranov.greens_with_magnetics` calculated, found by the name of its constraint
            let greens: &GreensFluxLoop = greens_tables.flux_loop(&constraint.name);
            let greens_plasma: ArrayView1<f64> = greens
                .plasma
                .view()
                .into_shape_with_order(n_grid)
                .expect("fit_and_update_current: `greens_tables/flux_loop(:)/plasma` is not (n_z, n_r)"); // shape = [n_z * n_r]
            let greens_d_plasma_d_z: ArrayView1<f64> = greens
                .d_plasma_d_z
                .view()
                .into_shape_with_order(n_grid)
                .expect("fit_and_update_current: `greens_tables/flux_loop(:)/d_plasma_d_z` is not (n_z, n_r)"); // shape = [n_z * n_r]

            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                fitting_matrix[(i_constraint, i_p_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_plasma * &mask_flat * p_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_p_prime_dof) * &flat_r).sum();
            }

            // ff_prime degrees of freedom
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_plasma * &mask_flat * ff_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_ff_prime_dof)
                        / (MU_0 * &flat_r))
                        .sum();
            }

            // Add passive degrees of freedom
            for i_passive_dof in 0..n_passive_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + i_passive_dof)] = greens.pf_passive[i_passive_dof];
            }

            // Vertical stability (using previous iteration)
            if vertical_feedback {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + n_passive_dof)] = d_area * (&greens_d_plasma_d_z * &j_2d_flat).sum();
                //  * &mask_flat
            }

            // PF coil component
            let tmp: Array1<f64> = &greens.pf_active * &pf_coil_currents;
            constraint_values_from_coils[i_constraint] = tmp.sum();

            // Exact source function component
            constraint_values_from_exact_source_functions[i_constraint] = d_area * (&greens_plasma * &j_exact_flat).sum();

            // Store sensor values: the measurement which `GradShafranov.copy_from_magnetics_ids` copied onto this time-slice
            s_measured[i_constraint] = constraint.measured;

            // Store weights
            constraint_weights[i_constraint] = 2.0 * PI * constraint.weight / constraint.expected_value;

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add dialoop (diamagnetic flux loop) to the fitting matrix.
        //
        // The diamagnetic loop responds to the toroidal flux function `f` (the poloidal-current
        // function), which depends only on the ff' source function — NOT on the toroidal
        // currents. The Green's tables relate toroidal currents to psi/B_p, so the dialoop uses
        // NO Green's functions, and no p', passive, coil or vertical-stabilisation terms.
        //
        // The diamagnetic flux is (Moret Eq. 41):
        //     Phi_t = integral( (f - f_vac) / R ) dA          (over the plasma mask)
        // where, as in `epp_bt_2d`, `f` is reconstructed from the ff' source function:
        //     f = sqrt( f_vac^2 + 2*(psi_b - psi_a)*G ),   G = sum_i ff'_dof[i]*ff'_integral_i(psi_norm)
        // and f_vac = R0*B_phi0 = MU_0*i_rod/(2*PI).
        //
        // Linearising for small diamagnetism (|f - f_vac| << |f_vac|):
        //     f - f_vac ~= (psi_b - psi_a) * G / f_vac
        // so the response is linear in the ff' degrees of freedom:
        //     T[i] = ((psi_b - psi_a) / f_vac) * dA * sum_grid [ mask * ff'_integral_i(psi_norm) / R ]
        //
        // Note on sign: this linearisation divides by the *signed* f_vac, so it already
        // preserves the correct sign for a negative TF rod current. Expanding the exact
        // f = sign(f_vac)*sqrt(f_vac^2 + 2*(psi_b-psi_a)*G) for small G gives
        // f - f_vac ~= (psi_b - psi_a)*G / f_vac, matching the term below without a separate
        // sign() factor.
        let i_rod: f64 = 2.0 * PI * self.vacuum_toroidal_field_r0 * self.vacuum_toroidal_field_b0 / MU_0;
        let f_vac: f64 = MU_0 * i_rod / (2.0 * PI);
        let d_psi: f64 = psi_b - psi_a;
        if diamagnetic_flux_fitted {
            // ff_prime degrees of freedom only (no p', no passives, no coils, no Green's)
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                let ff_prime_integral: Array1<f64> = ff_prime_source_function.source_function_integral_single_dof(&psi_norm_flat, i_ff_prime_dof);
                let integrand: Array1<f64> = &mask_flat * &ff_prime_integral / &flat_r;
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = (d_psi / f_vac) * d_area * integrand.sum();
            }

            // Exact source function component
            if let Some(ff_prime_exact) = &ff_prime_exact_dof_values {
                let ff_prime_integral: Array1<f64> = ff_prime_source_function.source_function_integral(&psi_norm_flat, ff_prime_exact);
                let integrand: Array1<f64> = &mask_flat * &ff_prime_integral / &flat_r;
                constraint_values_from_exact_source_functions[i_constraint] = (d_psi / f_vac) * d_area * integrand.sum();
            }

            // Store sensor value: the measurement which `GradShafranov.copy_from_magnetics_ids` copied onto this time-slice. The data dictionary
            // has a single diamagnetic flux constraint, so at most one diamagnetic loop is fitted
            s_measured[i_constraint] = diamagnetic_flux_constraint.measured;

            // Store weights
            constraint_weights[i_constraint] = diamagnetic_flux_constraint.weight / diamagnetic_flux_constraint.expected_value;

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add rogowski_coils to fitting matrix
        for i_sensor in 0..n_rog {
            let constraint: &EquilibriumConstraints0dIpLike = &rogowski_coil_constraints[i_rogowski_coil_fitted[i_sensor]];

            // This Rogowski coil's Greens tables, which `GradShafranov.greens_with_magnetics` calculated, found by the name of its constraint
            let greens: &GreensRogowskiCoil = greens_tables.rogowski_coil(&constraint.name);
            let greens_plasma: ArrayView1<f64> = greens
                .plasma
                .view()
                .into_shape_with_order(n_grid)
                .expect("fit_and_update_current: `greens_tables/rogowski_coil(:)/plasma` is not (n_z, n_r)"); // shape = [n_z * n_r]
            let greens_d_plasma_d_z: ArrayView1<f64> = greens
                .d_plasma_d_z
                .view()
                .into_shape_with_order(n_grid)
                .expect("fit_and_update_current: `greens_tables/rogowski_coil(:)/d_plasma_d_z` is not (n_z, n_r)"); // shape = [n_z * n_r]

            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                fitting_matrix[(i_constraint, i_p_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_plasma * &mask_flat * p_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_p_prime_dof) * &flat_r).sum();
            }

            // ff_prime degrees of freedom
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_plasma * &mask_flat * ff_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_ff_prime_dof)
                        / (MU_0 * &flat_r))
                        .sum();
            }

            // Add passive degrees of freedom
            for i_passive_dof in 0..n_passive_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + i_passive_dof)] = greens.pf_passive[i_passive_dof];
            }

            // Vertical stability (using previous iteration)
            if vertical_feedback {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + n_passive_dof)] = d_area * (&greens_d_plasma_d_z * &j_2d_flat).sum();
            }

            // PF coil component
            let tmp: Array1<f64> = &greens.pf_active * &pf_coil_currents;
            constraint_values_from_coils[i_constraint] = tmp.sum();

            // Exact source function component
            constraint_values_from_exact_source_functions[i_constraint] = d_area * (&greens_plasma * &j_exact_flat).sum();

            // Store sensor values: the measurement which `GradShafranov.copy_from_magnetics_ids` copied onto this time-slice
            s_measured[i_constraint] = constraint.measured;

            // Store weights
            constraint_weights[i_constraint] = constraint.weight / constraint.expected_value;

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add isoflux to fitting matrix
        for i_sensor in 0..n_isoflux {
            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                fitting_matrix[(i_constraint, i_p_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_isoflux_grid.slice(s![.., i_sensor])
                        * &mask_flat
                        * p_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_p_prime_dof)
                        * &flat_r)
                        .sum();
            }

            // ff_prime degrees of freedom
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_isoflux_grid.slice(s![.., i_sensor])
                        * &mask_flat
                        * ff_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_ff_prime_dof)
                        / (MU_0 * &flat_r))
                        .sum();
            }

            // Add passive degrees of freedom
            for i_passive_dof in 0..n_passive_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + i_passive_dof)] = greens_isoflux_passives[(i_passive_dof, i_sensor)];
            }

            // Vertical stability (using previous iteration)
            // TODO: check vertical stability for isoflux!!!!
            if vertical_feedback {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + n_passive_dof)] =
                    0.0 * d_area * (&greens_d_isoflux_dz.slice(s![.., i_sensor]) * &j_2d_flat).sum();
            }

            // PF coil component
            let tmp: Array1<f64> = &greens_isoflux_pf.slice(s![.., i_sensor]) * &pf_coil_currents;
            constraint_values_from_coils[i_constraint] = tmp.sum();

            // Exact source function component
            constraint_values_from_exact_source_functions[i_constraint] = d_area * (&greens_isoflux_grid.slice(s![.., i_sensor]) * &j_exact_flat).sum();

            // Store sensor values: the flux difference between the two points, which is zero as they lie on the same flux surface
            s_measured[i_constraint] = isoflux.measured[i_sensor];

            // Store weights
            constraint_weights[i_constraint] = isoflux.weight[i_sensor] / isoflux.expected_value[i_sensor];

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add isoflux_boundary to fitting matrix.
        // Each constraint is the flux at its point minus the flux at the bounding point, the x-point or limit point which
        // `update_psi_and_geometry` found, which is zero when the point lies on the boundary. The flux at the bounding point is the
        // boundary flux, `psi_b`, which depends on the degrees of freedom as much as the flux at the point does: fitting the flux at the
        // point to `psi_b` held fixed would miss that `psi_b` moves with the fit, and can push the boundary away from the point.
        // An x-point is a stationary point of the flux, and a limit point is a fixed point on the limiter, so either way, to first
        // order, `psi_b` changes as the flux at the bounding point's present position does.
        if n_isoflux_boundary > 0 {
            // The bounding point's Greens tables, interpolated from the grid's, `greens_tables/grid`, in the same way as `psi_b` is from
            // the flux on the grid: bicubically, from the value and the derivatives at the corners of the grid cell holding the point.
            // So the fit sees `psi_b` change as `update_psi_and_geometry` will find it, apart from the vertical shift of the grid's flux,
            // `delta_z` (see `calculate_psi_and_derivatives`), which is small
            let bounding_r: f64 = self.time_slice.boundary.bounding.r;
            let bounding_z: f64 = self.time_slice.boundary.bounding.z;
            let n_r: usize = r.len();
            let n_z: usize = z.len();
            // The grid cell holding the bounding point, which lies on the grid; a point on the grid's last row or column is in the cell
            // before it
            let i_r_left: usize = (((bounding_r - r[0]) / d_r).floor() as usize).min(n_r - 2);
            let i_z_lower: usize = (((bounding_z - z[0]) / d_z).floor() as usize).min(n_z - 2);
            let bicubic_weights: BicubicWeights = BicubicInterpolator::weights(d_r, d_z, (bounding_r - r[i_r_left]) / d_r, (bounding_z - z[i_z_lower]) / d_z);

            // With the plasma current in each grid cell, flattened like `greens_with_grid`. The grid's tables, `greens_tables/grid/plasma`,
            // are stored for the conductors in the lowest row, so a corner sees a conductor as at its offset above it. The tables which
            // are odd in `z`, `d_psi_d_z` and `d2_psi_d_r_d_z`, change sign for a corner below the conductor
            let greens_grid_plasma: &GreensGridPlasma = &greens_tables.grid.plasma;
            let mut greens_bounding_point_grid: Array1<f64> = Array1::zeros(n_grid);
            let n_corner_r: usize = 2;
            let n_corner_z: usize = 2;
            for i_corner_z in 0..n_corner_z {
                for i_corner_r in 0..n_corner_r {
                    let corner_i_r: usize = i_r_left + i_corner_r;
                    let corner_i_z: usize = i_z_lower + i_corner_z;
                    let weight_psi: f64 = bicubic_weights.f[(i_corner_z, i_corner_r)];
                    let weight_d_psi_d_r: f64 = bicubic_weights.d_f_d_x[(i_corner_z, i_corner_r)];
                    let weight_d_psi_d_z: f64 = bicubic_weights.d_f_d_y[(i_corner_z, i_corner_r)];
                    let weight_d2_psi_d_r_d_z: f64 = bicubic_weights.d2_f_d_x_d_y[(i_corner_z, i_corner_r)];
                    for i_cur_z in 0..n_z {
                        let i_offset_z: usize = corner_i_z.abs_diff(i_cur_z);
                        let odd_sign: f64 = if corner_i_z >= i_cur_z { 1.0 } else { -1.0 };
                        for i_cur_r in 0..n_r {
                            greens_bounding_point_grid[i_cur_z * n_r + i_cur_r] += weight_psi * greens_grid_plasma.psi[(i_offset_z, corner_i_r, i_cur_r)]
                                + weight_d_psi_d_r * greens_grid_plasma.d_psi_d_r[(i_offset_z, corner_i_r, i_cur_r)]
                                + odd_sign
                                    * (weight_d_psi_d_z * greens_grid_plasma.d_psi_d_z[(i_offset_z, corner_i_r, i_cur_r)]
                                        + weight_d2_psi_d_r_d_z * greens_grid_plasma.d2_psi_d_r_d_z[(i_offset_z, corner_i_r, i_cur_r)]);
                        }
                    }
                }
            }

            // A table on the grid, of a PF coil or of a passive degree of freedom, interpolated at the bounding point
            let interpolate_at_bounding_point = |psi: &Array2<f64>, d_psi_d_r: &Array2<f64>, d_psi_d_z: &Array2<f64>, d2_psi_d_r_d_z: &Array2<f64>| -> f64 {
                (&bicubic_weights.f * &psi.slice(s![i_z_lower..=i_z_lower + 1, i_r_left..=i_r_left + 1])).sum()
                    + (&bicubic_weights.d_f_d_x * &d_psi_d_r.slice(s![i_z_lower..=i_z_lower + 1, i_r_left..=i_r_left + 1])).sum()
                    + (&bicubic_weights.d_f_d_y * &d_psi_d_z.slice(s![i_z_lower..=i_z_lower + 1, i_r_left..=i_r_left + 1])).sum()
                    + (&bicubic_weights.d2_f_d_x_d_y * &d2_psi_d_r_d_z.slice(s![i_z_lower..=i_z_lower + 1, i_r_left..=i_r_left + 1])).sum()
            };

            // With each PF coil, in the order of `greens_tables/grid/pf_active`
            let n_pf: usize = greens_tables.grid.pf_active.len();
            let mut greens_bounding_point_pf: Array1<f64> = Array1::from_elem(n_pf, f64::NAN);
            for i_pf in 0..n_pf {
                let greens_grid_pf: &GreensGridPfActive = &greens_tables.grid.pf_active[i_pf];
                greens_bounding_point_pf[i_pf] = interpolate_at_bounding_point(
                    &greens_grid_pf.psi,
                    &greens_grid_pf.d_psi_d_r,
                    &greens_grid_pf.d_psi_d_z,
                    &greens_grid_pf.d2_psi_d_r_d_z,
                );
            }

            // With each passive degree of freedom, in the order of `greens_tables/grid/pf_passive(:)/dof(:)`
            let mut greens_bounding_point_passives: Array1<f64> = Array1::from_elem(n_passive_dof, f64::NAN);
            let mut i_dof_total: usize = 0;
            for i_greens_pf_passive in 0..n_greens_pf_passive {
                let n_dof: usize = greens_tables.grid.pf_passive[i_greens_pf_passive].dof.len();
                for i_dof in 0..n_dof {
                    let greens_grid_dof: &GreensGridPfPassiveDof = &greens_tables.grid.pf_passive[i_greens_pf_passive].dof[i_dof];
                    greens_bounding_point_passives[i_dof_total] = interpolate_at_bounding_point(
                        &greens_grid_dof.psi,
                        &greens_grid_dof.d_psi_d_r,
                        &greens_grid_dof.d_psi_d_z,
                        &greens_grid_dof.d2_psi_d_r_d_z,
                    );
                    i_dof_total += 1;
                }
            }

            for i_sensor in 0..n_isoflux_boundary {
                // The flux at the point minus the flux at the bounding point, from the plasma current in each grid cell
                let greens_difference_grid: Array1<f64> = &greens_isoflux_boundary_grid.slice(s![.., i_sensor]) - &greens_bounding_point_grid;

                // p_prime degrees of freedom
                for i_p_prime_dof in 0..n_p_prime_dof {
                    fitting_matrix[(i_constraint, i_p_prime_dof)] = 2.0
                        * PI
                        * d_area
                        * (&greens_difference_grid
                            * &mask_flat
                            * p_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_p_prime_dof)
                            * &flat_r)
                            .sum();
                }

                // ff_prime degrees of freedom
                for i_ff_prime_dof in 0..n_ff_prime_dof {
                    fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = 2.0
                        * PI
                        * d_area
                        * (&greens_difference_grid * &mask_flat * ff_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_ff_prime_dof)
                            / (MU_0 * &flat_r))
                            .sum();
                }

                // Add passive degrees of freedom
                for i_passive_dof in 0..n_passive_dof {
                    fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + i_passive_dof)] =
                        greens_isoflux_boundary_passives[(i_passive_dof, i_sensor)] - greens_bounding_point_passives[i_passive_dof];
                }

                // Vertical stability (using previous iteration)
                // TODO: check vertical stability for isoflux_boundary!!!! This is the point's term alone: the bounding point's would need
                // subtracting, as in the columns above
                if vertical_feedback {
                    fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + n_passive_dof)] =
                        0.0 * d_area * (&greens_d_isoflux_boundary_dz.slice(s![.., i_sensor]) * &j_2d_flat).sum();
                }

                // PF coil component
                let tmp: Array1<f64> = (&greens_isoflux_boundary_pf.slice(s![.., i_sensor]) - &greens_bounding_point_pf) * &pf_coil_currents;
                constraint_values_from_coils[i_constraint] = tmp.sum();

                // Exact source function component
                constraint_values_from_exact_source_functions[i_constraint] = d_area * (&greens_difference_grid * &j_exact_flat).sum();

                // Store sensor values: the flux difference between the point and the bounding point, which is zero as the point lies on
                // the boundary
                s_measured[i_constraint] = isoflux_boundary.measured[i_sensor];

                // Store weights
                constraint_weights[i_constraint] = isoflux_boundary.weight[i_sensor] / isoflux_boundary.expected_value[i_sensor];

                // Setup indexer for next sensor or constraint
                i_constraint += 1;
            }
        }

        // Add the fitted pressure constraints to fitting matrix
        // d(psi)/d(psi_norm)
        let d_psi_d_psi_norm: f64 = 1.0 / (psi_b - psi_a);

        'loop_over_pressure_sensors: for i_sensor in 0..n_pressure_sensors {
            let constraint: &EquilibriumConstraints0dPosition = &pressure_constraints[i_pressure_fitted[i_sensor]];

            // Find the value of psi_norm at the location of the pressure sensor
            let sensor_r: f64 = constraint.position.r;
            let sensor_z: f64 = constraint.position.z;

            // Find the nearest grid point to the sensor location
            let i_r_nearest: usize = (r - sensor_r).abs().argmin().unwrap();
            let i_z_nearest: usize = (z - sensor_z).abs().argmin().unwrap();

            // Find the four corner grid points surrounding the pressure sensor
            let i_r_nearest_left: usize;
            let i_r_nearest_right: usize;
            let i_z_nearest_lower: usize;
            let i_z_nearest_upper: usize;
            if sensor_r > r[i_r_nearest] {
                i_r_nearest_left = i_r_nearest;
                i_r_nearest_right = i_r_nearest + 1;
            } else {
                i_r_nearest_left = i_r_nearest - 1;
                i_r_nearest_right = i_r_nearest;
            }
            if sensor_z > z[i_z_nearest] {
                i_z_nearest_lower = i_z_nearest;
                i_z_nearest_upper = i_z_nearest + 1;
            } else {
                i_z_nearest_lower = i_z_nearest - 1;
                i_z_nearest_upper = i_z_nearest;
            }

            // Gather psi and its gradients at the four corner grid points surrounding the magnetic axis
            let f: ArrayView2<f64> = psi_2d.slice(s![i_z_nearest_lower..=i_z_nearest_upper, i_r_nearest_left..=i_r_nearest_right]);
            let d_f_d_r: ArrayView2<f64> = d_psi_d_r_2d.slice(s![i_z_nearest_lower..=i_z_nearest_upper, i_r_nearest_left..=i_r_nearest_right]);
            let d_f_d_z: ArrayView2<f64> = d_psi_d_z_2d.slice(s![i_z_nearest_lower..=i_z_nearest_upper, i_r_nearest_left..=i_r_nearest_right]);
            let d2_f_d_r_d_z: ArrayView2<f64> = d2_psi_d_r_d_z_2d.slice(s![i_z_nearest_lower..=i_z_nearest_upper, i_r_nearest_left..=i_r_nearest_right]);

            // Create a bicubic interpolator
            let bicubic_interpolator: BicubicInterpolator = BicubicInterpolator::new(d_r, d_z, f, d_f_d_r, d_f_d_z, d2_f_d_r_d_z);

            // Find psi at the pressure sensor
            let x: f64 = (sensor_r - r[i_r_nearest_left]) / d_r;
            let y: f64 = (sensor_z - z[i_z_nearest_lower]) / d_z;
            let psi_at_sensor: f64 = bicubic_interpolator.interpolate(x, y);

            let psi_norm_at_sensor: f64 = (psi_at_sensor - psi_a) / (psi_b - psi_a);
            if !(0.0..=1.0).contains(&psi_norm_at_sensor) {
                println!(
                    "Warning: pressure constraint {} is outside of the plasma boundary (psi_norm = {})",
                    constraint.name, psi_norm_at_sensor
                );
                // Skip to the next sensor
                continue 'loop_over_pressure_sensors;
            }

            let psi_norm_from_sensor_to_boundary: Array1<f64> = Array1::from_vec(vec![psi_norm_at_sensor, 1.0]);

            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                // Indefinitive integral of p_prime = pressure
                let indefinite_integral_p_prime: Array1<f64> =
                    p_prime_source_function.source_function_integral_single_dof(&psi_norm_from_sensor_to_boundary, i_p_prime_dof);

                // The constant of integration is zero pressure at the boundary; or this can be thought of as a definite integral from the sensor to the boundary
                // let definite_integral_p_prime: f64 = indefinite_integral_p_prime[1] - indefinite_integral_p_prime[0];
                let definite_integral_p_prime: f64 = indefinite_integral_p_prime[0] - indefinite_integral_p_prime[1];

                // Add to fitting matrix
                fitting_matrix[(i_constraint, i_p_prime_dof)] = definite_integral_p_prime / d_psi_d_psi_norm;
            }

            // Exact source function component
            if let Some(p_prime_exact) = &p_prime_exact_dof_values {
                let indefinite_integral_p_prime: Array1<f64> =
                    p_prime_source_function.source_function_integral(&psi_norm_from_sensor_to_boundary, p_prime_exact);
                let definite_integral_p_prime: f64 = indefinite_integral_p_prime[0] - indefinite_integral_p_prime[1];
                constraint_values_from_exact_source_functions[i_constraint] = definite_integral_p_prime / d_psi_d_psi_norm;
            }

            // The edge pressure's degree of freedom. The integral above is taken from the boundary to the constraint, so the constant of
            // integration, the pressure on the boundary, adds to the pressure at every constraint equally
            if pressure_edge_free {
                fitting_matrix[(i_constraint, i_dof_pressure_edge)] = 1.0;
            }

            // Vertical stability (not for pressure sensors)
            // TODO: should there be vertical stability for pressure sensors? I don't think so?

            // Store sensor values
            s_measured[i_constraint] = constraint.measured;

            // Store weights
            constraint_weights[i_constraint] = constraint.weight / constraint.expected_value;

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add the fitted flux-surface averaged parallel current constraints to the fitting matrix. Each is on its flux surface,
        // `position/psi_norm`, where
        //     <J . B> / B0 = 2 pi (F p' + <B ** 2> F F' / (mu_0 F)) / B0
        // which, with `F` and `<B ** 2>` held at the constraint's `f` and `gm5`, those of the equilibrium `measured` was calculated on, is
        // linear in the coefficients of `p'` and `F F'`, and needs no Greens function
        let b0: f64 = self.vacuum_toroidal_field_b0;
        for i_j_parallel in 0..n_j_parallel_constraints {
            let constraint: &EquilibriumConstraints0dPosition = &j_parallel_constraints[i_j_parallel_fitted[i_j_parallel]];
            let psi_norm_here: Array1<f64> = Array1::from_vec(vec![constraint.position.psi_norm]);
            let p_prime_coefficient: f64 = 2.0 * PI * constraint.f / b0;
            let ff_prime_coefficient: f64 = 2.0 * PI * constraint.gm5 / (MU_0 * constraint.f * b0);

            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                fitting_matrix[(i_constraint, i_p_prime_dof)] =
                    p_prime_coefficient * p_prime_source_function.source_function_value_single_dof(&psi_norm_here, i_p_prime_dof)[0];
            }

            // ff_prime degrees of freedom
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] =
                    ff_prime_coefficient * ff_prime_source_function.source_function_value_single_dof(&psi_norm_here, i_ff_prime_dof)[0];
            }

            // Exact source function component
            let mut value_from_exact_source_functions: f64 = 0.0;
            if let Some(p_prime_exact) = &p_prime_exact_dof_values {
                value_from_exact_source_functions += p_prime_coefficient * p_prime_source_function.source_function_value(&psi_norm_here, p_prime_exact)[0];
            }
            if let Some(ff_prime_exact) = &ff_prime_exact_dof_values {
                value_from_exact_source_functions += ff_prime_coefficient * ff_prime_source_function.source_function_value(&psi_norm_here, ff_prime_exact)[0];
            }
            constraint_values_from_exact_source_functions[i_constraint] = value_from_exact_source_functions;

            // The passive conductors, the PF coils and the vertical position do not enter: the constraint is on a flux surface, wherever it is

            // Store sensor values
            s_measured[i_constraint] = constraint.measured;

            // Store weights
            constraint_weights[i_constraint] = constraint.weight / constraint.expected_value;

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add the stationary points to the fitting matrix, two constraints each, `d(psi)/d(r) = 0` and `d(psi)/d(z) = 0`
        for i_sensor in 0..n_stationary_point_constraints {
            // p_prime degrees of freedom
            for i_p_prime_dof in 0..n_p_prime_dof {
                fitting_matrix[(i_constraint, i_p_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_stationary_point_grid.slice(s![.., i_sensor])
                        * &mask_flat
                        * p_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_p_prime_dof)
                        * &flat_r)
                        .sum();
            }

            // ff_prime degrees of freedom
            for i_ff_prime_dof in 0..n_ff_prime_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + i_ff_prime_dof)] = 2.0
                    * PI
                    * d_area
                    * (&greens_stationary_point_grid.slice(s![.., i_sensor])
                        * &mask_flat
                        * ff_prime_source_function.source_function_value_single_dof(&psi_norm_flat, i_ff_prime_dof)
                        / (MU_0 * &flat_r))
                        .sum();
            }

            // Add passive degrees of freedom
            for i_passive_dof in 0..n_passive_dof {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + i_passive_dof)] = greens_stationary_point_passives[(i_passive_dof, i_sensor)];
            }

            // Vertical stability (using previous iteration)
            if vertical_feedback {
                fitting_matrix[(i_constraint, n_p_prime_dof + n_ff_prime_dof + n_passive_dof)] =
                    d_area * (&greens_d_stationary_point_dz.slice(s![.., i_sensor]) * &j_2d_flat).sum();
            }

            // PF coil component
            let tmp: Array1<f64> = &greens_stationary_point_pf.slice(s![.., i_sensor]) * &pf_coil_currents;
            constraint_values_from_coils[i_constraint] = tmp.sum();

            // Exact source function component
            constraint_values_from_exact_source_functions[i_constraint] =
                d_area * (&greens_stationary_point_grid.slice(s![.., i_sensor]) * &j_exact_flat).sum();

            // Store sensor values: `d(psi)/d(r)` and `d(psi)/d(z)` are zero at a stationary point
            s_measured[i_constraint] = stationary_point.measured[i_sensor];

            // Store weights
            constraint_weights[i_constraint] = stationary_point.weight[i_sensor] / stationary_point.expected_value[i_sensor];

            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Pressure sensor:
        // 1.) Find where the pressure sensors are located in `psi_norm`
        // 2.) Calculate the "sensor" measurement matrix:
        //     `pressure[psi_norm] = pressure_int_dof_01 * d(psi)/d(psi_norm) + pressure_int_dof_02 * d(psi)/d(psi_norm) + ... = measured_pressure`
        //     where `pressure_int_dof_xx` = integral from LCFS to psi_norm of basis function xx

        // Add p_prime_regularisation to fitting matrix
        let p_prime_regularisation: Array2<f64> = p_prime_source_function.source_function_regularisation(); // shape = [n_regularisation, n_dof]
        for i_regularisation in 0..n_p_prime_regularisation {
            // Add regularisation to fitting matrix
            fitting_matrix
                .slice_mut(s![i_constraint, 0..n_p_prime_dof])
                .assign(&p_prime_regularisation.slice(s![i_regularisation, ..]));
            // Store weights
            constraint_weights[i_constraint] = 1.0;
            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add ff_prime_regularisation to fitting matrix
        let ff_prime_regularisation: Array2<f64> = ff_prime_source_function.source_function_regularisation(); // shape = [n_regularisation, n_dof]
        for i_regularisation in 0..n_ff_prime_regularisation {
            // Add regularisation to fitting matrix
            fitting_matrix
                .slice_mut(s![i_constraint, n_p_prime_dof..n_p_prime_dof + n_ff_prime_dof])
                .assign(&ff_prime_regularisation.slice(s![i_regularisation, ..]));
            // Store weights
            constraint_weights[i_constraint] = 1.0;
            // Setup indexer for next sensor or constraint
            i_constraint += 1;
        }

        // Add the passive regularisations to the fitting matrix, `constraints/pf_passive_current(i1)/regularisations`, each loop's
        // at its own degrees of freedom; the other passive degrees of freedom are left at zero
        let regularisation_scaling: f64 = 0.001 * PI; // This regularisation_scaling factor need improving and explaining!

        // Where this loop's degrees of freedom start, among the passive degrees of freedom
        let mut i_passive_dof_start: usize = 0;
        for i_loop in 0..n_loop {
            let n_dof_this_loop: usize = pf_passive_currents[i_loop].dof.len();
            let n_regularisation_this_loop: usize = pf_passive_currents[i_loop].regularisations.nrows();
            for i_regularisation in 0..n_regularisation_this_loop {
                // Add this loop's degrees of freedom
                fitting_matrix
                    .slice_mut(s![
                        i_constraint,
                        n_p_prime_dof + n_ff_prime_dof + i_passive_dof_start..n_p_prime_dof + n_ff_prime_dof + i_passive_dof_start + n_dof_this_loop
                    ])
                    .assign(&pf_passive_currents[i_loop].regularisations.row(i_regularisation));

                // Add weight
                constraint_weights[i_constraint] = pf_passive_currents[i_loop].regularisations_weight[i_regularisation] * regularisation_scaling;

                // Setup indexer for next sensor or constraint
                i_constraint += 1;
            }

            // The next loop's degrees of freedom follow this loop's
            i_passive_dof_start += n_dof_this_loop;
        }

        // Add the edge pressure's prior to the fitting matrix, the row `regularisation_weight * pressure_edge = 0`. It stops the edge pressure
        // running away when no pressure constraint lies inside the plasma, when its column would otherwise be empty and the least-squares
        // problem rank-deficient
        if pressure_edge_free {
            fitting_matrix[(i_constraint, i_dof_pressure_edge)] = 1.0;

            // Store weights; it is the last row written
            constraint_weights[i_constraint] = settings_pressure_edge.regularisation_weight;
        }

        // The exact source functions are known, so either their contribution is the column of
        // their fitted amplitude, or it moves to the right hand side, alongside the PF coils
        let mut b: Array1<f64> = &constraint_weights * &s_measured - &constraint_weights * &constraint_values_from_coils;
        if n_exact_amplitude_dof == 1 {
            fitting_matrix.column_mut(n_dof - 1).assign(&constraint_values_from_exact_source_functions);
        } else {
            b -= &(&constraint_weights * &constraint_values_from_exact_source_functions);
        }

        // Solve for the least squares problem for the source function coefficients, passive currents, and vertical stability
        let a: Array2<f64> = Array2::from_diag(&constraint_weights).dot(&fitting_matrix); // matrix-matrix multiplication

        fn l2_norm(v: ArrayView1<f64>) -> f64 {
            // Sum of squares of the elements in the vector
            let sum_of_squares: f64 = v.iter().map(|&x| x * x).sum();
            // Take the square root to get the L2 norm
            sum_of_squares.sqrt()
        }

        // There can be nothing to fit. In a forward solve with no passives and no plasma current
        // constraint that is the case until the vertical feedback is switched on
        let dof_values: Array1<f64> = if n_dof == 0 || n_constraints == 0 {
            Array1::zeros(n_dof)
        } else {
            // Preconditioner
            let n_cols: usize = a.ncols();

            // Compute the L2 norm for each column and fill the diagonal of D
            let mut d: Array2<f64> = Array2::zeros((n_cols, n_cols)); // Initialize a square matrix D with zeros
            for i in 0..n_cols {
                let norm: f64 = l2_norm(a.column(i));
                // Fill the diagonal of D with the inverse of the norm, or 0.0 if the norm is zero
                if norm > 0.0 {
                    d[(i, i)] = 1.0 / norm;
                } else {
                    println!("Warning: norm of column {} is zero, setting preconditioner to zero.", i);
                    d[(i, i)] = 0.0;
                }
            }

            let a_preconditioned: Array2<f64> = a.dot(&d);

            // SVD-based least squares solve using faer (equivalent to LAPACK dgelss)
            let (m_usize, n_usize) = a_preconditioned.dim();
            let a_faer: faer::Mat<f64> = faer::Mat::from_fn(m_usize, n_usize, |i, j| a_preconditioned[(i, j)]);
            let b_faer: faer::Mat<f64> = faer::Mat::from_fn(m_usize, 1, |i, _| b[i]);

            let svd: FaerSvd<f64> = FaerSvd::new_thin(a_faer.as_ref()).unwrap();
            let x_faer: faer::Mat<f64> = svd.solve_lstsq(b_faer.as_ref());

            let mut d_new_vec: Vec<f64> = Vec::with_capacity(n_dof);
            for i_dof in 0..n_dof {
                d_new_vec.push(x_faer[(i_dof, 0)]);
            }
            let d_new: Array1<f64> = Array1::from_vec(d_new_vec);

            // Compute the condition number from SVD singular values
            let s_col = svd.S().column_vector();
            let mut s: Vec<f64> = Vec::with_capacity(s_col.nrows());
            for i_singular_value in 0..s_col.nrows() {
                s.push(s_col[i_singular_value]);
            }
            if let (Some(&sigma_max), Some(&sigma_min)) = (s.first(), s.iter().rfind(|&&x| x > 0.0)) {
                let _condition_number: f64 = sigma_max / sigma_min;
            } else {
                println!("Matrix is rank-deficient or singular, condition number is undefined.");
            }

            d.dot(&d_new) // `d` is the preconditioning matrix
        };

        // // Could add Anderson mixing here??????????????
        // if i_iter > 3 {
        //     dof_values = 0.6 * &dof_values + 0.4 * &dof_values_previous;
        // }
        // let dof_values_old: Array1<f64> = dof_values.clone();

        // // Add Anderson mixing. Will this help???  // NO: Anderson mixing does not seem to help!!
        // if i_iter > 3 {
        //     dof_values = 0.3 * &dof_values + 0.7 * &dof_values_previous;
        // }

        // The amplitude of the exact source functions; the coefficients stored for them are the
        // exact ones times this
        let exact_amplitude: f64 = if n_exact_amplitude_dof == 1 { dof_values[n_dof - 1] } else { 1.0 };

        // Extract p_prime
        let p_prime_dof_values: Array1<f64> = match &p_prime_exact_dof_values {
            Some(p_prime_exact) => p_prime_exact * exact_amplitude,
            None => dof_values.slice(s![0..n_p_prime_dof]).to_owned(),
        };
        self.time_slice.source_functions.p_prime.coefficients = p_prime_dof_values;

        // Extract ff_prime
        let ff_prime_dof_values: Array1<f64> = match &ff_prime_exact_dof_values {
            Some(ff_prime_exact) => ff_prime_exact * exact_amplitude,
            None => dof_values.slice(s![n_p_prime_dof..n_p_prime_dof + n_ff_prime_dof]).to_owned(),
        };
        self.time_slice.source_functions.ff_prime.coefficients = ff_prime_dof_values;

        // Extract passive currents
        let passive_dof_values: Array1<f64> = dof_values
            .slice(s![n_p_prime_dof + n_ff_prime_dof..n_p_prime_dof + n_ff_prime_dof + n_passive_dof])
            .to_owned();
        self.passive_dof_values = passive_dof_values;

        // Extract vertical stability
        let delta_z: f64 = if vertical_feedback {
            dof_values[n_p_prime_dof + n_ff_prime_dof + n_passive_dof]
        } else {
            0.0
        };

        self.time_slice.convergence.delta_z = delta_z;

        // Extract the edge pressure. When it is not a free parameter of the fit, `p'` is integrated with `p(psi_norm = 1) = 0`, as it always was
        self.time_slice.source_functions.pressure_edge = if pressure_edge_free { dof_values[i_dof_pressure_edge] } else { 0.0 };

        // Calculate j_2d
        self.calculate_j();
        let j_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].j_phi;

        // Total plasma current
        // TODO: do we actually need to calculate Ip at every iteration?
        let i_2d: Array2<f64> = j_2d * d_area;
        let ip: f64 = i_2d.sum();
        self.time_slice.global_quantities.ip = ip;

        // // Write the time-slice to numpy files for debugging
        // self._write_time_slice_to_file(i_iter);
    }

    /// Calculate the poloidal flux, psi, in the 2d (r, z) grid.
    ///
    /// 1. Calculate the "unshifted" flux and the required derivatives (9 fields):
    ///     * `psi_unshifted`
    ///     * `d_psi_d_r_unshifted`
    ///     * `d_psi_d_z_unshifted`
    ///     * `d2_psi_d_r2_unshifted`
    ///     * `d2_psi_d_r_d_z_unshifted`
    ///     * `d2_psi_d_z2_unshifted`
    ///     * `d3_psi_d_r2_d_z_unshifted`
    ///     * `d3_psi_d_r_d_z2_unshifted`
    ///     * `d3_psi_d_z3_unshifted`
    /// 2. Apply the vertical stability correction (resulting in 6 fields):
    ///     * `psi = psi_unshifted + delta_z * d_psi_d_z_unshifted`
    ///     * `d_psi_d_r = d_psi_d_r_unshifted + delta_z * d2_psi_d_r_d_z_unshifted`
    ///     * `d_psi_d_z = d_psi_d_z_unshifted + delta_z * d2_psi_d_z2_unshifted`
    ///     * `d2_psi_d_r2 = d2_psi_d_r2_unshifted + delta_z * d3_psi_d_r2_d_z_unshifted`
    ///     * `d2_psi_d_r_d_z = d2_psi_d_r_d_z_unshifted + delta_z * d3_psi_d_r_d_z2_unshifted`
    ///     * `d2_psi_d_z2 = d2_psi_d_z2_unshifted + delta_z * d3_psi_d_z3_unshifted`
    ///
    ///    These are the derivatives we require for the bicubic interpolation to find the x-point and magnetic axis
    /// 3. Store the shifted flux and derivatives in the class.
    ///
    /// Only `psi` and its derivatives are used; `br` and `bz` do not appear.
    ///
    /// The plasma contribution is calculated with two GEMMs; see `PsiAndDerivativesGreens` for the
    /// reorganisation of the convolution over current sources.
    pub fn calculate_psi_and_derivatives(&mut self) {
        // Unpack from self
        let greens_tables: &PsiAndDerivativesGreens = self.psi_and_derivatives_greens;
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;
        let d_area: f64 = self.time_slice.profiles_2d[0].grid.d_area;
        let j_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].j_phi;
        // The PF coil currents, which `GradShafranov.copy_from_pf_active_ids` copied onto this time-slice, in the same order
        // as the Greens tables, which `solve_grad_shafranov` checked
        let pf_coil_currents: Array1<f64> = self.time_slice.constraints.pf_current(..).measured.to_array();
        let passive_dof_values: &Array1<f64> = &self.passive_dof_values;
        // NaN until the first inverse solve has run, which is when the vertical shift starts being
        // applied
        let delta_z: f64 = self.time_slice.convergence.delta_z;

        // ====================================================================
        // Part 1: the "unshifted" flux and derivatives
        // ====================================================================

        // Helper: contract a Greens matrix (n_z * n_r, n_dof) with a dof vector and reshape to (n_z, n_r)
        let contract = |g_matrix: &Array2<f64>, dof_values: &Array1<f64>| -> Array2<f64> {
            return g_matrix.dot(dof_values).to_shape((n_z, n_r)).unwrap().to_owned();
        };

        // PF coils
        // `psi` is precomputed (the PF currents are fixed within a time-slice);
        // the other fields are the Greens tables contracted with the PF currents
        let psi_2d_coils: &Array2<f64> = &self.time_slice.profiles_2d[0].psi_coils;
        let d_psi_d_r_2d_coils: Array2<f64> = contract(&greens_tables.g_d_psi_d_r_coils_matrix, &pf_coil_currents);
        let d_psi_d_z_2d_coils: Array2<f64> = contract(&greens_tables.g_d_psi_d_z_coils_matrix, &pf_coil_currents);
        let d2_psi_d_r2_2d_coils: Array2<f64> = contract(&greens_tables.g_d2_psi_d_r2_coils_matrix, &pf_coil_currents);
        let d2_psi_d_r_d_z_2d_coils: Array2<f64> = contract(&greens_tables.g_d2_psi_d_r_d_z_coils_matrix, &pf_coil_currents);
        let d2_psi_d_z2_2d_coils: Array2<f64> = contract(&greens_tables.g_d2_psi_d_z2_coils_matrix, &pf_coil_currents);
        let d3_psi_d_r2_d_z_2d_coils: Array2<f64> = contract(&greens_tables.g_d3_psi_d_r2_d_z_coils_matrix, &pf_coil_currents);
        let d3_psi_d_r_d_z2_2d_coils: Array2<f64> = contract(&greens_tables.g_d3_psi_d_r_d_z2_coils_matrix, &pf_coil_currents);
        let d3_psi_d_z3_2d_coils: Array2<f64> = contract(&greens_tables.g_d3_psi_d_z3_coils_matrix, &pf_coil_currents);

        // Passives: the Greens tables contracted with the passive degrees of freedom
        let psi_2d_passives: Array2<f64> = contract(&greens_tables.g_psi_passives_matrix, passive_dof_values);
        let d_psi_d_r_2d_passives: Array2<f64> = contract(&greens_tables.g_d_psi_d_r_passives_matrix, passive_dof_values);
        let d_psi_d_z_2d_passives: Array2<f64> = contract(&greens_tables.g_d_psi_d_z_passives_matrix, passive_dof_values);
        let d2_psi_d_r2_2d_passives: Array2<f64> = contract(&greens_tables.g_d2_psi_d_r2_passives_matrix, passive_dof_values);
        let d2_psi_d_r_d_z_2d_passives: Array2<f64> = contract(&greens_tables.g_d2_psi_d_r_d_z_passives_matrix, passive_dof_values);
        let d2_psi_d_z2_2d_passives: Array2<f64> = contract(&greens_tables.g_d2_psi_d_z2_passives_matrix, passive_dof_values);
        let d3_psi_d_r2_d_z_2d_passives: Array2<f64> = contract(&greens_tables.g_d3_psi_d_r2_d_z_passives_matrix, passive_dof_values);
        let d3_psi_d_r_d_z2_2d_passives: Array2<f64> = contract(&greens_tables.g_d3_psi_d_r_d_z2_passives_matrix, passive_dof_values);
        let d3_psi_d_z3_2d_passives: Array2<f64> = contract(&greens_tables.g_d3_psi_d_z3_passives_matrix, passive_dof_values);

        // Plasma: two GEMMs over the reorganised tables (see `PsiAndDerivativesGreens`). The two
        // matrices gather the current sources by (vertical offset, source radius):
        //     w_even[(i_z, i_offset_z * n_r + i_cur_r)] = d_area * (j_below + j_above)
        //     w_odd[(i_z, i_offset_z * n_r + i_cur_r)]  = d_area * (j_below - j_above)
        // where `j_below = j_2d[(i_z - i_offset_z, i_cur_r)]` (a source below the grid point) and
        // `j_above = j_2d[(i_z + i_offset_z, i_cur_r)]` (a source at or above the grid point).
        // The odd kernels (`d_psi_d_z`, `d2_psi_d_r_d_z`) change sign with the source side:
        // sources with `i_z <= i_cur_z` enter with -1
        //
        // Every element of both is assigned below, so they are filled with `NaN` rather than zeros:
        // an element the loop fails to write then propagates a visible `NaN` into `psi` instead of
        // silently contributing nothing
        let mut w_even: Array2<f64> = Array2::from_elem((n_z, n_z * n_r), f64::NAN);
        let mut w_odd: Array2<f64> = Array2::from_elem((n_z, n_z * n_r), f64::NAN);
        for i_z in 0..n_z {
            for i_offset_z in 0..n_z {
                let i_column_start: usize = i_offset_z * n_r;

                // Source below the grid point: i_cur_z = i_z - i_offset_z (excluding i_offset_z = 0)
                let i_cur_z_below: Option<usize> = if i_offset_z > 0 && i_z >= i_offset_z { Some(i_z - i_offset_z) } else { None };

                // Source at or above the grid point: i_cur_z = i_z + i_offset_z (including i_offset_z = 0)
                let i_cur_z_above: Option<usize> = if i_z + i_offset_z < n_z { Some(i_z + i_offset_z) } else { None };

                for i_cur_r in 0..n_r {
                    let j_below: f64 = match i_cur_z_below {
                        Some(i_cur_z) => d_area * j_2d[(i_cur_z, i_cur_r)],
                        None => 0.0,
                    };
                    let j_above: f64 = match i_cur_z_above {
                        Some(i_cur_z) => d_area * j_2d[(i_cur_z, i_cur_r)],
                        None => 0.0,
                    };
                    // The leading `0.0 +` is not redundant. It reproduces the zero-initialised
                    // accumulator these two lines used to start from, which matters because
                    // `j_phi` holds `-0.0` outside the mask (a negative `p_prime` times a zero
                    // mask). `0.0 + -0.0` is `+0.0`, so dropping it would flip the sign of those
                    // zeros and stop this being a bit-for-bit no-op
                    w_even[(i_z, i_column_start + i_cur_r)] = 0.0 + j_below + j_above;
                    w_odd[(i_z, i_column_start + i_cur_r)] = 0.0 + j_below - j_above;
                }
            }
        }

        // GEMMs, using `faer`. `Par::rayon(0)` - the whole pool - unconditionally. This runs
        // inside the caller's parallel loop over time-slices, so it looks like nested parallelism
        // worth avoiding, but it is not: measured with `Par::Seq` at 8, 16 and 32 threads it is
        // slightly *slower* at every count (e.g. 8 threads 120.3 s vs 124.8 s over the solve),
        // because with the pool already saturated by the outer loop faer runs the GEMM inline. At
        // a single time-slice the outer loop provides no parallelism and this is the only thing
        // keeping the cores busy. Unconditional is right for both regimes.
        let mut plasma_even: faer::Mat<f64> = faer::Mat::zeros(n_z, 5 * n_r);
        matmul(
            plasma_even.as_mut(),
            Accum::Replace,
            MatRef::from_row_major_slice(w_even.as_slice().unwrap(), n_z, n_z * n_r),
            MatRef::from_row_major_slice(greens_tables.g_even_plasma_by_offset.as_slice().unwrap(), n_z * n_r, 5 * n_r),
            1.0,
            Par::rayon(0),
        );
        let mut plasma_odd: faer::Mat<f64> = faer::Mat::zeros(n_z, 4 * n_r);
        matmul(
            plasma_odd.as_mut(),
            Accum::Replace,
            MatRef::from_row_major_slice(w_odd.as_slice().unwrap(), n_z, n_z * n_r),
            MatRef::from_row_major_slice(greens_tables.g_odd_plasma_by_offset.as_slice().unwrap(), n_z * n_r, 4 * n_r),
            1.0,
            Par::rayon(0),
        );

        // Assemble the unshifted fields (coils + passives + plasma).
        // The `plasma_even` / `plasma_odd` column blocks follow the concatenation order
        // documented on `PsiAndDerivativesGreens`
        let mut psi_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d_psi_d_r_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d_psi_d_z_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d2_psi_d_r2_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d2_psi_d_r_d_z_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d2_psi_d_z2_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d3_psi_d_r2_d_z_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d3_psi_d_r_d_z2_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        let mut d3_psi_d_z3_2d_unshifted: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
        for i_z in 0..n_z {
            for i_r in 0..n_r {
                psi_2d_unshifted[(i_z, i_r)] = psi_2d_coils[(i_z, i_r)] + psi_2d_passives[(i_z, i_r)] + plasma_even[(i_z, i_r)];
                d_psi_d_r_2d_unshifted[(i_z, i_r)] = d_psi_d_r_2d_coils[(i_z, i_r)] + d_psi_d_r_2d_passives[(i_z, i_r)] + plasma_even[(i_z, n_r + i_r)];
                d2_psi_d_r2_2d_unshifted[(i_z, i_r)] =
                    d2_psi_d_r2_2d_coils[(i_z, i_r)] + d2_psi_d_r2_2d_passives[(i_z, i_r)] + plasma_even[(i_z, 2 * n_r + i_r)];
                d2_psi_d_z2_2d_unshifted[(i_z, i_r)] =
                    d2_psi_d_z2_2d_coils[(i_z, i_r)] + d2_psi_d_z2_2d_passives[(i_z, i_r)] + plasma_even[(i_z, 3 * n_r + i_r)];
                d3_psi_d_r_d_z2_2d_unshifted[(i_z, i_r)] =
                    d3_psi_d_r_d_z2_2d_coils[(i_z, i_r)] + d3_psi_d_r_d_z2_2d_passives[(i_z, i_r)] + plasma_even[(i_z, 4 * n_r + i_r)];
                d_psi_d_z_2d_unshifted[(i_z, i_r)] = d_psi_d_z_2d_coils[(i_z, i_r)] + d_psi_d_z_2d_passives[(i_z, i_r)] + plasma_odd[(i_z, i_r)];
                d2_psi_d_r_d_z_2d_unshifted[(i_z, i_r)] =
                    d2_psi_d_r_d_z_2d_coils[(i_z, i_r)] + d2_psi_d_r_d_z_2d_passives[(i_z, i_r)] + plasma_odd[(i_z, n_r + i_r)];
                d3_psi_d_r2_d_z_2d_unshifted[(i_z, i_r)] =
                    d3_psi_d_r2_d_z_2d_coils[(i_z, i_r)] + d3_psi_d_r2_d_z_2d_passives[(i_z, i_r)] + plasma_odd[(i_z, 2 * n_r + i_r)];
                d3_psi_d_z3_2d_unshifted[(i_z, i_r)] =
                    d3_psi_d_z3_2d_coils[(i_z, i_r)] + d3_psi_d_z3_2d_passives[(i_z, i_r)] + plasma_odd[(i_z, 3 * n_r + i_r)];
            }
        }

        // ====================================================================
        // Part 2: apply the vertical stability correction
        // ====================================================================
        // `delta_z` is unset before the first inverse solve (and 0.0 while the vertical feedback is off)
        let psi_2d: Array2<f64>;
        let d_psi_d_r_2d: Array2<f64>;
        let d_psi_d_z_2d: Array2<f64>;
        let d2_psi_d_r2_2d: Array2<f64>;
        let d2_psi_d_r_d_z_2d: Array2<f64>;
        let d2_psi_d_z2_2d: Array2<f64>;
        if delta_z.is_nan() {
            psi_2d = psi_2d_unshifted;
            d_psi_d_r_2d = d_psi_d_r_2d_unshifted;
            d_psi_d_z_2d = d_psi_d_z_2d_unshifted;
            d2_psi_d_r2_2d = d2_psi_d_r2_2d_unshifted;
            d2_psi_d_r_d_z_2d = d2_psi_d_r_d_z_2d_unshifted;
            d2_psi_d_z2_2d = d2_psi_d_z2_2d_unshifted;
        } else {
            psi_2d = psi_2d_unshifted + delta_z * &d_psi_d_z_2d_unshifted;
            d_psi_d_r_2d = d_psi_d_r_2d_unshifted + delta_z * &d2_psi_d_r_d_z_2d_unshifted;
            d_psi_d_z_2d = d_psi_d_z_2d_unshifted + delta_z * &d2_psi_d_z2_2d_unshifted;
            d2_psi_d_r2_2d = d2_psi_d_r2_2d_unshifted + delta_z * &d3_psi_d_r2_d_z_2d_unshifted;
            d2_psi_d_r_d_z_2d = d2_psi_d_r_d_z_2d_unshifted + delta_z * &d3_psi_d_r_d_z2_2d_unshifted;
            d2_psi_d_z2_2d = d2_psi_d_z2_2d_unshifted + delta_z * &d3_psi_d_z3_2d_unshifted;
        }

        // ====================================================================
        // Part 3: store the shifted flux and derivatives in the class
        // ====================================================================
        self.time_slice.profiles_2d[0].psi = psi_2d;
        self.time_slice.profiles_2d[0].d_psi_d_r = d_psi_d_r_2d;
        self.time_slice.profiles_2d[0].d_psi_d_z = d_psi_d_z_2d;
        self.time_slice.profiles_2d[0].d2_psi_d_r2 = d2_psi_d_r2_2d;
        self.time_slice.profiles_2d[0].d2_psi_d_r_d_z = d2_psi_d_r_d_z_2d;
        self.time_slice.profiles_2d[0].d2_psi_d_z2 = d2_psi_d_z2_2d;
    }

    fn calculate_j(&mut self) {
        // Unpack from self
        let mesh_r: &Array2<f64> = &self.time_slice.profiles_2d[0].r;
        let psi_norm_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].psi_norm;
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;
        let mask: &Array2<f64> = &self.time_slice.profiles_2d[0].mask;
        let p_prime_source_function: &Arc<dyn SourceFunctionTraits + Send + Sync> = &self.p_prime_source_function;
        let ff_prime_source_function: &Arc<dyn SourceFunctionTraits + Send + Sync> = &self.ff_prime_source_function;

        // Calculate profiles
        let psi_norm_flat: Array1<f64> = psi_norm_2d.flatten().to_owned();

        let p_prime_dof_values: &Array1<f64> = &self.time_slice.source_functions.p_prime.coefficients;
        let ff_prime_dof_values: &Array1<f64> = &self.time_slice.source_functions.ff_prime.coefficients;

        let p_prime_2d: Array2<f64> = p_prime_source_function
            .source_function_value(&psi_norm_flat, p_prime_dof_values)
            .to_shape((n_z, n_r))
            .unwrap()
            .to_owned();
        let j_2d_p_prime: Array2<f64> = 2.0 * PI * mesh_r * p_prime_2d * mask;

        let ff_prime_2d: Array2<f64> = ff_prime_source_function
            .source_function_value(&psi_norm_flat, ff_prime_dof_values)
            .to_shape((n_z, n_r))
            .unwrap()
            .to_owned();
        let j_2d_ff_prime: Array2<f64> = 2.0 * PI * ff_prime_2d * mask / (MU_0 * mesh_r);

        // Calculate j_2d
        let j_2d: Array2<f64> = j_2d_p_prime + j_2d_ff_prime;
        self.time_slice.profiles_2d[0].j_phi = j_2d;
    }

    /// Set this time-slice's starting `j_phi`, `psi_coils` and magnetic-axis position.
    ///
    /// The current-density seed is not built here: every input to it is shared between
    /// time-slices, so `grad_shafranov_solver` builds it once and this takes a borrow.
    /// `psi_coils` *is* per-time-slice, because it depends on this slice's measured PF currents.
    pub fn initialise_plasma_with_quadratic_current_density(&mut self) -> Result<(), String> {
        // Unpack objects
        let initial_guess_cur_r: f64 = self.settings_equilibrium.initial_guess.cur_r;
        let initial_guess_cur_z: f64 = self.settings_equilibrium.initial_guess.cur_z;

        // The PF coil currents, which `GradShafranov.copy_from_pf_active_ids` copied onto this time-slice
        let pf_currents: Array1<f64> = self.time_slice.constraints.pf_current(..).measured.to_array();

        // Flux from the poloidal field coils, from the Greens tables, `greens_tables/grid/pf_active`. The coils are summed in that order,
        // which `solve_grad_shafranov` checked is the order of the PF coil currents
        let n_pf: usize = self.greens_tables.grid.pf_active.len();
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;

        let mut psi_2d_coils: Array2<f64> = Array2::zeros((n_z, n_r));
        for i_pf in 0..n_pf {
            let g_psi_coil: &Array2<f64> = &self.greens_tables.grid.pf_active[i_pf].psi;
            if g_psi_coil.is_empty() {
                return Err(format!("equilibrium_solve: `greens_tables/grid/pf_active({i_pf})/psi` unset"));
            }
            psi_2d_coils = psi_2d_coils + g_psi_coil * pf_currents[i_pf];
        }

        // The seed, built once by the caller. Cloned because each time-slice owns the `j_phi` it
        // then overwrites on every iteration
        let j_2d: Array2<f64> = match self.initial_j_2d {
            Ok(initial_j_2d) => initial_j_2d.clone(),
            Err(reason) => return Err(reason.clone()),
        };

        // Store in self
        self.time_slice.profiles_2d[0].j_phi = j_2d;
        self.time_slice.profiles_2d[0].psi_coils = psi_2d_coils;
        self.time_slice.global_quantities.magnetic_axis.r = initial_guess_cur_r;
        self.time_slice.global_quantities.magnetic_axis.z = initial_guess_cur_z;
        Ok(())
    }

    /// Calculate the Grad-Shafranov deviation
    /// In the Picard iteration we change the solution by the error,
    /// so what we are doing here is checking to see how much the solutions
    /// is changing by
    /// Takes its inputs as arguments rather than reading them off `&mut self`, so that the caller
    /// can hold a borrow of `self.time_slice` across the call. A `&mut self` method borrows the
    /// whole struct, which would conflict with the `profiles_2d_*` pointers in `solve`.
    pub(super) fn calculate_grad_shafranov_deviation(psi_a: f64, psi_b: f64, psi_a_previous: f64) -> f64 {
        // Calculate the "error", in the same way EFIT does (called `cerror`)
        // Note, while this might "look" like a convergence test, it is in fact very similar
        // to a residule, since at each iteration the solution changes by the residule
        let grad_shafranov_deviation_value: f64 = (psi_a - psi_a_previous).abs() / (psi_b - psi_a).abs();

        grad_shafranov_deviation_value
    }

    /// Calculate the Grad-Shafranov deviation by calculating the LHS and RHS
    /// on the 2D (r, z) grid and seeing the difference = LHS - RHS.
    ///
    /// **This function is only used for development**
    fn _calculate_grad_shafranov_deviation_numerical(&mut self) {
        let psi_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].psi;
        let r: &Array1<f64> = &self.time_slice.profiles_2d[0].grid.dim1;
        let z: &Array1<f64> = &self.time_slice.profiles_2d[0].grid.dim2;

        // Define some variables
        let d_r: f64 = r[1] - r[0];
        let d_z: f64 = z[1] - z[0];
        let n_r: usize = self.settings_equilibrium.grid.n_r;
        let n_z: usize = self.settings_equilibrium.grid.n_z;

        // Laplacian(psi)
        let mut laplacian_psi: Array2<f64> = Array2::zeros((n_z, n_r));
        for i_r in 1..(n_r - 1) {
            for i_z in 1..(n_z - 1) {
                let d2_psi_dz2: f64 = (psi_2d[(i_z + 1, i_r)] - 2.0 * psi_2d[(i_z, i_r)] + psi_2d[(i_z - 1, i_r)]) / (d_z * d_z);
                let d2_psi_dr2: f64 = (psi_2d[(i_z, i_r + 1)] - 2.0 * psi_2d[(i_z, i_r)] + psi_2d[(i_z, i_r - 1)]) / (d_r * d_r);
                let r_d_psi_dr: f64 = (1.0 / r[i_r]) * (psi_2d[(i_z, i_r + 1)] - psi_2d[(i_z, i_r - 1)]) / (2.0 * d_r);

                laplacian_psi[(i_z, i_r)] = d2_psi_dr2 - r_d_psi_dr + d2_psi_dz2;
            }
        }
        let mask: &Array2<f64> = &self.time_slice.profiles_2d[0].mask;
        laplacian_psi *= mask;

        // RHS of Grad-Shafranov equation
        // Eq. 3 in "Tokamak equilibrium reconstruction code LIUQE and its real time implementation", 2015
        let j_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].j_phi;
        let mut gs_rhs: Array2<f64> = Array2::zeros((n_z, n_r));
        for i_r in 0..n_r {
            let tmp: Array1<f64> = -2.0 * PI * MU_0 * r[i_r] * j_2d.slice(s![.., i_r]).to_owned();
            gs_rhs.slice_mut(s![.., i_r]).assign(&tmp);
        }

        // Calculate the residual
        // Note - there is high residual at the boundary
        // Perhaps we should make the mask larger??
        let residual_2d: Array2<f64> = laplacian_psi - gs_rhs;
        println!("{:?}", residual_2d);
    }

    /// Writes the current time slice to numpy files for debugging
    ///
    /// **This function is only used for development**
    fn _write_time_slice_to_file(&self, i_iter: usize) {
        use std::path::Path;

        // Equivalent to `mkdir -p tmp`
        std::fs::create_dir_all("tmp").unwrap();

        let psi_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].psi;
        let d_psi_d_r_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].d_psi_d_r;
        let d_psi_d_z_2d: &Array2<f64> = &self.time_slice.profiles_2d[0].d_psi_d_z;
        let psi_b: f64 = self.time_slice.boundary.psi;
        let bounding_r: f64 = self.time_slice.boundary.bounding.r;
        let bounding_z: f64 = self.time_slice.boundary.bounding.z;
        let mag_r: f64 = self.time_slice.global_quantities.magnetic_axis.r;
        let mag_z: f64 = self.time_slice.global_quantities.magnetic_axis.z;

        // Filename has two leading zeros, e.g. i_iter=000, i_iter=001, ...
        npy_reader_and_writer::write_npy_2d(Path::new(&format!("tmp/i_iter={:03}_psi_2d.npy", i_iter)), psi_2d);
        npy_reader_and_writer::write_npy_2d(Path::new(&format!("tmp/i_iter={:03}_d_psi_d_r_2d.npy", i_iter)), d_psi_d_r_2d);
        npy_reader_and_writer::write_npy_2d(Path::new(&format!("tmp/i_iter={:03}_d_psi_d_z_2d.npy", i_iter)), d_psi_d_z_2d);
        npy_reader_and_writer::write_npy_0d(Path::new(&format!("tmp/i_iter={:03}_psi_b.npy", i_iter)), psi_b);
        npy_reader_and_writer::write_npy_0d(Path::new(&format!("tmp/i_iter={:03}_bounding_r.npy", i_iter)), bounding_r);
        npy_reader_and_writer::write_npy_0d(Path::new(&format!("tmp/i_iter={:03}_bounding_z.npy", i_iter)), bounding_z);
        npy_reader_and_writer::write_npy_0d(Path::new(&format!("tmp/i_iter={:03}_mag_r.npy", i_iter)), mag_r);
        npy_reader_and_writer::write_npy_0d(Path::new(&format!("tmp/i_iter={:03}_mag_z.npy", i_iter)), mag_z);
    }
    /// Copy the solution into an IMAS `EquilibriumTimeSlice`.
    ///
    /// Keys with no counterpart in the data dictionary are custom keys, declared by hand in
    /// `imas/imas_updater/custom_keys/custom_equilibrium_keys.xsd`.
    pub fn write_to_time_slice(&mut self) {
        // TODO: this should go into:
        // `time_slice(itime)/constraints/pf_passive_current(i1)/reconstructed`
        // but the IMAS data structure needs a bit of thought, since our passive degrees of freedom are the
        // eigenmodes! Perhaps we store each filament's current individually?
        // Degrees of freedom
        self.time_slice.passive_dof_values = self.passive_dof_values.to_owned();
    }
}

/// The data dictionary's `code/output_flag` for one time-slice.
///
/// 0 when the slice is usable; negative when it is not - "Negative values mean the result shall
/// not be used". The magnitude is the convergence status, so a consumer can tell an unconverged
/// slice from a fatal error without reading `convergence/result`.
///
/// `output_flag` is `INT_1D` indexed by time and lives on the IDS rather than the time-slice, so it
/// is assembled by the caller once every slice has been solved.
pub fn output_flag(time_slice: &EquilibriumTimeSlice) -> i32 {
    let convergence_status: i32 = time_slice.convergence.result.index;
    if convergence_status == CONVERGENCE_STATUS_CONVERGED {
        return 0;
    }
    if convergence_status == EMPTY_INT {
        // Never written, so the slice was never solved at all
        return -CONVERGENCE_STATUS_FATAL_ERROR;
    }
    -convergence_status
}

/// Convert the stationary points found in `psi` into contour-tree nodes.
///
/// Classified by the second-derivative test: a negative determinant is a saddle (X-point); a
/// positive determinant is a minimum when the trace is positive and a maximum when it is
/// negative. The data dictionary node carries only the position, `psi` and the classification,
/// so the Hessian and grid-index fields of `StationaryPoint` are not stored.
pub(crate) fn contour_tree_nodes(stationary_points: &[StationaryPoint]) -> Vec<EquilibriumContourTreeNode> {
    let n_stationary_point: usize = stationary_points.len();
    let mut nodes: Vec<EquilibriumContourTreeNode> = Vec::with_capacity(n_stationary_point);
    for i_stationary_point in 0..n_stationary_point {
        let stationary_point: &StationaryPoint = &stationary_points[i_stationary_point];
        let critical_type: i32 = if stationary_point.hessian_determinant < 0.0 {
            1
        } else if stationary_point.hessian_trace > 0.0 {
            0
        } else {
            2
        };
        nodes.push(EquilibriumContourTreeNode {
            critical_type,
            r: stationary_point.r,
            z: stationary_point.z,
            psi: stationary_point.psi,
            ..Default::default()
        });
    }
    nodes
}

/// Everything the Grad-Shafranov solve needs which is not already in the `Equilibrium` IDS.
///
/// The sensors, the source functions and the nonlinear solver are solver *inputs*, and the source
/// functions and the nonlinear solver are behaviour (`Arc<dyn SourceFunctionTraits>` and
/// `Arc<dyn NonlinearSolverTraits>`) rather than data, so none of them can live in `imas`: it
/// would have to depend on `gsfit`, which already depends on it. They are passed in here
/// instead.
///
/// Everything here is already down-selected to a single time-slice by the caller, so the solver
/// is never handed a time index; it cannot read the wrong slice, and it does not know which slice
/// it is solving.
pub struct GradShafranovInputs<'a> {
    /// The Greens tables reorganised for `calculate_psi_and_derivatives`. Built once, before the
    /// parallel loop over time-slices, because it depends only on the geometry
    pub psi_and_derivatives_greens: &'a PsiAndDerivativesGreens,
    /// The initial current-density guess, built once before the loop over time-slices, or the
    /// reason it could not be built
    pub initial_j_2d: &'a Result<Array2<f64>, String>,
    /// The candidate limit points: every point of every unit of the limiter, `equilibrium/limiter`, in
    /// unit order. Gathered once, before the loop over time-slices, because the limiter is the same for all
    pub limit_pts_r: &'a Array1<f64>,
    pub limit_pts_z: &'a Array1<f64>,
    /// The constraints at points which can move, fitted at this time-slice, with their Greens tables at it, which `solve_grad_shafranov`
    /// gathers before the loop over time-slices, as the Greens tables have a table for each time-slice
    pub isoflux: &'a PointConstraints,
    pub isoflux_boundary: &'a PointConstraints,
    pub stationary_point: &'a PointConstraints,
    pub p_prime_source_function: &'a Arc<dyn SourceFunctionTraits + Send + Sync>,
    pub ff_prime_source_function: &'a Arc<dyn SourceFunctionTraits + Send + Sync>,
    /// The nonlinear solver, made with its settings from `equilibrium_settings/numerics` by `GradShafranov::new`
    pub nonlinear_solver: &'a SharedNonlinearSolver,
}

#[cfg(test)]
mod tests {
    use super::flatten_grid_r;
    use ndarray::{Array1, Array2, ArrayView2, MeshIndex, meshgrid};

    /// `flatten_grid_r` rebuilds the flattened radial mesh from `grid/dim1` alone, so it has to
    /// agree with the mesh `GradShafranov::new` actually builds. If the meshgrid convention or the
    /// flattening order ever changes, this catches it rather than the solver quietly using the
    /// wrong radius in `j_2d * r` integrals.
    #[test]
    fn flattened_grid_r_matches_the_meshgrid() {
        let r: Array1<f64> = Array1::linspace(0.2, 1.0, 7);
        let z: Array1<f64> = Array1::linspace(-1.5, 1.5, 11);

        let (_mesh_z_view, mesh_r_view): (ArrayView2<f64>, ArrayView2<f64>) = meshgrid((&z, &r), MeshIndex::IJ);
        let mesh_r: Array2<f64> = mesh_r_view.to_owned();
        let expected: Array1<f64> = mesh_r.flatten().to_owned();

        let flat_r: Array1<f64> = flatten_grid_r(&r, z.len());

        assert_eq!(flat_r.len(), r.len() * z.len());
        assert_eq!(flat_r, expected);
    }
}
