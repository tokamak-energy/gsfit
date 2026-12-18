use super::StationaryPoint;
use super::bicubic_interpolator::{BicubicInterpolator, BicubicStationaryPoint, BicubicValueAndDerivatives, ErrorType, find_stationary_point};
use super::cubic_interpolation::cubic_interpolation_v2;
use crate::plasma_geometry::hessian;
use ndarray::{Array2, ArrayView1, ArrayView2, s};
use ndarray_stats::QuantileExt;
use std::collections::HashMap;

/// Finds stationary points: extrema's (minima or maxima) and saddle points
/// TODO: improve documentation - can this method also find higher-order stationary points?
///
/// # Arguments
/// * `r` - the radial coordinate, [meters]
/// * `z` - the vertical coordinate, [meters]
/// * `psi_2d` - the 2D array of poloidal flux values, [weber]. Only used to report the flux
///   **value** at a stationary point; it never influences **where** a stationary point is.
/// * `d_psi_d_r_2d` - d(psi)/d(r), [weber / meter]
/// * `d_psi_d_z_2d` - d(psi)/d(z), [weber / meter]
/// * `d2_psi_d_r2_2d` - d^2(psi)/d(r)^2, [weber / meter**2]
/// * `d2_psi_d_r_d_z_2d` - d^2(psi)/d(r)d(z), [weber / meter**2]
/// * `d2_psi_d_z2_2d` - d^2(psi)/d(z)^2, [weber / meter**2]
///
/// # Returns
/// * `Vec<StationaryPoint>` - a vector of stationary points, which may be empty if no stationary points are found
///
/// # Notes
/// `br = - 1 / (2.0 * pi) d(psi)/d(z)` and `bz = 1 / (2.0 * pi) * d(psi)/d(r)`, so `d(psi)/d(r) = 0` and `d(psi)/d(z) = 0`
/// are equivalent to `bz = 0` and `br = 0`. But to avoid the confusion with the minus sign in `br`, we only deal with
/// gradients of `psi`.
///
/// The simplest way to calculate the winding number involves sampling the function along the cell edges and calculating the angle using `atan2`.
/// However, `atan2` is an expensive operation, so we instead count the number of rotations through the d(ψ)/d(r) d(ψ)/d(z) quadrants.
///
/// The Q1, Q2, Q3, and Q4 quadrant labels are standard definitions.
/// Typically, the axes are not part of the quadrants labels.
/// But for our purposes, we need to assign a quadrant label to the axes:
///      d(ψ)/d(z)                              d(ψ)/d(z)                           d(ψ)/d(z)
///          ▲                                     ▲                                    ▲        Special case:
///     Q2   │   Q1                                Q2                                   │        (0.0, 0.0) is in Q1
///   (-,+)  │  (+,+)                              │                                    │ Q1
/// ─────────┼─────────► d(ψ)/d(r)        ────Q3───┼───Q1────► d(ψ)/d(r)        ────────•────────► d(ψ)/d(r)
///     Q3   │   Q4                                │                                    │
///   (-,-)  │  (+,-)                              Q4                                   │
///          │                                     |                                    │
///
/// To calculate the winding number, we trace the path around the cell edges (in real space) and plot the quadrants.
/// The winding number is then the number of full CCW rotations, going through all quadrants.
/// * `winding_number=-2`
///   ==> indicates two saddle points (or one saddle point with multiplicity 2).
/// * `winding_number=-1`, e.g. "Q1 → Q4 → Q3 → Q2 → Q1" (CW loop)
///   ==> indicates saddle point
/// * `winding_number=0`, e.g. "Q1 → Q2 → Q1" or "Q1 → Q2 → Q3 → Q2 → Q1" (no complete loop)
///   ==> indicates no stationary points
/// * `winding_number=+1`, e.g. "Q1 → Q2 → Q3 → Q4 → Q1" (CCW loop)
///   ==> indicates a local extremum (minimum or maximum; need to check Hessian trace to determine minimum or maximum)
/// * `winding_number=+2`
///   ==> indicates two local extrema (minimum or maximum) (or one local extremum with multiplicity 2)
///
/// Example: `winding_number = +2`; CCW inward spiral
/// Joining points: 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8
///      d(ψ)/d(z)
///          ▲
///     2 •  │  • 1
///       6• │ •5
/// ─────────┼─────────► d(ψ)/d(r)
///       7• │ •8
///     3 •  │  • 4
///          │
///
/// A subtle failure mode is when there is both an o-point and an x-point in the same cell,
/// `winding_number = (+1) + (-1) = 0`, which would incorrectly indicate no stationary points.
///
/// # Why the stationary point is refined on the first derivatives, not on `psi`
/// Once a cell has a non-zero winding number, the stationary point inside it is located by solving
/// `d(psi)/d(r) = 0` and `d(psi)/d(z) = 0` directly, using a bicubic model of each of those two
/// fields. It is **not** found by looking for a stationary point of a bicubic fitted to `psi`.
///
/// This matters because `psi` sampled at grid points is not a smooth function at cell scale inside
/// a discretised current region: it is C1 but not C2, since `d^2(psi)/d(z)^2` jumps by the local
/// Grad-Shafranov source `Delta* psi = -2 * PI * MU_0 * r * j` across every current-cell boundary.
/// A bicubic fitted to `psi` therefore infers a `d(psi)/d(z)` nullcline which can sit more than
/// half a cell away from where the (exact) corner values of `d(psi)/d(z)` put it. Refining on that
/// surface could walk away from the root the winding number had just proved was there, hit a cell
/// boundary, and return a boundary point whose Hessian reads as a saddle — so a perfectly good
/// magnetic axis was discarded, which is what caused `NoMagneticAxisFound` when the vertical
/// stabilisation shift `delta_z` exceeded the cell height `d_z`.
///
/// Driving the refinement from `d(psi)/d(r)` and `d(psi)/d(z)` uses the same data the winding
/// number was computed from, so "winding number is non-zero" and "an interior root exists" are
/// consistent by construction. `psi` is used only to report the flux **value** once the location is
/// known.
#[allow(clippy::too_many_arguments)]
pub fn find_stationary_points_using_winding_number(
    r: ArrayView1<f64>,
    z: ArrayView1<f64>,
    psi_2d: ArrayView2<f64>,
    d_psi_d_r_2d: ArrayView2<f64>,
    d_psi_d_z_2d: ArrayView2<f64>,
    d2_psi_d_r2_2d: ArrayView2<f64>,
    d2_psi_d_r_d_z_2d: ArrayView2<f64>,
    d2_psi_d_z2_2d: ArrayView2<f64>,
) -> Vec<StationaryPoint> {
    // Empty stationary_points, ready to return if no stationary points found
    let mut stationary_points: Vec<StationaryPoint> = Vec::new();

    // Grid variables
    let n_r: usize = r.len();
    let n_z: usize = z.len();
    let d_r: f64 = r[1] - r[0];
    let d_z: f64 = z[1] - z[0];

    // This protects against a sneaky bug where `d_psi_d_z_2d` is exactly zero at grid points when there is perfect up/down symmetry.
    // TODO: I don't like this fix...
    let mut d_psi_d_z_2d: Array2<f64> = d_psi_d_z_2d.to_owned();
    let mut d_psi_d_r_2d: Array2<f64> = d_psi_d_r_2d.to_owned();
    for i_r in 0..n_r {
        for i_z in 0..n_z {
            if d_psi_d_z_2d[(i_z, i_r)].abs() < 1e-10 {
                // Sign preserving perturbation
                d_psi_d_z_2d[(i_z, i_r)] = if d_psi_d_z_2d[(i_z, i_r)] < 0.0 { -1e-10 } else { 1e-10 };
            }
            if d_psi_d_r_2d[(i_z, i_r)].abs() < 1e-10 {
                // Sign preserving perturbation
                d_psi_d_r_2d[(i_z, i_r)] = if d_psi_d_r_2d[(i_z, i_r)] < 0.0 { -1e-10 } else { 1e-10 };
            }
        }
    }

    // The sub-cell refinement models `d(psi)/d(r)` and `d(psi)/d(z)` bicubically over a cell. That
    // needs the mixed second derivative of each of those fields, which is a third derivative of
    // `psi` and is not supplied here, so those two terms alone are obtained by central differences.
    let mut d2_d_psi_d_r_d_r_d_z: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
    let mut d2_d_psi_d_z_d_r_d_z: Array2<f64> = Array2::from_elem((n_z, n_r), f64::NAN);
    for i_z in 0..n_z {
        for i_r in 0..n_r {
            let (i_z_lo, i_z_hi, d_z_span): (usize, usize, f64) = if i_z == 0 {
                (0, 1, d_z)
            } else if i_z == n_z - 1 {
                (n_z - 2, n_z - 1, d_z)
            } else {
                (i_z - 1, i_z + 1, 2.0 * d_z)
            };
            d2_d_psi_d_r_d_r_d_z[(i_z, i_r)] = (d2_psi_d_r2_2d[(i_z_hi, i_r)] - d2_psi_d_r2_2d[(i_z_lo, i_r)]) / d_z_span;
            d2_d_psi_d_z_d_r_d_z[(i_z, i_r)] = (d2_psi_d_r_d_z_2d[(i_z_hi, i_r)] - d2_psi_d_r_d_z_2d[(i_z_lo, i_r)]) / d_z_span;
        }
    }

    // key: (i_r_from, i_z_from, i_r_to, i_z_to)
    // value: vector of crossing coordinates
    // `(r,z)` location where `d(psi)/d(z)=0`, along all edges
    let mut d_psi_d_z_zero_coordinates: HashMap<(usize, usize, usize, usize), Vec<Coordinate>> = HashMap::new();
    // `(r,z)` location where `d(psi)/d(r)=0`, along all edges
    let mut d_psi_d_r_zero_coordinates: HashMap<(usize, usize, usize, usize), Vec<Coordinate>> = HashMap::new();

    // Horizontal march: (i_r_left, i_z) → (i_r_right, i_z)
    // We don't need to do (i_r_left, i_z+1) → (i_r_right, i_z+1) as this will be covered by the next horizontal march
    for i_z in 0..n_z {
        for i_r in 0..n_r - 1 {
            let i_r_left: usize = i_r;
            let i_r_right: usize = i_r + 1;

            let d_psi_d_z_zero_crossings_this_edge: Vec<f64> = cubic_interpolation_v2(
                r[i_r_left],
                d_psi_d_z_2d[(i_z, i_r_left)],
                d2_psi_d_r_d_z_2d[(i_z, i_r_left)],
                r[i_r_right],
                d_psi_d_z_2d[(i_z, i_r_right)],
                d2_psi_d_r_d_z_2d[(i_z, i_r_right)],
                0.0,
            );
            let mut crossing_coordinates_this_edge: Vec<Coordinate> = Vec::with_capacity(d_psi_d_z_zero_crossings_this_edge.len());
            for &r_cross in &d_psi_d_z_zero_crossings_this_edge {
                crossing_coordinates_this_edge.push(Coordinate { r: r_cross, z: z[i_z] });
            }
            d_psi_d_z_zero_coordinates.insert((i_r_left, i_z, i_r_right, i_z), crossing_coordinates_this_edge);

            let d_psi_d_r_zero_crossings_this_edge: Vec<f64> = cubic_interpolation_v2(
                r[i_r_left],
                d_psi_d_r_2d[(i_z, i_r_left)],
                d2_psi_d_r2_2d[(i_z, i_r_left)],
                r[i_r_right],
                d_psi_d_r_2d[(i_z, i_r_right)],
                d2_psi_d_r2_2d[(i_z, i_r_right)],
                0.0,
            );
            let mut crossing_coordinates_this_edge: Vec<Coordinate> = Vec::with_capacity(d_psi_d_r_zero_crossings_this_edge.len());
            for &r_cross in &d_psi_d_r_zero_crossings_this_edge {
                crossing_coordinates_this_edge.push(Coordinate { r: r_cross, z: z[i_z] });
            }
            d_psi_d_r_zero_coordinates.insert((i_r_left, i_z, i_r_right, i_z), crossing_coordinates_this_edge);
        }
    }

    // Vertical march: (i_r, i_z_lower) → (i_r, i_z_upper)
    // We don't need to do (i_r+1, i_z_lower) → (i_r+1, i_z_upper) as this will be covered by the next vertical march
    //
    // To prevent double counting, we discard crossings which are exactly at the grid points,
    // since they will have already been counted in the horizontal march.
    // In practice, this is fairly unlikely.
    // But it could happen in a perfect double null from synthetic data.
    //
    // Note: having `i_r` as the inner loop is optimal order to prevent cache thrashing
    for i_z in 0..n_z - 1 {
        let i_z_lower: usize = i_z;
        let i_z_upper: usize = i_z + 1;
        let z_start: f64 = z[i_z_lower];
        let z_end: f64 = z[i_z_upper];
        let endpoint_tol: f64 = 1e-12 * (z_end - z_start);
        for i_r in 0..n_r {
            let br_crossings_this_edge: Vec<f64> = cubic_interpolation_v2(
                z_start,
                d_psi_d_z_2d[(i_z_lower, i_r)],
                d2_psi_d_z2_2d[(i_z_lower, i_r)],
                z_end,
                d_psi_d_z_2d[(i_z_upper, i_r)],
                d2_psi_d_z2_2d[(i_z_upper, i_r)],
                0.0,
            );
            let mut crossing_coordinates_this_edge: Vec<Coordinate> = Vec::with_capacity(br_crossings_this_edge.len());
            for &z_cross in &br_crossings_this_edge {
                if z_cross - z_start > endpoint_tol && z_end - z_cross > endpoint_tol {
                    crossing_coordinates_this_edge.push(Coordinate { r: r[i_r], z: z_cross });
                }
            }
            d_psi_d_z_zero_coordinates.insert((i_r, i_z_lower, i_r, i_z_upper), crossing_coordinates_this_edge);

            let bz_crossings_this_edge: Vec<f64> = cubic_interpolation_v2(
                z_start,
                d_psi_d_r_2d[(i_z_lower, i_r)],
                d2_psi_d_r_d_z_2d[(i_z_lower, i_r)],
                z_end,
                d_psi_d_r_2d[(i_z_upper, i_r)],
                d2_psi_d_r_d_z_2d[(i_z_upper, i_r)],
                0.0,
            );
            let mut crossing_coordinates_this_edge: Vec<Coordinate> = Vec::with_capacity(bz_crossings_this_edge.len());
            for &z_cross in &bz_crossings_this_edge {
                if z_cross - z[i_z_lower] > endpoint_tol && z[i_z_upper] - z_cross > endpoint_tol {
                    crossing_coordinates_this_edge.push(Coordinate { r: r[i_r], z: z_cross });
                }
            }
            d_psi_d_r_zero_coordinates.insert((i_r, i_z_lower, i_r, i_z_upper), crossing_coordinates_this_edge);
        }
    }

    // If no zero-crossings found, then so no stationary points are possible
    let no_d_psi_d_z_zero_crossings: bool = d_psi_d_z_zero_coordinates.values().all(|crossings| crossings.is_empty());
    let no_d_psi_d_r_zero_crossings: bool = d_psi_d_r_zero_coordinates.values().all(|crossings| crossings.is_empty());
    if no_d_psi_d_z_zero_crossings || no_d_psi_d_r_zero_crossings {
        return stationary_points;
    }

    // Given that we are using bicubic interpolation, which can produce up to 3 crossings for both `br=0` and `bz=0` per edge.
    // The maximum possible `winding_number = 6`.
    for i_r in 0..n_r - 1 {
        let i_r_left: usize = i_r;
        let i_r_right: usize = i_r + 1;
        for i_z in 0..n_z - 1 {
            let i_z_lower: usize = i_z;
            let i_z_upper: usize = i_z + 1;

            // Walk the perimeter of the cell CCW: BL → BR → TR → TL → BL.
            // Track every time `br` or `bz` cross zero.
            // Each zero-crossing "event" changes `total_quarter_turns` by +/-1.

            // Build the ordered list of zero-crossing events.
            let mut perimeter_events: Vec<CrossingKind> = Vec::new();

            // Bottom edge: BL → BR (r increasing at z = z[i_z]).
            // Bottom edge: (i_r_left, i_z_bottom) → (i_r_right, i_z_bottom)
            let bottom_events: Vec<CrossingKind> = combine_and_order_edge_events(
                &d_psi_d_z_zero_coordinates[&(i_r_left, i_z_lower, i_r_right, i_z_lower)],
                &d_psi_d_r_zero_coordinates[&(i_r_left, i_z_lower, i_r_right, i_z_lower)],
                r[i_r],
                r[i_r + 1],
                true,
            );
            for event in bottom_events {
                perimeter_events.push(event);
            }

            // Right edge: BR → TR (z increasing at r = r[i_r+1]).
            let right_events: Vec<CrossingKind> = combine_and_order_edge_events(
                &d_psi_d_z_zero_coordinates[&(i_r_right, i_z_lower, i_r_right, i_z_upper)],
                &d_psi_d_r_zero_coordinates[&(i_r_right, i_z_lower, i_r_right, i_z_upper)],
                z[i_z],
                z[i_z + 1],
                false,
            );
            for event in right_events {
                perimeter_events.push(event);
            }

            // Top edge: TR → TL (r decreasing at z = z[i_z+1]).
            let top_events: Vec<CrossingKind> = combine_and_order_edge_events(
                &d_psi_d_z_zero_coordinates[&(i_r_left, i_z_upper, i_r_right, i_z_upper)],
                &d_psi_d_r_zero_coordinates[&(i_r_left, i_z_upper, i_r_right, i_z_upper)],
                r[i_r + 1],
                r[i_r],
                true,
            );
            for event in top_events {
                perimeter_events.push(event);
            }

            // Left edge: TL → BL (z decreasing at r = r[i_r]).
            let left_events: Vec<CrossingKind> = combine_and_order_edge_events(
                &d_psi_d_z_zero_coordinates[&(i_r_left, i_z_lower, i_r_left, i_z_upper)],
                &d_psi_d_r_zero_coordinates[&(i_r_left, i_z_lower, i_r_left, i_z_upper)],
                z[i_z_upper],
                z[i_z_lower],
                false,
            );
            for event in left_events {
                perimeter_events.push(event);
            }

            // Walk the perimeter event-by-event, tracking which quadrant of we are in.
            // Each event changes `total_quarter_turns` by +/-1.
            //
            // Seed the walk at the bottom-left grid point.
            let mut sign_d_psi_d_z: i8 = sign_with_tiebreak(d_psi_d_z_2d[(i_z_lower, i_r_left)]); // if `d_psi_d_z_2d[(i_z, i_r)] == 0.0`, then `sign_br = 1`
            let mut sign_d_psi_d_r: i8 = sign_with_tiebreak(d_psi_d_r_2d[(i_z_lower, i_r_left)]);
            let mut prev_q: Quadrant = classify_quadrant(sign_d_psi_d_z, sign_d_psi_d_r);
            let mut total_quarter_turns: i8 = 0;

            for &event in &perimeter_events {
                // Flip the sign of whichever component just crossed zero.
                match event {
                    CrossingKind::BrZero => sign_d_psi_d_z = -sign_d_psi_d_z,
                    CrossingKind::BzZero => sign_d_psi_d_r = -sign_d_psi_d_r,
                }

                // Step the quadrant tracker: +1 for an adjacent CCW step, -1 for an adjacent CW step.
                let new_q: Quadrant = classify_quadrant(sign_d_psi_d_z, sign_d_psi_d_r);
                // Note `quadrant_steps` is the number of quarter turns, not which quadrant we are in.
                let quadrant_steps: QuarterTurnDelta = new_q.quarter_turns_from(prev_q);
                match quadrant_steps {
                    QuarterTurnDelta::Zero => {
                        // zero turns, means same quadrant, so no change in `total_quarter_turns`
                    }
                    QuarterTurnDelta::PlusOne => {
                        // One turn forwards
                        total_quarter_turns += 1
                    }
                    QuarterTurnDelta::Diagonal => {
                        // Diagonal jump, which should not happen with proper sampling.
                        // println!("Warning: diagonal jump in (Br, Bz); event = {:?}", event);
                        // TODO: what should we do in this case? Skip this cell or count the cell as valid and then wait to see if it converges in BicubicInterpolator?
                    }
                    QuarterTurnDelta::MinusOne => {
                        // One turn backwards
                        total_quarter_turns -= 1
                    }
                }
                prev_q = new_q;
            }

            let winding_number: i8 = total_quarter_turns / 4;

            if winding_number != 0 {
                // Refine the stationary point to sub-cell accuracy.
                //
                // The location is found from `d(psi)/d(r)` and `d(psi)/d(z)` only. Each is modelled
                // bicubically over the cell, and their common root is found by `find_stationary_point`.
                // This is the same data the winding number was computed from, so a non-zero winding
                // number and the existence of an interior root are consistent by construction.
                // `psi` is not used to locate the point (see the doc comment).
                let cell_of = |a: &ArrayView2<f64>| -> Array2<f64> { a.slice(s![i_z_lower..=i_z_upper, i_r_left..=i_r_right]).to_owned() };
                let cell_of_owned = |a: &Array2<f64>| -> Array2<f64> { a.slice(s![i_z_lower..=i_z_upper, i_r_left..=i_r_right]).to_owned() };

                // Bicubic model of `d(psi)/d(r)` over the cell, built from its own corner values
                let d_psi_d_r_cell: Array2<f64> = d_psi_d_r_2d.slice(s![i_z_lower..=i_z_upper, i_r_left..=i_r_right]).to_owned();
                let d_psi_d_r_interpolator: BicubicInterpolator = BicubicInterpolator::new(
                    d_r,
                    d_z,
                    d_psi_d_r_cell.view(),
                    cell_of(&d2_psi_d_r2_2d).view(),
                    cell_of(&d2_psi_d_r_d_z_2d).view(),
                    cell_of_owned(&d2_d_psi_d_r_d_r_d_z).view(),
                );
                // Bicubic model of `d(psi)/d(z)`
                let d_psi_d_z_cell: Array2<f64> = d_psi_d_z_2d.slice(s![i_z_lower..=i_z_upper, i_r_left..=i_r_right]).to_owned();
                let d_psi_d_z_interpolator: BicubicInterpolator = BicubicInterpolator::new(
                    d_r,
                    d_z,
                    d_psi_d_z_cell.view(),
                    cell_of(&d2_psi_d_r_d_z_2d).view(),
                    cell_of(&d2_psi_d_z2_2d).view(),
                    cell_of_owned(&d2_d_psi_d_z_d_r_d_z).view(),
                );

                // Solve `d(psi)/d(r) = 0` and `d(psi)/d(z) = 0` inside the cell.
                // If no interior root is found the cell is a false positive from the winding
                // number, so it is skipped.
                let stationary_point_or_error: Result<BicubicStationaryPoint, ErrorType> =
                    find_stationary_point(&d_psi_d_r_interpolator, &d_psi_d_z_interpolator, 1e-12, 100);

                if let Ok(stationary_point) = stationary_point_or_error {
                    let x: f64 = stationary_point.x;
                    let y: f64 = stationary_point.y;
                    let stationary_r: f64 = r[i_r_left] + x * d_r;
                    let stationary_z: f64 = z[i_z_lower] + y * d_z;

                    // Compute nearest grid indices from the refined stationary point position
                    let i_r_nearest: usize = (r.to_owned() - stationary_r).abs().argmin().unwrap();
                    let i_z_nearest: usize = (z.to_owned() - stationary_z).abs().argmin().unwrap();

                    // The flux **value** at the stationary point. This does not affect where the point is.
                    let psi_cell: Array2<f64> = psi_2d.slice(s![i_z_lower..=i_z_upper, i_r_left..=i_r_right]).to_owned();
                    let psi_interpolator: BicubicInterpolator = BicubicInterpolator::new(
                        d_r,
                        d_z,
                        psi_cell.view(),
                        d_psi_d_r_cell.view(),
                        d_psi_d_z_cell.view(),
                        cell_of(&d2_psi_d_r_d_z_2d).view(),
                    );
                    let stationary_psi: f64 = psi_interpolator.interpolate(x, y);

                    // The Hessian comes from the same interpolants which located the point, so the
                    // curvature classification is consistent with the winding number
                    let value_d_psi_d_r: BicubicValueAndDerivatives = d_psi_d_r_interpolator.value_and_derivatives(x, y);
                    let value_d_psi_d_z: BicubicValueAndDerivatives = d_psi_d_z_interpolator.value_and_derivatives(x, y);
                    let d2_psi_d_r2: f64 = value_d_psi_d_r.d_f_d_x / d_r;
                    let d2_psi_d_z2: f64 = value_d_psi_d_z.d_f_d_y / d_z;
                    // `d2(psi)/d(r)d(z)` is available two ways; average them so the Hessian stays symmetric
                    let d2_psi_d_r_d_z: f64 = 0.5 * (value_d_psi_d_r.d_f_d_y / d_z + value_d_psi_d_z.d_f_d_x / d_r);

                    // Calculate the Hessian at the stationary point
                    let (hessian_determinant, hessian_trace): (f64, f64) = hessian(d2_psi_d_r2, d2_psi_d_r_d_z, d2_psi_d_z2);

                    stationary_points.push(StationaryPoint {
                        r: stationary_r,
                        z: stationary_z,
                        psi: stationary_psi,
                        hessian_determinant,
                        hessian_trace,
                        i_r_nearest,
                        i_z_nearest,
                        i_r_left,
                        i_r_right,
                        i_z_lower,
                        i_z_upper,
                    });
                }
            }
        }
    }

    stationary_points
}

#[derive(Clone, Debug, Copy)]
struct Coordinate {
    r: f64,
    z: f64,
}

#[derive(Copy, Clone, Debug)]
enum CrossingKind {
    BrZero,
    BzZero,
}

#[derive(Copy, Clone)]
enum Quadrant {
    Q1,
    Q2,
    Q3,
    Q4,
}

/// The number of quarter turn rotations
#[derive(Copy, Clone, Debug)]
enum QuarterTurnDelta {
    Zero,
    PlusOne,
    Diagonal,
    MinusOne,
}

impl Quadrant {
    /// Returns the number of quarter turns from `prev` to `self` as a `Quadrant`.
    /// * `Q1` (0 turns) — same quadrant
    /// * `Q2` (1 turn)  — one CCW step
    /// * `Q3` (2 turns) — diagonal jump (should not happen with proper sampling)
    /// * `Q4` (3 turns) — one CW step
    fn quarter_turns_from(self, prev: Quadrant) -> QuarterTurnDelta {
        match (self as i8 - prev as i8).rem_euclid(4) {
            0 => QuarterTurnDelta::Zero,
            1 => QuarterTurnDelta::PlusOne,
            2 => QuarterTurnDelta::Diagonal,
            3 => QuarterTurnDelta::MinusOne,
            _ => unreachable!("rem_euclid(4) always returns 0..=3"),
        }
    }
}

/// Quadrant of the (d(psi)/d(r), d(psi)/d(z))
/// CCW traversal of the (d(psi)/d(r), d(psi)/d(z)) plane visits Q1 → Q2 → Q3 → Q4 → Q1.
fn classify_quadrant(sign_d_psi_d_z: i8, sign_d_psi_d_r: i8) -> Quadrant {
    match (sign_d_psi_d_r > 0, sign_d_psi_d_z > 0) {
        (true, true) => Quadrant::Q1,
        (false, true) => Quadrant::Q2,
        (false, false) => Quadrant::Q3,
        (true, false) => Quadrant::Q4,
    }
}

/// Maps `0.0` to `+1` so corners that lie exactly on an axis still classify into a quadrant.
fn sign_with_tiebreak(value: f64) -> i8 {
    if value >= 0.0 { 1 } else { -1 }
}

/// Merge the Br=0 and Bz=0 crossings on a single edge into one ordered event sequence
/// along the traversal direction. Endpoint crossings are dropped — corners are handled
/// by direct grid-point sampling, not by this list.
fn combine_and_order_edge_events(
    d_psi_d_z_zero_crossings_this_edge: &[Coordinate],
    d_psi_d_r_zero_crossings_this_edge: &[Coordinate],
    edge_start: f64,
    edge_end: f64,
    use_r_axis: bool,
) -> Vec<CrossingKind> {
    let endpoint_tol: f64 = 1e-12 * (edge_end - edge_start).abs();
    let mut events: Vec<(f64, CrossingKind)> = Vec::with_capacity(d_psi_d_z_zero_crossings_this_edge.len() + d_psi_d_r_zero_crossings_this_edge.len());
    for c in d_psi_d_z_zero_crossings_this_edge {
        let pos: f64 = if use_r_axis { c.r } else { c.z };
        if (pos - edge_start).abs() > endpoint_tol && (edge_end - pos).abs() > endpoint_tol {
            events.push((pos, CrossingKind::BrZero));
        }
    }
    for c in d_psi_d_r_zero_crossings_this_edge {
        let pos: f64 = if use_r_axis { c.r } else { c.z };
        if (pos - edge_start).abs() > endpoint_tol && (edge_end - pos).abs() > endpoint_tol {
            events.push((pos, CrossingKind::BzZero));
        }
    }
    if edge_end > edge_start {
        events.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    } else {
        events.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    }
    events.into_iter().map(|(_, k)| k).collect()
}

/// In this test the `d(psi)/d(r)=0` contour enters and exits through the same cell edge
///
/// See the Jupyter notebook for a plot detailing the test
/// `rust/gsfit/test_assets/plasma_geometry/find_stationary_points_using_winding_number/test_1_find_stationary_points_using_winding_number_with_contour_entering_and_exiting_same_cell_edge.ipynb`
#[test]
fn test_1_find_stationary_points_using_winding_number_with_contour_entering_and_exiting_same_cell_edge() {
    use approx::assert_abs_diff_eq;
    use ndarray::Array1;

    let n_r: usize = 6;
    let n_z: usize = 4;

    let r: Array1<f64> = Array1::linspace(0.01, 1.01, n_r);
    let z: Array1<f64> = Array1::linspace(-1.0, 1.0, n_z);

    let mut psi_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d_psi_d_r_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d_psi_d_z_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d2_psi_d_r2_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d2_psi_d_r_d_z_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d2_psi_d_z2_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);

    let vertical_curvature: f64 = 0.35;

    for i_z in 0..n_z {
        for i_r in 0..n_r {
            let r_center: f64 = 0.43 - vertical_curvature * z[i_z].powi(2);
            let delta_r: f64 = r[i_r] - r_center;
            let delta_z: f64 = z[i_z] + 25e-3;

            psi_2d[(i_z, i_r)] = -delta_r.powi(2) - delta_z.powi(2);
            d_psi_d_r_2d[(i_z, i_r)] = -2.0 * delta_r;
            d_psi_d_z_2d[(i_z, i_r)] = -4.0 * vertical_curvature * z[i_z] * delta_r - 2.0 * delta_z;
            d2_psi_d_r2_2d[(i_z, i_r)] = -2.0;
            d2_psi_d_r_d_z_2d[(i_z, i_r)] = -4.0 * vertical_curvature * z[i_z];
            d2_psi_d_z2_2d[(i_z, i_r)] = -4.0 * vertical_curvature * delta_r - 8.0 * vertical_curvature.powi(2) * z[i_z].powi(2) - 2.0;
        }
    }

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

    // There should be only one stationary point
    assert_eq!(stationary_points.len(), 1);
    let stationary_point: StationaryPoint = stationary_points[0];

    // Expected stationary point value and location
    let expected_stationary_point_psi: f64 = 0.0;
    let expected_stationary_point_z: f64 = -25e-3;
    let expected_stationary_point_r: f64 = 0.43 - vertical_curvature * expected_stationary_point_z.powi(2);

    // Find the scale which we need to use for the epsilon values
    let d_r: f64 = r[1] - r[0];
    let d_z: f64 = z[1] - z[0];
    let mut max_delta_psi: f64 = 0.0;
    for i_z in 0..n_z {
        for i_r in 0..n_r {
            if i_r + 1 < n_r {
                let delta_psi: f64 = (psi_2d[(i_z, i_r + 1)] - psi_2d[(i_z, i_r)]).abs();
                if delta_psi > max_delta_psi {
                    max_delta_psi = delta_psi;
                }
            }
            if i_z + 1 < n_z {
                let delta_psi: f64 = (psi_2d[(i_z + 1, i_r)] - psi_2d[(i_z, i_r)]).abs();
                if delta_psi > max_delta_psi {
                    max_delta_psi = delta_psi;
                }
            }
        }
    }

    // Check the stationary point values against the expected values
    assert_abs_diff_eq!(expected_stationary_point_r, stationary_point.r, epsilon = d_r / 10.0);
    assert_abs_diff_eq!(expected_stationary_point_z, stationary_point.z, epsilon = d_z / 10.0);
    assert_abs_diff_eq!(expected_stationary_point_psi, stationary_point.psi, epsilon = max_delta_psi / 10.0);

    // Expected stationary point type:
    // * extremum: `hessian_determinant > 0`
    // * maximum: `hessian_trace < 0`
    assert!(stationary_point.hessian_determinant > 0.0);
    assert!(stationary_point.hessian_trace < 0.0);
}

/// In this test the stationary point lies exactly on the cell edge
///
/// See the Jupyter notebook for a plot detailing the test
/// `rust/gsfit/test_assets/plasma_geometry/find_stationary_points_using_winding_number/test_2_find_stationary_points_using_winding_number_with_stationary_point_at_cell_edge.ipynb`
#[test]
fn test_2_find_stationary_points_using_winding_number_with_stationary_point_at_cell_edge() {
    use ndarray::Array1;

    let n_r: usize = 7;
    let n_z: usize = 4;

    let vertical_curvature: f64 = 0.35;
    let expected_stationary_point_z: f64 = -25e-3;
    let expected_stationary_point_r: f64 = 0.43 - vertical_curvature * expected_stationary_point_z.powi(2);

    let r: Array1<f64> = Array1::linspace(expected_stationary_point_r - 0.35, expected_stationary_point_r + 0.35, n_r);
    let z: Array1<f64> = Array1::linspace(-1.0, 1.0, n_z);

    let mut psi_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d_psi_d_r_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d_psi_d_z_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d2_psi_d_r2_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d2_psi_d_r_d_z_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);
    let mut d2_psi_d_z2_2d: Array2<f64> = Array2::from_elem([n_z, n_r], f64::NAN);

    for i_z in 0..n_z {
        for i_r in 0..n_r {
            let r_center: f64 = 0.43 - vertical_curvature * z[i_z].powi(2);
            let delta_r: f64 = r[i_r] - r_center;
            let delta_z: f64 = z[i_z] + 25e-3;

            psi_2d[(i_z, i_r)] = -delta_r.powi(2) - delta_z.powi(2);
            d_psi_d_r_2d[(i_z, i_r)] = -2.0 * delta_r;
            d_psi_d_z_2d[(i_z, i_r)] = -4.0 * vertical_curvature * z[i_z] * delta_r - 2.0 * delta_z;
            d2_psi_d_r2_2d[(i_z, i_r)] = -2.0;
            d2_psi_d_r_d_z_2d[(i_z, i_r)] = -4.0 * vertical_curvature * z[i_z];
            d2_psi_d_z2_2d[(i_z, i_r)] = -4.0 * vertical_curvature * delta_r - 8.0 * vertical_curvature.powi(2) * z[i_z].powi(2) - 2.0;
        }
    }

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

    println!("stationary_points = {:#?}", stationary_points);
    assert!(stationary_points.len() == 1);
}

/// In this test `psi` is perfectly up/down symmetric, so `d_psi_d_z` is exactly zero at Z=0.
/// `d_psi_d_z = 0` is degenerate (all values of R at Z=0 are valid), so `cubic_interpolation` doesn't record any `d_psi_d_z = 0` events.
#[test]
fn test_3_find_stationary_points_using_winding_number_with_up_down_symmetry() {
    use ndarray::Array1;

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/r.npy"
    );
    let r: Array1<f64> = npy_reader_and_writer::read_npy_1d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/z.npy"
    );
    let z: Array1<f64> = npy_reader_and_writer::read_npy_1d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/psi_2d.npy"
    );
    let psi_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/d_psi_d_r_2d.npy"
    );
    let d_psi_d_r_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/d_psi_d_z_2d.npy"
    );
    let d_psi_d_z_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/d2_psi_d_r2_2d.npy"
    );
    let d2_psi_d_r2_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/d2_psi_d_r_d_z_2d.npy"
    );
    let d2_psi_d_r_d_z_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(std::path::Path::new(test_data_path));

    let test_data_path: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/mast_u_iter_0/d2_psi_d_z2_2d.npy"
    );
    let d2_psi_d_z2_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(std::path::Path::new(test_data_path));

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

    // Search for the magnetic axis
    let mut found_magnetic_axis: bool = false;
    'stationary_points_loop: for stationary_point in stationary_points {
        if (0.78..=0.84).contains(&stationary_point.r) && (-0.01..=0.01).contains(&stationary_point.z) {
            found_magnetic_axis = true;
            break 'stationary_points_loop;
        }
    }

    assert!(found_magnetic_axis, "Failed to find magnetic axis");
}

/// In this test the magnetic axis lies exactly on a grid row. The data are from example 17: the
/// up/down symmetric Guazzotto-Freidberg double null, forward solved on a grid with a row at Z = 0,
/// at the iteration where the magnetic axis was lost (`NoMagneticAxisFound`). By symmetry,
/// `d_psi_d_z` is round-off (~1e-11) along the whole row, and the root finder along the cell edges,
/// which used absolute tolerances, turned that into a crossing which was not there.
///
/// The row is also replaced by the other patterns of round-off it can have: exactly zero, positive,
/// and alternating in sign from one grid point to the next. Each time the magnetic axis must be found
/// exactly once, by one of the two cells either side of the row but not by both.
#[test]
fn test_4_find_stationary_points_using_winding_number_with_o_point_on_grid_row() {
    use ndarray::Array1;

    let test_data_directory: &std::path::Path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_assets/plasma_geometry/find_stationary_points_using_winding_number/gf_double_null_o_point_on_grid_row"
    ));
    let r: Array1<f64> = npy_reader_and_writer::read_npy_1d(&test_data_directory.join("r.npy"));
    let z: Array1<f64> = npy_reader_and_writer::read_npy_1d(&test_data_directory.join("z.npy"));
    let psi_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(&test_data_directory.join("psi_2d.npy"));
    let d_psi_d_r_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(&test_data_directory.join("d_psi_d_r_2d.npy"));
    let d_psi_d_z_2d_as_solved: Array2<f64> = npy_reader_and_writer::read_npy_2d(&test_data_directory.join("d_psi_d_z_2d.npy"));
    let d2_psi_d_r2_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(&test_data_directory.join("d2_psi_d_r2_2d.npy"));
    let d2_psi_d_r_d_z_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(&test_data_directory.join("d2_psi_d_r_d_z_2d.npy"));
    let d2_psi_d_z2_2d: Array2<f64> = npy_reader_and_writer::read_npy_2d(&test_data_directory.join("d2_psi_d_z2_2d.npy"));

    // The grid row at Z = 0
    let i_z_row: usize = z.mapv(f64::abs).argmin().unwrap();
    assert_eq!(z[i_z_row], 0.0);
    let d_z: f64 = z[1] - z[0];

    // The row is round-off (below 1e-10) across the plasma; towards the edges of the grid, near the
    // coils, it is up to ~4e-7. Only the round-off is replaced
    let mut n_round_off: usize = 0;
    for row_pattern in ["as solved", "zero", "positive", "alternating sign"] {
        let mut d_psi_d_z_2d: Array2<f64> = d_psi_d_z_2d_as_solved.clone();
        n_round_off = 0;
        for i_r in 0..r.len() {
            let round_off: f64 = d_psi_d_z_2d_as_solved[(i_z_row, i_r)].abs();
            if round_off >= 1.0e-10 {
                continue;
            }
            n_round_off += 1;
            d_psi_d_z_2d[(i_z_row, i_r)] = match row_pattern {
                "as solved" => d_psi_d_z_2d_as_solved[(i_z_row, i_r)],
                "zero" => 0.0,
                "positive" => round_off,
                "alternating sign" => {
                    if i_r % 2 == 0 {
                        round_off
                    } else {
                        -round_off
                    }
                }
                _ => unreachable!(),
            };
        }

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

        // Exactly one stationary point near the magnetic axis, and it is a maximum
        let near_magnetic_axis: Vec<&StationaryPoint> = stationary_points
            .iter()
            .filter(|stationary_point: &&StationaryPoint| (1.05..=1.11).contains(&stationary_point.r) && stationary_point.z.abs() < 2.0 * d_z)
            .collect();
        assert_eq!(near_magnetic_axis.len(), 1, "{row_pattern}: stationary points = {stationary_points:#?}");
        let magnetic_axis: &StationaryPoint = near_magnetic_axis[0];
        assert!(
            magnetic_axis.hessian_determinant > 0.0 && magnetic_axis.hessian_trace < 0.0,
            "{row_pattern}: {magnetic_axis:#?}"
        );
        assert!((magnetic_axis.r - 1.07905).abs() < 1.0e-4, "{row_pattern}: {magnetic_axis:#?}");
        assert!(magnetic_axis.z.abs() < 1.0e-6 * d_z, "{row_pattern}: {magnetic_axis:#?}");

        // The upper and lower X-points are still found
        let n_x_points: usize = stationary_points
            .iter()
            .filter(|stationary_point: &&StationaryPoint| stationary_point.hessian_determinant < 0.0 && (1.4..=1.6).contains(&stationary_point.z.abs()))
            .count();
        assert_eq!(n_x_points, 2, "{row_pattern}: stationary points = {stationary_points:#?}");
    }
    assert!(n_round_off > 20, "most of the row should be round-off, but only {n_round_off} points are");
}
