// Load modules
// Each file reads one kind of sensor from the Magnetics IDS: it copies the sensors' measurements into the Equilibrium IDS, and calculates
// their Greens tables, each in a Rust only `impl GradShafranov` block; so there is nothing to expose.
// `isoflux`, `isoflux_boundary` and `stationary_point` are the constraints at points which can move, custom keys of the Magnetics IDS,
// which share `moving_point`
mod b_field_pol_probe;
mod diamagnetic_flux;
mod flux_loop;
// mod hall_probes; // Hall probes are not yet implemented
mod ip;
mod isoflux;
mod isoflux_boundary;
mod moving_point;
mod rogowski_coil;
mod stationary_point;
