// The Python classes of the analytic solutions to the Grad-Shafranov equation, each in the Python module which mirrors its `gsfit` module,
// e.g. `gsfit_rs.analytic_grad_shafranov.buxton_prokopyszyn`.

// Load submodules
mod analytic_equilibrium_error;
mod buxton_prokopyszyn;
mod guazzotto_freidberg;

// Public flattened exports
pub use buxton_prokopyszyn::PyBuxtonProkopyszyn;
pub use guazzotto_freidberg::PyGuazzottoFreidberg;
