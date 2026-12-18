//! Why a method of an analytic equilibrium, `GuazzottoFreidberg` or `BuxtonProkopyszyn`, failed.

/// Why a method of an analytic equilibrium failed, in the two kinds its callers tell apart, e.g. as Python's `ValueError` and `RuntimeError`.
#[derive(Clone, Debug, PartialEq)]
pub enum AnalyticEquilibriumError {
    /// What the method was given cannot be used, e.g. its settings, or an IDS which cannot be read
    Input(String),
    /// What was asked cannot be calculated, e.g. as `solve` has not run, or as the calculation failed
    Calculation(String),
}
