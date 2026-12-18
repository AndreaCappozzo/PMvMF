# PMvMF 0.1.1

* `cv_PMvMF(metric = "marglik")` now estimates the held-out marginal log-likelihood by importance sampling, with proposal `Dir(gamma_i / 2)` built from the held-out variational parameters (new `log_marginal_is_cpp()`). Sampling from the Dirichlet prior (`log_marginal_cpp()`, still available) is biased downwards by up to several nats per observation in high-dimensional, high-concentration settings, by an amount that grows with `G`. The smallest importance-sampling effective sample size of each fold cell is reported in `celbo_folds$min_ess`.
* The M-step is now warm-started at the current component parameters (or at the weighted vMF MLE if that has a better objective), so it can no longer decrease the regularized ELBO. In the long VEM run its BFGS settings are `control_PMvMF(m_maxiter = 500, m_reltol = 1e-8)` (previously hard-coded to 100 and 1e-6, which let the M-step stall near convergence); the short em-EM runs keep 100 and 1e-6.
* Convergence of `PMvMF()` now requires a non-negative relative ELBO change below `reltol` and a maximal change of the expected memberships below the new `control_PMvMF(tau_tol = 1e-4)`. A decrease of the ELBO triggers a warning and is never taken as convergence.
* `lH_cpp()` no longer switches to the asymptotic approximation for large arguments (e.g. kappa > 1200 at d = 512), where it was off by about 0.04 nats and inconsistent with `A_p_cpp()`. The overflow-prone rescaling in the intermediate branch was removed.

# PMvMF 0.1.0

* cv_PMvMF now rescales the rows of `x` to unit norm before fitting and held-out scoring, so fold scores are computed on normalized data even when the input rows are not unit vectors (the evaluation path previously received unnormalized held-out data).
* cv_PMvMF now excludes a `(G, lambda)` cell from selection when any of its fold fits fails to converge, instead of silently averaging over the remaining folds; a warning is issued, and the new `n_folds_ok` column of `cv_results` records the number of usable folds per cell.
* cv_PMvMF now reports the fold standard error of the selected cell in the new `best_se` component and prints it next to the selected `(G, lambda)`.
