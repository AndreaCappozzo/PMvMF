# =============================================================================
# Pure R Reference Implementations
# =============================================================================
# These functions provide readable R versions of the C++ implementations.
# They are not used by the package but serve as reference for understanding
# the algorithms and for testing/validation purposes.
# =============================================================================

#' Compute log of the normalizing constant H(kappa) for vMF (R reference)
#'
#' @description
#' Pure R implementation matching \code{lH_cpp}.
#' Computes log(0F1(nu+1; kappa^2/4)), matching the convention used by movMF:::lH.
#'
#' @param kappa Concentration parameter
#' @param nu Order parameter (d/2 - 1)
#' @return log H(kappa) matching movMF:::lH convention
#' @keywords internal
.lH_R <- function(kappa, nu) {
  if (kappa < 1e-10) {
    return(0.0)
  }

  # Use scaled Bessel function for numerical stability
  log_bessel_scaled <- log(besselI(kappa, nu, expon.scaled = TRUE))
  log_bessel <- kappa + log_bessel_scaled

  # log(0F1(nu+1; kappa^2/4)) = lgamma(nu+1) + nu*log(2) - nu*log(kappa) + log(I_nu(kappa))
  lgamma(nu + 1) + nu * log(2) - nu * log(kappa) + log_bessel
}

#' Compute A_p(kappa) = I_{nu+1}(kappa) / I_nu(kappa) (R reference)
#'
#' @description
#' Pure R implementation matching \code{A_p_cpp}.
#' This is the mean resultant length function, the derivative of log H w.r.t. kappa.
#'
#' @param kappa Concentration parameter
#' @param nu Order parameter (d/2 - 1)
#' @return A_p(kappa)
#' @keywords internal
.A_p_R <- function(kappa, nu) {
  if (kappa < 1e-10) {
    return(0.0)
  }

  bessel_nu_scaled <- besselI(kappa, nu, expon.scaled = TRUE)
  bessel_nup1_scaled <- besselI(kappa, nu + 1, expon.scaled = TRUE)

  if (bessel_nu_scaled < 1e-300) {
    return(1.0) # For very large kappa, A_p -> 1
  }

  bessel_nup1_scaled / bessel_nu_scaled
}

#' Compute derivative of A_p(kappa) (R reference)
#'
#' @description
#' Pure R implementation matching \code{A_p_prime_cpp}.
#' A''(kappa) = 1 - A_p^2 - (d-1)/kappa * A_p
#'
#' @param kappa Concentration parameter
#' @param nu Order parameter (d/2 - 1)
#' @return A''(kappa)
#' @keywords internal
.A_p_prime_R <- function(kappa, nu) {
  if (kappa < 1e-10) {
    return(1 / (2 * (nu + 1))) # Limiting value A_p'(0) = 1/d
  }

  A_p <- .A_p_R(kappa, nu)
  d <- 2 * (nu + 1) # dimension p

  1 - A_p^2 - (d - 1) / kappa * A_p
}

#' Compute second derivative of A_p(kappa) (R reference)
#'
#' @description
#' Pure R implementation matching \code{A_p_double_prime_cpp}.
#' Uses the cancellation-free form
#' \deqn{A_p''(\kappa) = -2 A_p A_p' - \frac{d-1}{\kappa} A_p (R_2 - A_p)}
#' with \eqn{R_2 = I_{\nu+2}/I_{\nu+1}}, obtained from the three-term Bessel
#' recurrence \eqn{A_p R_2 = 1 - (d/\kappa) A_p}. Needed by the analytical
#' gradients of the second-order delta-method correction.
#'
#' @param kappa Concentration parameter
#' @param nu Order parameter (d/2 - 1)
#' @return A_p''(kappa)
#' @keywords internal
.A_p_double_prime_R <- function(kappa, nu) {
  d <- 2 * (nu + 1) # dimension p

  if (kappa < 1e-6) {
    # Small-argument series (twice-differentiated A_p series)
    return(
      -6 * kappa / (d^2 * (d + 2)) + 40 * kappa^3 / (d^3 * (d + 2) * (d + 4))
    )
  }

  A_p <- .A_p_R(kappa, nu) # I_{nu+1} / I_nu
  R2 <- .A_p_R(kappa, nu + 1) # I_{nu+2} / I_{nu+1}
  A_pp <- .A_p_prime_R(kappa, nu)

  -2 * A_p * A_pp - (d - 1) / kappa * A_p * (R2 - A_p)
}

#' Compute KL divergence between two Dirichlet distributions (R reference)
#'
#' @description
#' Pure R implementation matching \code{kl_dirichlet_cpp}.
#' Computes KL(Dir(gamma) || Dir(alpha)) in closed form.
#'
#' @param gamma Variational parameters (length G)
#' @param alpha Prior parameters (length G)
#' @return KL divergence (scalar)
#' @keywords internal
.kl_dirichlet_R <- function(gamma, alpha) {
  gamma0 <- sum(gamma)
  alpha0 <- sum(alpha)

  kl <- lgamma(gamma0) - lgamma(alpha0)

  for (g in seq_along(gamma)) {
    kl <- kl + lgamma(alpha[g]) - lgamma(gamma[g])
    kl <- kl + (gamma[g] - alpha[g]) * (digamma(gamma[g]) - digamma(gamma0))
  }

  kl
}

#' Delta-method correction (R reference)
#'
#' @description
#' Pure R implementation matching \code{delta_correction_cpp}.
#' Computes (1/2) * tr(nabla^2 f(tau_bar) * Cov_q(tau)).
#'
#' @param theta Component canonical parameters (G x d)
#' @param theta_bar Expected blended parameter (length d)
#' @param gamma Variational Dirichlet parameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @return Correction term (scalar, non-negative)
#' @keywords internal
.delta_correction_R <- function(theta, theta_bar, gamma, nu) {
  G <- length(gamma)
  gamma0 <- sum(gamma)
  kappa_bar <- sqrt(sum(theta_bar^2))

  if (kappa_bar < 1e-10) {
    # At kappa_bar = 0, M(0) = I_d/d, so Hess = S/d and Delta = tr(CS)/(2d)
    d_val <- 2 * (nu + 1)
    theta_prod <- tcrossprod(theta)
    denom_cov <- gamma0^2 * (gamma0 + 1)
    trace_CS <- 0
    for (g in seq_len(G)) {
      for (h in seq_len(G)) {
        cov_gh <- if (g == h) {
          gamma[g] * (gamma0 - gamma[g]) / denom_cov
        } else {
          -gamma[g] * gamma[h] / denom_cov
        }
        trace_CS <- trace_CS + cov_gh * theta_prod[g, h]
      }
    }
    return(0.5 / d_val * trace_CS)
  }

  # Compute A'(kappa) and A''(kappa)
  A_p <- .A_p_R(kappa_bar, nu)
  A_pp <- .A_p_prime_R(kappa_bar, nu)

  # Mean direction

  mu_bar <- theta_bar / kappa_bar

  # Compute projections: theta_g' mu_bar
  proj_mu <- as.numeric(theta %*% mu_bar)

  # theta_g' theta_h matrix
  theta_prod <- tcrossprod(theta)

  # Build Hessian matrix
  coef1 <- A_pp
  coef2 <- A_p / kappa_bar

  Hess <- matrix(0, G, G)
  for (g in seq_len(G)) {
    for (h in seq_len(G)) {
      pm_g <- proj_mu[g]
      pm_h <- proj_mu[h]
      Hess[g, h] <- coef1 *
        pm_g *
        pm_h +
        coef2 * (theta_prod[g, h] - pm_g * pm_h)
    }
  }

  # Dirichlet covariance and trace computation
  denom <- gamma0^2 * (gamma0 + 1)
  trace_term <- 0

  for (g in seq_len(G)) {
    for (h in seq_len(G)) {
      if (g == h) {
        cov_gh <- gamma[g] * (gamma0 - gamma[g]) / denom
      } else {
        cov_gh <- -gamma[g] * gamma[h] / denom
      }
      trace_term <- trace_term + Hess[g, h] * cov_gh
    }
  }

  0.5 * trace_term
}

#' E-step objective function (R reference)
#'
#' @description
#' Pure R implementation matching \code{gamma_objective_cpp}.
#' Computes the negative ELBO contribution for observation i.
#'
#' @param z Unconstrained parameters (log(gamma))
#' @param x_i Observation vector (length d)
#' @param theta Component canonical parameters (G x d matrix)
#' @param alpha Dirichlet prior parameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta approximation (1 or 2)
#' @return Negative ELBO contribution (scalar)
#' @keywords internal
.gamma_objective_R <- function(z, x_i, theta, alpha, nu, delta_order) {
  # Transform z to gamma (gamma = exp(z) to ensure positivity)
  gamma_i <- exp(z)
  gamma0 <- sum(gamma_i)

  # Compute expected tau: tau_bar = gamma / gamma0
  tau_bar <- gamma_i / gamma0

  # Compute theta_bar = sum_g tau_bar_g * theta_g
  theta_bar <- as.numeric(crossprod(theta, tau_bar))
  kappa_bar <- sqrt(sum(theta_bar^2))

  # Expected log-likelihood (first-order approximation)
  ll_term <- sum(theta_bar * x_i) - .lH_R(kappa_bar, nu)

  # Add second-order correction if requested
  if (delta_order == 2) {
    correction <- .delta_correction_R(theta, theta_bar, gamma_i, nu)
    ll_term <- ll_term - correction
  }

  # KL divergence term
  kl_term <- .kl_dirichlet_R(gamma_i, alpha)

  # ELBO contribution for observation i
  elbo_i <- ll_term - kl_term

  # Return negative (for minimization)
  -elbo_i
}

#' E-step gradient function (R reference)
#'
#' @description
#' Pure R implementation matching \code{gamma_gradient_cpp}.
#' Computes the gradient of the negative ELBO w.r.t. z = log(gamma).
#'
#' When \code{delta_order = 2}, the gradient of the delta-method correction
#' term is computed via central finite differences in z-space. The correction
#' \eqn{\Delta(\gamma) = (1/2) tr(H_f(\bar\tau) \cdot Cov_q(\gamma))}
#' depends on \eqn{\gamma} through both the Hessian evaluation point
#' (\eqn{\bar\tau = \gamma/\gamma_0}) and the Dirichlet covariance. The C++
#' backend (\code{gamma_gradient_cpp}) implements the analytical gradient
#' (requiring \eqn{A_p''}, see \code{A_p_double_prime_cpp}); this numerical
#' version is kept as an independent validation reference.
#'
#' @param z Unconstrained parameters (log(gamma))
#' @param x_i Observation vector (length d)
#' @param theta Component canonical parameters (G x d matrix)
#' @param alpha Dirichlet prior parameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta approximation (1 or 2)
#' @return Gradient vector (length G)
#' @keywords internal
.gamma_gradient_R <- function(z, x_i, theta, alpha, nu, delta_order) {
  G <- length(z)
  d <- length(x_i)

  # Transform to gamma
  gamma_i <- exp(z)
  gamma0 <- sum(gamma_i)

  # tau_bar and theta_bar
  tau_bar <- gamma_i / gamma0
  theta_bar <- as.numeric(crossprod(theta, tau_bar))
  kappa_bar <- sqrt(sum(theta_bar^2))

  # Gradient w.r.t. tau_bar of the expected log-likelihood (first-order part)
  if (kappa_bar > 1e-10) {
    A_p <- .A_p_R(kappa_bar, nu)
    mu_bar <- theta_bar / kappa_bar
    residual <- x_i - A_p * mu_bar
    grad_ll_tau <- as.numeric(theta %*% residual)
  } else {
    grad_ll_tau <- as.numeric(theta %*% x_i)
  }

  # Gradient of LL w.r.t. gamma using chain rule for tau_bar
  sum_grad_tau <- sum(grad_ll_tau * tau_bar)
  grad_ll_gamma <- (grad_ll_tau - sum_grad_tau) / gamma0

  # Gradient of KL divergence w.r.t. gamma
  alpha0 <- sum(alpha)
  gamma0_minus_alpha0 <- gamma0 - alpha0
  trigamma_gamma0 <- trigamma(gamma0)

  grad_kl_gamma <- numeric(G)
  for (g in seq_len(G)) {
    grad_kl_gamma[g] <- (gamma_i[g] - alpha[g]) *
      trigamma(gamma_i[g]) -
      gamma0_minus_alpha0 * trigamma_gamma0
  }

  # Total gradient w.r.t. gamma (first-order LL part)
  grad_gamma <- grad_ll_gamma - grad_kl_gamma

  # Chain rule for z = log(gamma): d f / d z = (d f / d gamma) * gamma
  grad_z <- grad_gamma * gamma_i

  # --- Second-order correction gradient via central finite differences ---
  # ELBO_i = LL_first_order - Delta(z) - KL
  # d(ELBO)/dz needs -d(Delta)/dz, so we subtract the correction gradient.
  if (delta_order == 2) {
    eps <- sqrt(.Machine$double.eps)
    grad_correction_z <- numeric(G)

    for (k in seq_len(G)) {
      h <- eps * max(1.0, abs(z[k]))

      # Forward perturbation
      z_plus <- z
      z_plus[k] <- z[k] + h
      gamma_plus <- exp(z_plus)
      tau_plus <- gamma_plus / sum(gamma_plus)
      theta_bar_plus <- as.numeric(crossprod(theta, tau_plus))
      corr_plus <- .delta_correction_R(theta, theta_bar_plus, gamma_plus, nu)

      # Backward perturbation
      z_minus <- z
      z_minus[k] <- z[k] - h
      gamma_minus <- exp(z_minus)
      tau_minus <- gamma_minus / sum(gamma_minus)
      theta_bar_minus <- as.numeric(crossprod(theta, tau_minus))
      corr_minus <- .delta_correction_R(theta, theta_bar_minus, gamma_minus, nu)

      grad_correction_z[k] <- (corr_plus - corr_minus) / (2 * h)
    }

    # Correction is subtracted from ELBO, so its gradient is subtracted
    grad_z <- grad_z - grad_correction_z
  }

  # Return negative gradient (for minimization)
  -grad_z
}

#' E-step: Optimize gamma for all observations using BFGS (R reference)
#'
#' @description
#' Pure R implementation matching \code{e_step_all_cpp}.
#' Optimizes gamma_i for each observation using BFGS.
#'
#' @param x Data matrix (n x d)
#' @param theta Component canonical parameters (G x d)
#' @param gamma_init Initial variational parameters (n x G)
#' @param alpha Dirichlet prior parameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta approximation (1 or 2)
#' @param maxiter Maximum iterations for optimization
#' @param reltol Relative tolerance for convergence
#' @return Updated gamma matrix (n x G)
#' @keywords internal
.e_step_all_R <- function(
  x,
  theta,
  gamma_init,
  alpha,
  nu,
  delta_order,
  maxiter = 100L,
  reltol = 1e-6
) {
  n <- nrow(x)
  G <- nrow(theta)

  gamma_new <- matrix(0, nrow = n, ncol = G)

  for (i in seq_len(n)) {
    x_i <- x[i, ]
    gamma_i <- gamma_init[i, ]
    z <- log(gamma_i + 1e-300)

    opt_result <- optim(
      par = z,
      fn = .gamma_objective_R,
      gr = .gamma_gradient_R,
      x_i = x_i,
      theta = theta,
      alpha = alpha,
      nu = nu,
      delta_order = delta_order,
      method = "BFGS",
      control = list(maxit = maxiter, reltol = reltol)
    )

    # Transform back to gamma with bounds
    gamma_unbounded <- exp(opt_result$par)
    gamma_new[i, ] <- pmin(pmax(gamma_unbounded, 1e-10), 1e6)
  }

  gamma_new
}

#' M-step objective function (R reference)
#'
#' @description
#' Pure R implementation matching \code{m_step_objective_cpp}.
#' Computes the negative expected log-likelihood plus ridge penalty.
#'
#' When \code{delta_order = 2}, the second-order delta-method correction
#' is included in the objective. This makes the M-step consistent with the
#' corrected ELBO being tracked for convergence. The correction depends on
#' \code{theta} (through the Hessian of log H) and on \code{gamma} (through
#' the Dirichlet covariance); \code{gamma} is held fixed during the M-step.
#'
#' @param theta_vec Flattened theta parameters (G*d vector, row-major)
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param G Number of components
#' @param d Number of dimensions
#' @param nu Order parameter (d/2 - 1)
#' @param lambda Ridge penalty coefficient
#' @param delta_order Order of delta approximation (1 or 2)
#' @param gamma Variational Dirichlet parameters (n x G), required when
#'   \code{delta_order = 2}
#' @return Negative log-likelihood plus penalty (scalar)
#' @keywords internal
.m_step_objective_R <- function(
  theta_vec,
  x,
  tau_bar,
  G,
  d,
  nu,
  lambda = 0,
  delta_order = 1L,
  gamma = NULL
) {
  n <- nrow(x)

  # Reshape theta_vec to G x d matrix (row-major order)
  theta <- matrix(theta_vec, nrow = G, ncol = d, byrow = TRUE)

  loglik <- 0

  for (i in seq_len(n)) {
    tau_i <- tau_bar[i, ]
    x_i <- x[i, ]

    # theta_bar_i = sum_g tau_bar_ig * theta_g
    theta_bar_i <- as.numeric(crossprod(theta, tau_i))
    kappa_bar_i <- sqrt(sum(theta_bar_i^2))

    ll_i <- sum(x_i * theta_bar_i) - .lH_R(kappa_bar_i, nu)

    # Second-order correction: subtract (1/2) tr(H_f * Cov_q)
    # H_f depends on theta (being optimized); Cov_q depends on gamma (fixed)
    if (delta_order == 2 && !is.null(gamma)) {
      ll_i <- ll_i - .delta_correction_R(theta, theta_bar_i, gamma[i, ], nu)
    }

    loglik <- loglik + ll_i
  }

  # Add ridge penalty
  penalty <- 0
  if (lambda > 0) {
    for (g in seq_len(G)) {
      penalty <- penalty + sum(theta[g, ]^2)
    }
    penalty <- 0.5 * lambda * penalty
  }

  # Return negative (loglik - penalty) for minimization
  -loglik + penalty
}

#' M-step gradient function (R reference)
#'
#' @description
#' Pure R implementation matching \code{m_step_gradient_cpp}.
#' Computes the gradient of the negative expected log-likelihood.
#'
#' When \code{delta_order = 2}, the gradient of the delta-method correction
#' w.r.t. \code{theta} is computed via central finite differences. The C++
#' backend (\code{m_step_gradient_cpp}) implements the analytical gradient
#' (requiring \eqn{A_p''}, see \code{A_p_double_prime_cpp}); this numerical
#' version is kept as an independent validation reference.
#'
#' @param theta_vec Flattened theta parameters (G*d vector, row-major)
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param G Number of components
#' @param d Number of dimensions
#' @param nu Order parameter (d/2 - 1)
#' @param lambda Ridge penalty coefficient
#' @param delta_order Order of delta approximation (1 or 2)
#' @param gamma Variational Dirichlet parameters (n x G), required when
#'   \code{delta_order = 2}
#' @return Gradient vector (G*d, row-major)
#' @keywords internal
.m_step_gradient_R <- function(
  theta_vec,
  x,
  tau_bar,
  G,
  d,
  nu,
  lambda = 0,
  delta_order = 1L,
  gamma = NULL
) {
  n <- nrow(x)

  # Reshape theta_vec to G x d matrix
  theta <- matrix(theta_vec, nrow = G, ncol = d, byrow = TRUE)

  grad_theta <- matrix(0, nrow = G, ncol = d)

  # --- First-order gradient (analytical) ---
  for (i in seq_len(n)) {
    tau_i <- tau_bar[i, ]
    x_i <- x[i, ]

    theta_bar_i <- as.numeric(crossprod(theta, tau_i))
    kappa_bar_i <- sqrt(sum(theta_bar_i^2))

    if (kappa_bar_i > 1e-10) {
      A_p <- .A_p_R(kappa_bar_i, nu)
      mu_bar_i <- theta_bar_i / kappa_bar_i
      residual <- x_i - A_p * mu_bar_i
    } else {
      residual <- x_i
    }

    for (g in seq_len(G)) {
      grad_theta[g, ] <- grad_theta[g, ] + tau_i[g] * residual
    }
  }

  # Add gradient of ridge penalty
  if (lambda > 0) {
    grad_theta <- grad_theta - lambda * theta
  }

  # Flatten to vector (row-major): this is d(LL_first_order - penalty)/d(theta)
  grad_vec <- as.vector(t(grad_theta))

  # --- Second-order correction gradient via central finite differences ---
  # The correction sum_i Delta_i depends on theta through H_f.
  # We compute d(sum_i Delta_i)/d(theta_vec) numerically and subtract it,
  # since ELBO = LL_first_order - sum_i Delta_i - penalty.
  if (delta_order == 2 && !is.null(gamma)) {
    eps <- sqrt(.Machine$double.eps)
    Gd <- G * d
    grad_correction <- numeric(Gd)

    for (j in seq_len(Gd)) {
      h <- eps * max(1.0, abs(theta_vec[j]))

      # Evaluate total correction at theta + h*e_j and theta - h*e_j
      corr_plus <- 0
      corr_minus <- 0

      theta_vec_p <- theta_vec
      theta_vec_p[j] <- theta_vec[j] + h
      theta_p <- matrix(theta_vec_p, nrow = G, ncol = d, byrow = TRUE)

      theta_vec_m <- theta_vec
      theta_vec_m[j] <- theta_vec[j] - h
      theta_m <- matrix(theta_vec_m, nrow = G, ncol = d, byrow = TRUE)

      for (i in seq_len(n)) {
        tau_i <- tau_bar[i, ]

        theta_bar_p <- as.numeric(crossprod(theta_p, tau_i))
        kappa_bar_p <- sqrt(sum(theta_bar_p^2))
        corr_plus <- corr_plus +
          .delta_correction_R(theta_p, theta_bar_p, gamma[i, ], nu)

        theta_bar_m <- as.numeric(crossprod(theta_m, tau_i))
        kappa_bar_m <- sqrt(sum(theta_bar_m^2))
        corr_minus <- corr_minus +
          .delta_correction_R(theta_m, theta_bar_m, gamma[i, ], nu)
      }

      grad_correction[j] <- (corr_plus - corr_minus) / (2 * h)
    }

    # Subtract because ELBO = LL_first_order - correction - penalty
    grad_vec <- grad_vec - grad_correction
  }

  -grad_vec
}

#' M-step using BFGS optimizer (R reference)
#'
#' @description
#' Pure R implementation matching \code{m_step_cpp}.
#' Optimizes theta parameters using BFGS.
#'
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param theta_init Initial theta parameters (G x d)
#' @param nu Order parameter (d/2 - 1)
#' @param lambda Ridge penalty coefficient
#' @param delta_order Order of delta approximation (1 or 2)
#' @param gamma Variational Dirichlet parameters (n x G), required when
#'   \code{delta_order = 2}
#' @param maxiter Maximum iterations
#' @param reltol Relative tolerance
#' @return Optimized theta matrix (G x d)
#' @keywords internal
.m_step_R <- function(
  x,
  tau_bar,
  theta_init,
  nu,
  lambda = 0,
  delta_order = 1L,
  gamma = NULL,
  maxiter = 100L,
  reltol = 1e-6
) {
  G <- nrow(theta_init)
  d <- ncol(theta_init)

  # Flatten theta to vector (row-major)
  z <- as.vector(t(theta_init))

  opt_result <- optim(
    par = z,
    fn = .m_step_objective_R,
    gr = .m_step_gradient_R,
    x = x,
    tau_bar = tau_bar,
    G = G,
    d = d,
    nu = nu,
    lambda = lambda,
    delta_order = delta_order,
    gamma = gamma,
    method = "BFGS",
    control = list(maxit = maxiter, reltol = reltol)
  )

  # Reshape back to matrix
  matrix(opt_result$par, nrow = G, ncol = d, byrow = TRUE)
}

#' Compute expected log-likelihood only (R reference)
#'
#' @description
#' Pure R implementation matching \code{compute_expected_loglik_cpp}.
#' Computes only the expected log-likelihood portion of the ELBO,
#' without the KL divergence or ridge penalty terms.
#'
#' @param x Data matrix (n x d)
#' @param theta Component canonical parameters (G x d)
#' @param gamma Variational Dirichlet parameters (n x G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta approximation (1 or 2)
#' @return Expected log-likelihood value
#' @keywords internal
.compute_expected_loglik_R <- function(
  x,
  theta,
  gamma,
  nu,
  delta_order
) {
  n <- nrow(x)

  loglik <- 0

  for (i in seq_len(n)) {
    x_i <- x[i, ]
    gamma_i <- gamma[i, ]
    gamma0 <- sum(gamma_i)

    # Expected tau
    tau_bar <- gamma_i / gamma0

    # theta_bar and kappa_bar
    theta_bar <- as.numeric(crossprod(theta, tau_bar))
    kappa_bar <- sqrt(sum(theta_bar^2))

    # Expected log-likelihood (first-order)
    ll_term <- sum(theta_bar * x_i) - .lH_R(kappa_bar, nu)

    # Second-order correction
    if (delta_order == 2) {
      correction <- .delta_correction_R(theta, theta_bar, gamma_i, nu)
      ll_term <- ll_term - correction
    }

    loglik <- loglik + ll_term
  }

  loglik
}

#' Compute the full ELBO (R reference)
#'
#' @description
#' Pure R implementation matching \code{compute_elbo_cpp}.
#' Computes the Evidence Lower Bound.
#'
#' @param x Data matrix (n x d)
#' @param theta Component canonical parameters (G x d)
#' @param gamma Variational Dirichlet parameters (n x G)
#' @param alpha Dirichlet prior parameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta approximation (1 or 2)
#' @param lambda Ridge penalty coefficient
#' @return ELBO value
#' @keywords internal
.compute_elbo_R <- function(
  x,
  theta,
  gamma,
  alpha,
  nu,
  delta_order,
  lambda = 0
) {
  n <- nrow(x)
  G <- nrow(theta)
  d <- ncol(theta)

  elbo <- 0

  for (i in seq_len(n)) {
    x_i <- x[i, ]
    gamma_i <- gamma[i, ]
    gamma0 <- sum(gamma_i)

    # Expected tau
    tau_bar <- gamma_i / gamma0

    # theta_bar and kappa_bar
    theta_bar <- as.numeric(crossprod(theta, tau_bar))
    kappa_bar <- sqrt(sum(theta_bar^2))

    # Expected log-likelihood (first-order)
    ll_term <- sum(theta_bar * x_i) - .lH_R(kappa_bar, nu)

    # Second-order correction
    if (delta_order == 2) {
      correction <- .delta_correction_R(theta, theta_bar, gamma_i, nu)
      ll_term <- ll_term - correction
    }

    # KL divergence
    kl_term <- .kl_dirichlet_R(gamma_i, alpha)

    elbo <- elbo + ll_term - kl_term
  }

  # Subtract ridge penalty
  if (lambda > 0) {
    penalty <- 0
    for (g in seq_len(G)) {
      penalty <- penalty + sum(theta[g, ]^2)
    }
    elbo <- elbo - 0.5 * lambda * penalty
  }

  elbo
}

# =============================================================================
# Kappa Monitoring Utilities
# =============================================================================

#' Monitor kappa growth across VEM iterations
#'
#' @description
#' Checks whether concentration parameters kappa are growing unboundedly.
#' Designed to be called at each VEM iteration; accumulates a trace and
#' warns if kappa exceeds a threshold or shows sustained monotonic growth.
#'
#' @param kappa Current concentration parameters (length G)
#' @param kappa_trace Matrix of previous kappa values (iter x G), or NULL
#'   on first call
#' @param iter Current iteration number
#' @param warn_threshold Scalar; warn if any kappa exceeds this value
#'   (default: 500)
#' @param warn_growth Integer; warn if kappa has increased monotonically
#'   for this many consecutive iterations (default: 20)
#' @param verbose Logical; print diagnostic messages
#' @return Updated kappa_trace matrix (iter x G) with the new row appended
#' @keywords internal
.kappa_monitor_R <- function(
  kappa,
  kappa_trace = NULL,
  iter = 1L,
  warn_threshold = 500,
  warn_growth = 20L,
  verbose = FALSE
) {
  G <- length(kappa)

  # Append current kappa to trace
  if (is.null(kappa_trace)) {
    kappa_trace <- matrix(kappa, nrow = 1, ncol = G)
  } else {
    kappa_trace <- rbind(kappa_trace, kappa)
  }
  colnames(kappa_trace) <- paste0("kappa_", seq_len(G))

  n_iter <- nrow(kappa_trace)

  # Check 1: Absolute threshold
  if (any(kappa > warn_threshold)) {
    offending <- which(kappa > warn_threshold)
    if (verbose) {
      warning(
        sprintf(
          "Iter %d: kappa exceeds threshold (%.0f) for component(s) %s: %s",
          iter,
          warn_threshold,
          paste(offending, collapse = ", "),
          paste(round(kappa[offending], 1), collapse = ", ")
        ),
        call. = FALSE
      )
    }
  }

  # Check 2: Sustained monotonic growth
  if (n_iter >= warn_growth) {
    tail_kappa <- kappa_trace[(n_iter - warn_growth + 1):n_iter, , drop = FALSE]
    for (g in seq_len(G)) {
      diffs <- diff(tail_kappa[, g])
      if (all(diffs > 0)) {
        if (verbose) {
          warning(
            sprintf(
              "Iter %d: kappa_%d has increased monotonically for %d consecutive iterations (%.1f -> %.1f)",
              iter,
              g,
              warn_growth,
              tail_kappa[1, g],
              tail_kappa[nrow(tail_kappa), g]
            ),
            call. = FALSE
          )
        }
      }
    }
  }

  kappa_trace
}
