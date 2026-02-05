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
    return(1 / (2 * nu + 3)) # Limiting value as kappa -> 0
  }

  A_p <- .A_p_R(kappa, nu)
  d <- 2 * (nu + 1) # dimension p

  1 - A_p^2 - (d - 1) / kappa * A_p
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
    return(0.0)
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
  if (delta_order == 2 && kappa_bar > 1e-10) {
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

  # Gradient w.r.t. tau_bar of the expected log-likelihood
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

  # Total gradient w.r.t. gamma
  grad_gamma <- grad_ll_gamma - grad_kl_gamma

  # Chain rule for z = log(gamma): d f / d z = (d f / d gamma) * gamma
  grad_z <- grad_gamma * gamma_i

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
#' @param theta_vec Flattened theta parameters (G*d vector, row-major)
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param G Number of components
#' @param d Number of dimensions
#' @param nu Order parameter (d/2 - 1)
#' @param lambda Ridge penalty coefficient
#' @return Negative log-likelihood plus penalty (scalar)
#' @keywords internal
.m_step_objective_R <- function(theta_vec, x, tau_bar, G, d, nu, lambda = 0) {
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

    loglik <- loglik + sum(x_i * theta_bar_i) - .lH_R(kappa_bar_i, nu)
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
#' @param theta_vec Flattened theta parameters (G*d vector, row-major)
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param G Number of components
#' @param d Number of dimensions
#' @param nu Order parameter (d/2 - 1)
#' @param lambda Ridge penalty coefficient
#' @return Gradient vector (G*d, row-major)
#' @keywords internal
.m_step_gradient_R <- function(theta_vec, x, tau_bar, G, d, nu, lambda = 0) {
  n <- nrow(x)

  # Reshape theta_vec to G x d matrix
  theta <- matrix(theta_vec, nrow = G, ncol = d, byrow = TRUE)

  grad_theta <- matrix(0, nrow = G, ncol = d)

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

  # Flatten to vector (row-major)
  grad_vec <- as.vector(t(grad_theta))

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
    if (delta_order == 2 && kappa_bar > 1e-10) {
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
    if (delta_order == 2 && kappa_bar > 1e-10) {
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
