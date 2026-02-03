#' Initialize parameters for Variational EM algorithm
#'
#' @description
#' Initializes the component parameters (theta) and variational Dirichlet
#' parameters (gamma) for the VEM algorithm.
#'
#' @param x Data matrix (n x d)
#' @param n Number of observations
#' @param d Number of dimensions
#' @param G Number of components
#' @param alpha Dirichlet prior hyperparameters (length G)
#' @param start Initialization method: "p" (partition-based), "s"/"S" (seeds),
#'   or "i" (random ids)
#' @param control List of control parameters
#' @return List with:
#'   \item{theta}{Initial component parameters (G x d matrix)}
#'   \item{gamma}{Initial variational parameters (n x G matrix)}
#' @keywords internal
.initialize_params_vem <- function(
  x,
  n,
  d,
  G,
  alpha,
  start = "p",
  control = control_PMmovMF()
) {
  # Get kappa solver from control
  solve_kappa_obj <- movMF:::get_solve_kappa(control$kappa_method)
  do_kappa <- solve_kappa_obj$do_kappa

  # Initialize membership weights (tau) based on method
  if (is.character(start)) {
    if (start %in% c("p", "S", "s")) {
      M <- skmeans:::.skmeans_init_for_normalized_x(x, G, start)
      D <- pmax(1 - tcrossprod(x, M), 0)
      P <- clue:::.memberships_from_cross_dissimilarities(D, 2)
    } else if (start == "i") {
      ids <- sample.int(G, n, replace = TRUE)
      P <- .posterior_from_ids(ids, G)
    } else {
      stop("Invalid initialization method 'start'")
    }
  } else if (!is.null(dim(start))) {
    P <- start
  } else {
    ids <- match(start, sort(unique(start)))
    P <- .posterior_from_ids(ids, G)
  }

  # Initialize variational parameters gamma from soft assignments
  # gamma_ig = alpha_g + P_ig (so posterior is prior + "pseudo-counts")
  gamma <- sweep(P, 2, alpha, "+")

  # Use expected tau from gamma for theta initialization
  gamma_sum <- rowSums(gamma)
  tau_bar <- gamma / gamma_sum

  # Perform one M-step to get initial component parameters
  w <- colSums(tau_bar)
  M <- crossprod(tau_bar, x)
  norms <- sqrt(rowSums(M^2))
  mu_init <- M / ifelse(norms > 0, norms, 1)
  kappa_init <- do_kappa(norms, w, d, nu = 0)

  # Construct theta = kappa * mu
  theta_init <- mu_init * kappa_init

  return(list(theta = theta_init, gamma = gamma))
}

#' Convert class IDs to posterior probability matrix
#'
#' @param ids Vector of class IDs
#' @param k Number of classes
#' @return Binary posterior probability matrix (n x k)
#' @keywords internal
.posterior_from_ids <- function(ids, k) {
  n <- length(ids)
  P <- matrix(0, nrow = n, ncol = k)
  P[cbind(seq_len(n), ids)] <- 1
  P
}

#' E-step: Update variational Dirichlet parameters
#'
#' @description
#' For fixed component parameters, optimize the variational Dirichlet
#' parameters gamma_i for each observation by maximizing the ELBO.
#'
#' The ELBO for observation i is:
#' \deqn{L_i = E_q[\theta(\tau_i)' x_i] - E_q[\log H(||\theta(\tau_i)||)] - KL(q_i || p(\tau_i | \alpha))}
#'
#' Using first-order delta approximation:
#' \deqn{E_q[\log H] \approx \log H(||\bar{\theta}_i||)}
#'
#' Using second-order delta approximation, a correction term based on the
#' Hessian of log H and the Dirichlet covariance is added.
#'
#' @param x Data matrix (n x d)
#' @param theta Canonical parameters (G x d)
#' @param gamma Current variational parameters (n x G)
#' @param alpha Dirichlet prior hyperparameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta-method approximation (1 or 2)
#' @param control List of control parameters from control_PMmovMF()
#' @return Updated gamma matrix (n x G)
#' @keywords internal
.e_step <- function(
  x,
  theta,
  gamma,
  alpha,
  nu,
  delta_order = 1L,
  control = control_PMmovMF()
) {
  # Optimize gamma using vectorized C++ implementation
  gamma_new <- e_step_all_cpp(
    x = x,
    theta = theta,
    gamma_init = gamma,
    alpha = alpha,
    nu = nu,
    delta_order = as.integer(delta_order),
    maxiter = control$gamma_maxiter,
    reltol = control$gamma_reltol
  )

  return(gamma_new)
}

#' M-step: Update component parameters
#'
#' @description
#' For fixed variational posteriors (specifically the expected memberships
#' tau_bar), update the component canonical parameters by maximizing the
#' expected log-likelihood portion of the ELBO, with optional ridge penalty.
#'
#' Under the plug-in approximation:
#' \deqn{\sum_i [\bar{\theta}_i' x_i - \log H(||\bar{\theta}_i||)] - \lambda/2 \sum_g ||\theta_g||^2}
#'
#' The gradient is:
#' \deqn{\nabla_{\theta_g} = \sum_i \bar{\tau}_{ig} (x_i - A_p(\bar{\kappa}_i) \bar{\mu}_i) - \lambda \theta_g}
#'
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param n Number of observations
#' @param d Number of dimensions
#' @param do_kappa Function to compute kappa (used for initialization)
#' @param lambda Ridge penalty coefficient (default 0, no penalty)
#' @param verbose Logical; print warnings if TRUE
#' @return List with mu and kappa, or NULL if degenerate
#' @keywords internal
.m_step <- function(x, tau_bar, n, d, do_kappa, lambda = 0, verbose = FALSE) {
  G <- ncol(tau_bar)
  nu <- d / 2 - 1

  # Check for degenerate components
  n_eff <- colSums(tau_bar)
  if (any(n_eff < 1e-8)) {
    if (verbose) {
      cat("Warning: Degenerate component detected\n")
    }
    return(NULL)
  }

  # Initialize using the weighted MLE approach (good starting point)
  R <- crossprod(tau_bar, x) # G x d matrix
  norms <- sqrt(rowSums(R^2))
  mu_init <- R / ifelse(norms > 0, norms, 1)
  kappa_init <- do_kappa(norms, n_eff, d, nu = 0)
  theta_init <- mu_init * kappa_init

  # Optimize using C++ BFGS with ridge penalty
  theta_opt <- m_step_cpp(
    x = x,
    tau_bar = tau_bar,
    theta_init = theta_init,
    nu = nu,
    lambda = lambda,
    maxiter = 100L,
    reltol = 1e-6
  )

  # Convert to mu and kappa
  mu <- matrix(0, nrow = G, ncol = d)
  kappa <- numeric(G)

  for (g in seq_len(G)) {
    kappa[g] <- sqrt(sum(theta_opt[g, ]^2))
    mu[g, ] <- if (kappa[g] > 1e-10) {
      theta_opt[g, ] / kappa[g]
    } else {
      theta_opt[g, ]
    }
  }

  return(list(mu = mu, kappa = kappa))
}

#' Compute the Evidence Lower Bound (ELBO)
#'
#' @description
#' Computes the ELBO for the partial membership vMF model:
#' \deqn{ELBO = \sum_i [E_q[\log p(x_i | \tau_i)] - KL(q_i || p(\tau_i | \alpha))]
#'       - \lambda/2 \sum_g ||\theta_g||^2}
#'
#' The expected log-likelihood uses a first-order (plug-in) or second-order
#' (delta-method corrected) approximation.
#'
#' @param x Data matrix (n x d)
#' @param theta Canonical parameters (G x d)
#' @param gamma Variational Dirichlet parameters (n x G)
#' @param alpha Dirichlet prior hyperparameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @param delta_order Order of delta-method approximation (1 or 2)
#' @param lambda Ridge penalty coefficient (default 0, no penalty)
#' @return ELBO value (scalar)
#' @keywords internal
.compute_elbo <- function(
  x,
  theta,
  gamma,
  alpha,
  nu,
  delta_order = 1L,
  lambda = 0
) {
  # Use Rcpp implementation for efficiency
  return(compute_elbo_cpp(
    x = x,
    theta = theta,
    gamma = gamma,
    alpha = alpha,
    nu = nu,
    delta_order = as.integer(delta_order),
    lambda = lambda
  ))
}

#' Compute second-order delta-method correction for expected log-normalizer
#'
#' @description
#' Computes the trace correction term:
#' \deqn{\frac{1}{2} tr(\nabla^2 f(\bar{\tau}) Cov_q(\tau))}
#'
#' where f(tau) = log H(||theta(tau)||).
#'
#' @param theta Component canonical parameters (G x d)
#' @param theta_bar Expected blended parameter (length d)
#' @param gamma Variational Dirichlet parameters (length G)
#' @param nu Order parameter (d/2 - 1)
#' @return Correction term (scalar, non-negative)
#' @keywords internal
.delta_correction <- function(theta, theta_bar, gamma, nu) {
  # Use C++ implementation for efficiency
  return(delta_correction_cpp(
    theta = theta,
    theta_bar = theta_bar,
    gamma = gamma,
    nu = nu
  ))
}
