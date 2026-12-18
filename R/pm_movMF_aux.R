#' Initialize parameters for Variational EM algorithm
#'
#' @description
#' Initializes the component parameters (theta) and variational Dirichlet
#' parameters (gamma) for the VEM algorithm.
#'
#' @details
#' **Variational parameters.** The initial \eqn{\gamma_i} are set to
#' \eqn{\alpha + P_i}, where \eqn{P_i} is the soft membership vector from
#' spherical k-means (or a hard one-hot vector for random ID initialization).
#' This incorporates clustering information into the variational posterior
#' from the start, rather than the uninformative \eqn{\gamma_i = \alpha}.
#'
#' **Component parameters.** The initial \eqn{\theta_g} are computed via the
#' **component-wise weighted MLE** for a standard mixture of vMF distributions,
#' treating the soft memberships \eqn{\bar{\tau}} as fixed weights. This is a
#' deliberate approximation: in the partial membership model, the M-step
#' updates are coupled across components through the blended log-normalizer
#' \eqn{\log H(\|\bar{\theta}_i\|)} where
#' \eqn{\bar{\theta}_i = \sum_g \bar{\tau}_{ig} \theta_g}. However, when the
#' initial memberships are near-hard (as they typically are from spherical
#' k-means), the PM-vMF objective approximately decomposes by component,
#' making the weighted MLE a good starting point. The ridge penalty is also
#' omitted at initialization; both the coupling and the penalty are correctly
#' handled from the first VEM iteration onward via the joint BFGS optimizer
#' in \code{.m_step()}.
#'
#' @param x Data matrix (n x d)
#' @param n Number of observations
#' @param d Number of dimensions
#' @param G Number of components
#' @param alpha Dirichlet prior hyperparameters (length G)
#' @param start Initialization method: \code{"p"} (random partition),
#'   \code{"s"} (maxmin greedy from random seed), \code{"S"} (maxmin greedy
#'   from data centroid; deterministic), or \code{"i"} (random class IDs).
#'   Can also be a matrix of soft membership weights or a vector of class IDs.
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
  control = control_PMvMF()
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
#' @param control List of control parameters from control_PMvMF()
#' @return Updated gamma matrix (n x G)
#' @keywords internal
.e_step <- function(
  x,
  theta,
  gamma,
  alpha,
  nu,
  delta_order = 1L,
  control = control_PMvMF()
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
#' When \code{delta_order = 1} (plug-in approximation):
#' \deqn{\sum_i [\bar{\theta}_i' x_i - \log H(||\bar{\theta}_i||)] - \lambda/2 \sum_g ||\theta_g||^2}
#'
#' When \code{delta_order = 2}, the second-order delta-method correction is
#' included in the M-step objective so that it is consistent with the ELBO
#' being tracked for convergence. This requires \code{gamma} (to compute the
#' Dirichlet covariance). Both orders use the C++ BFGS backend; the
#' correction and its analytical gradient are implemented in
#' \code{m_step_objective_cpp} / \code{m_step_gradient_cpp}.
#'
#' @param x Data matrix (n x d)
#' @param tau_bar Expected membership weights (n x G)
#' @param n Number of observations
#' @param d Number of dimensions
#' @param do_kappa Function to compute kappa (used for initialization)
#' @param lambda Ridge penalty coefficient (default 0, no penalty)
#' @param delta_order Order of delta-method approximation (1 or 2)
#' @param gamma Variational Dirichlet parameters (n x G), required when
#'   \code{delta_order = 2}
#' @param verbose Logical; print warnings if TRUE
#' @param theta_current Current component parameters (G x d). If supplied, the
#'   BFGS starts from it unless the weighted vMF MLE has a better objective, so
#'   the M-step cannot decrease the regularized ELBO.
#' @param maxiter Maximum number of BFGS iterations (default 500)
#' @param reltol Relative gradient tolerance of the BFGS (default 1e-8)
#' @return List with mu and kappa, or NULL if degenerate
#' @keywords internal
.m_step <- function(
  x,
  tau_bar,
  n,
  d,
  do_kappa,
  lambda = 0,
  delta_order = 1L,
  gamma = NULL,
  verbose = FALSE,
  theta_current = NULL,
  maxiter = 500L,
  reltol = 1e-8
) {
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

  if (delta_order == 2L && is.null(gamma)) {
    stop("gamma must be provided when delta_order = 2")
  }

  gamma_arg <- if (is.null(gamma)) matrix(0, 0L, 0L) else gamma

  # [patch] Warm start: begin BFGS at the current Theta (if supplied) unless
  # the weighted-MLE point has a better objective. BFGS with Armijo steps never
  # increases the objective from its starting point, so the M-step can no
  # longer decrease the regularized ELBO.
  if (!is.null(theta_current)) {
    obj <- function(th) {
      m_step_objective_cpp(
        as.vector(t(th)), x, tau_bar, G, d, nu, lambda,
        as.integer(delta_order), gamma_arg
      )
    }
    if (obj(theta_current) <= obj(theta_init)) theta_init <- theta_current
  }

  # C++ BFGS for both orders; the second-order correction and its analytical
  # gradient live in m_step_objective_cpp / m_step_gradient_cpp
  theta_opt <- m_step_cpp(
    x = x,
    tau_bar = tau_bar,
    theta_init = theta_init,
    nu = nu,
    lambda = lambda,
    delta_order = as.integer(delta_order),
    gamma = gamma_arg,
    maxiter = as.integer(maxiter),
    reltol = reltol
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
