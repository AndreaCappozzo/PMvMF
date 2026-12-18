#' Variational EM for Partial Membership von Mises-Fisher Distributions
#'
#' @description
#' Fits a partial membership von Mises-Fisher model using Variational EM with
#' ridge regularization.
#' Each observation has a latent partial membership vector \eqn{\tau_i \in \Delta^{G-1}}
#' drawn from a Dirichlet prior with hyperparameters \eqn{\alpha}. The observation-level
#' canonical parameter is \eqn{\theta_i = \sum_g \tau_{ig} \theta_g}.
#'
#' The algorithm approximates the posterior \eqn{p(\tau_i | x_i, \Theta)} using a
#' variational Dirichlet distribution \eqn{q_i(\tau_i) = \text{Dir}(\gamma_i)}, and
#' maximizes the regularized Evidence Lower Bound (ELBO).
#'
#' @details
#' The regularized ELBO for observation \eqn{i} is:
#' \deqn{\mathcal{L}_i = E_{q_i}[\log p(x_i | \tau_i)] - KL(q_i || p(\tau_i | \alpha))
#'       - \lambda/2 \sum_g ||\theta_g||^2}
#'
#' The ridge penalty on \eqn{||\theta_g||^2} is essential for avoiding degenerate
#' solutions where concentration parameters \eqn{\kappa_g} grow unboundedly. The
#' penalty coefficient \eqn{\lambda} (default 0.1) can be adjusted via
#' \code{control_PMvMF(lambda = ...)}.
#'
#' The expected log-likelihood uses a first-order (plug-in) or second-order
#' (delta-method corrected) approximation for the intractable expectation of
#' the log-normalizing constant.
#'
#' @param x Data matrix (n x d) where each row is a unit vector on the hypersphere
#' @param G Number of mixture components (following mclust convention)
#' @param control List of control parameters. See \code{\link{control_PMvMF}} for details.
#'   Default values are obtained by calling \code{control_PMvMF()}. Key parameters:
#'   \itemize{
#'     \item{\code{alpha}}: Dirichlet prior hyperparameters
#'     \item{\code{lambda}}: Ridge penalty coefficient (default 0.1)
#'   }
#' @param verbose Logical; if TRUE, print iteration details (default: FALSE)
#' @return An object of class \code{PMvMF} with components:
#'   \item{parameters}{List containing:
#'     \itemize{
#'       \item{\code{mu}}: Mean directions (d x G matrix with named columns 1:G)
#'       \item{\code{kappa}}: Concentration parameters (named vector of length G)
#'       \item{\code{theta}}: Component canonical parameters (d x G matrix with named columns 1:G), where
#'         \code{theta[,g] = kappa[g] * mu[,g]}
#'       \item{\code{alpha}}: Dirichlet prior hyperparameters used for fitting (vector of length G)
#'     }}
#'   \item{gamma}{Variational Dirichlet parameters (n x G matrix). The posterior
#'     distribution for observation \eqn{i} is \eqn{\text{Dir}(\gamma_i)}}
#'   \item{tau}{Expected membership weights matrix (n x G), where
#'     \code{tau[i,g] = gamma[i,g] / sum(gamma[i,])}}
#'   \item{theta_i}{Observation-level canonical parameters matrix (n x d),
#'     where each row is the weighted sum of component parameters}
#'   \item{elbo}{Final regularized ELBO (the quantity maximized by VEM),
#'     equal to \code{elbo_unpenalized - penalty}}
#'   \item{elbo_unpenalized}{Final unpenalized ELBO, i.e.
#'     \eqn{\sum_i [E_q[\log p(x_i|\tau_i)] - KL(q_i \| p(\tau_i|\alpha))]}.
#'     This is the quantity used for BIC computation.}
#'   \item{penalty}{Ridge penalty term \eqn{\lambda/2 \sum_g ||\theta_g||^2}}
#'   \item{bic}{Bayesian Information Criterion computed as \eqn{2 \mathcal{L}_{ELBO} - p \log n},
#'     where \eqn{\mathcal{L}_{ELBO}} is the \strong{unpenalized} ELBO. Higher is better,
#'     following the mclust sign convention.}
#'   \item{icl}{Integrated Completed Likelihood criterion (higher is better)}
#'   \item{control}{List of control parameters used}
#'   \item{n}{Number of observations}
#'   \item{d}{Number of dimensions}
#'   \item{G}{Number of components}
#'   \item{iterations}{Number of VEM iterations performed}
#'   \item{converged}{Logical indicating convergence}
#'   \item{elbo_trace}{Vector of regularized ELBO values at each iteration
#'     (the objective monitored for convergence)}
#' @importFrom utils modifyList
#' @importFrom stats runif optim
#' @export
#'
#' @references
#' Heller, K. A., Williamson, S., & Ghahramani, Z. (2008). Statistical models
#' for partial membership. In Proceedings of the 25th International Conference
#' on Machine Learning.
#'
#' Hornik, K., & Grün, B. (2014). movMF: An R package for fitting mixtures of
#' von Mises-Fisher distributions. Journal of Statistical Software, 58(10), 1-31.
#'
#' @examples
#' \dontrun{
#' # Generate data from 2 vMF components
#' library(movMF)
#' set.seed(123)
#' n <- 100
#' d <- 3
#' theta1 <- c(5, 0, 0)
#' theta2 <- c(0, 5, 0)
#' x1 <- rmovMF(n/2, theta1)
#' x2 <- rmovMF(n/2, theta2)
#' x <- rbind(x1, x2)
#'
#' # Fit partial membership model
#' fit <- PMvMF(x, G = 2)
#' summary(fit)
#' }
PMvMF <- function(x, G, control = control_PMvMF(), verbose = interactive()) {
  # Normalize data to ensure unit vectors
  x <- x / sqrt(rowSums(x^2))

  n <- nrow(x)
  d <- ncol(x)

  # Merge user-provided control parameters with defaults
  control <- modifyList(control_PMvMF(), control)

  # Extract control parameters
  nstart <- control$nstart
  vemiter <- control$vemiter
  maxiter <- control$maxiter
  reltol <- control$reltol
  kappa_method <- control$kappa_method
  gamma_maxiter <- control$gamma_maxiter
  gamma_reltol <- control$gamma_reltol
  delta_order <- control$delta_order
  lambda <- control$lambda

  # Set default alpha (Dirichlet prior hyperparameters) if not provided
  alpha <- control$alpha
  if (is.null(alpha)) {
    alpha <- rep(1, G) # Uniform prior on simplex
  }
  if (length(alpha) != G) {
    stop("Length of alpha must equal G")
  }

  # Get kappa solver
  solve_kappa_obj <- movMF:::get_solve_kappa(kappa_method)
  do_kappa <- solve_kappa_obj$do_kappa

  # Set up initialization method
  start_method <- control$start
  if (is.null(start_method)) {
    start_method <- "p"
  }

  # Warn if deterministic initialization is used with multiple starts
  if (is.character(start_method) && start_method == "S" && nstart > 1) {
    warning(
      'start = "S" is deterministic: all ',
      nstart,
      ' random starts will produce identical initializations. ',
      'Consider start = "p" or start = "s" for multiple starts, ',
      'or set nstart = 1.'
    )
  }

  # Order parameter for vMF
  nu <- d / 2 - 1

  # Run VEM with multiple random starts
  best_result <- NULL
  best_elbo <- -Inf

  # short VEM from multiple starts
  for (start_idx in seq_len(nstart)) {
    if (verbose) {
      cat(sprintf("\n=== vem random start %d/%d ===\n", start_idx, nstart))
    }

    # Initialize parameters
    init <- .initialize_params_vem(
      x = x,
      n = n,
      d = d,
      G = G,
      alpha = alpha,
      start = start_method,
      control = control
    )
    theta <- init$theta
    gamma <- init$gamma

    # VEM iterations
    elbo_old <- -Inf
    converged <- FALSE
    elbo_trace <- numeric(maxiter)

    for (iter in seq_len(vemiter)) {
      # E-step: Update variational parameters gamma_i for each observation
      gamma <- .e_step(
        x = x,
        theta = theta,
        gamma = gamma,
        alpha = alpha,
        nu = nu,
        delta_order = delta_order,
        control = control
      )

      # Compute expected membership weights: tau_bar_ig = gamma_ig / gamma_i0
      gamma_sum <- rowSums(gamma)
      tau_bar <- gamma / gamma_sum

      # M-step: Update component parameters theta using expected weights
      theta_result <- .m_step(
        x = x,
        tau_bar = tau_bar,
        n = n,
        d = d,
        do_kappa = do_kappa,
        lambda = lambda,
        delta_order = delta_order,
        gamma = gamma,
        verbose = verbose,
        theta_current = theta,
        # short em-EM runs only rank the starts: cheaper inner settings
        maxiter = 100L,
        reltol = 1e-6
      )

      # Check for degenerate components
      if (is.null(theta_result)) {
        if (verbose) {
          cat("Warning: Degenerate component detected\n")
        }
        break
      }

      mu <- theta_result$mu
      kappa <- theta_result$kappa
      theta <- mu * kappa

      # Track kappa for bounded-ness diagnostics
      kappa_trace_mat <- .kappa_monitor_R(
        kappa = kappa,
        kappa_trace = if (exists("kappa_trace_mat")) kappa_trace_mat else NULL,
        iter = iter,
        verbose = verbose
      )

      # Compute regularized ELBO (the VEM objective, tracked for convergence)
      elbo <- .compute_elbo(
        x = x,
        theta = theta,
        gamma = gamma,
        alpha = alpha,
        nu = nu,
        delta_order = delta_order,
        lambda = lambda
      )
      elbo_trace[iter] <- elbo

      if (verbose) {
        cat(sprintf("Iteration %d: ELBO = %.4f\n", iter, elbo))
      }
    }

    # Store result if it's the best so far
    if (!is.na(elbo) && elbo > best_elbo) {
      best_elbo <- elbo
      best_elbo_trace <- elbo_trace
      best_theta <- theta
      best_gamma <- gamma
      best_kappa_trace <- kappa_trace_mat
    }
    # Reset kappa trace for next start
    if (exists("kappa_trace_mat")) rm(kappa_trace_mat)
  }

  if (verbose) {
    cat(sprintf("\n=== VEM iterations ===\n"))
  }

  elbo_old <- best_elbo
  elbo_trace <- best_elbo_trace
  theta <- best_theta
  gamma <- best_gamma
  kappa_trace_mat <- best_kappa_trace
  converged <- FALSE

  # long VEM from best vem multiple starts
  for (iter in vemiter + seq_len(maxiter - vemiter)) {
    # E-step: Update variational parameters gamma_i for each observation
    gamma <- .e_step(
      x = x,
      theta = theta,
      gamma = gamma,
      alpha = alpha,
      nu = nu,
      delta_order = delta_order,
      control = control
    )

    # Compute expected membership weights: tau_bar_ig = gamma_ig / gamma_i0
    gamma_sum <- rowSums(gamma)
    tau_bar <- gamma / gamma_sum

    # M-step: Update component parameters theta using expected weights
    theta_result <- .m_step(
      x = x,
      tau_bar = tau_bar,
      n = n,
      d = d,
      do_kappa = do_kappa,
      lambda = lambda,
      delta_order = delta_order,
      gamma = gamma,
      verbose = verbose,
      theta_current = theta,
      maxiter = control$m_maxiter,
      reltol = control$m_reltol
    )

    # Check for degenerate components
    if (is.null(theta_result)) {
      if (verbose) {
        cat("Warning: Degenerate component detected\n")
      }
      break
    }

    mu <- theta_result$mu
    kappa <- theta_result$kappa
    theta <- mu * kappa

    # Track kappa for bounded-ness diagnostics
    kappa_trace_mat <- .kappa_monitor_R(
      kappa = kappa,
      kappa_trace = kappa_trace_mat,
      iter = iter,
      verbose = verbose
    )

    # Compute regularized ELBO (the VEM objective, tracked for convergence)
    elbo <- .compute_elbo(
      x = x,
      theta = theta,
      gamma = gamma,
      alpha = alpha,
      nu = nu,
      delta_order = delta_order,
      lambda = lambda
    )
    elbo_trace[iter] <- elbo

    # [patch] Check convergence: signed relative change of the regularized
    # ELBO (a decrease is reported, never taken as convergence) AND a small
    # maximal change in the expected memberships tau_bar.
    rel_change <- (elbo - elbo_old) / (1 + abs(elbo))
    if (rel_change < -1e-10) {
      warning(sprintf("Regularized ELBO decreased at iteration %d (%.4g)", iter, elbo - elbo_old))
    }
    max_dtau <- if (exists("tau_bar_old", inherits = FALSE)) max(abs(tau_bar - tau_bar_old)) else Inf
    tau_bar_old <- tau_bar

    if (rel_change >= 0 && rel_change < reltol && max_dtau < control$tau_tol) {
      converged <- TRUE
      if (verbose) {
        cat(sprintf("Converged at iteration %d: ELBO = %.4f\n", iter, elbo))
      }
      break
    }

    if (verbose) {
      cat(sprintf("Iteration %d: ELBO = %.4f\n", iter, elbo))
    }

    elbo_old <- elbo
  }

  # Trim elbo_trace to actual number of iterations
  elbo_trace <- elbo_trace[seq_len(iter)]

  # Store results
  if (!is.na(elbo)) {
    best_elbo <- elbo

    # Transpose mu to be d x G (following mclust convention)
    mu_transposed <- t(mu)
    theta_transposed <- t(theta)

    # Add names to components
    component_names <- seq_len(G)
    colnames(mu_transposed) <- component_names
    colnames(theta_transposed) <- component_names
    names(kappa) <- component_names
    colnames(gamma) <- component_names

    # Compute expected membership weights
    gamma_sum <- rowSums(gamma)
    tau <- gamma / gamma_sum
    colnames(tau) <- component_names

    # Compute observation-level canonical parameters theta_i
    # theta_i = sum_g tau_bar_ig * theta_g (n x d matrix)
    theta_i <- tau %*% theta

    # Compute BIC and ICL
    # Number of parameters: G * d (canonical parameters for components)
    npar <- G * d

    # BIC uses the unpenalized ELBO as a principled substitute for the
    # intractable marginal log-likelihood. Rationale:
    # (1) The ELBO is a lower bound on log p(X|Theta) that converges to
    #     the marginal log-likelihood.
    # (2) The expected log-likelihood E_q[log p(x|tau)] (without KL)
    #     systematically overestimates the marginal log-likelihood.
    # (3) The ridge penalty (lambda/2 * sum ||theta_g||^2) is excluded
    #     from the BIC likelihood term to avoid double-penalization:
    #     BIC already penalizes complexity via -npar*log(n), while the
    #     ridge penalty is a prior on Theta that regularizes estimation
    #     but should not appear in the model selection criterion.
    # Compute unpenalized ELBO = E_q[log p(x|tau)] - KL(q||prior)
    elbo_unpenalized <- compute_elbo_cpp(
      x = x,
      theta = theta,
      gamma = gamma,
      alpha = alpha,
      nu = nu,
      delta_order = as.integer(delta_order),
      lambda = 0 # no penalty for BIC
    )

    # Compute penalty term: (lambda/2) * sum_g ||theta_g||^2
    penalty <- 0.5 * lambda * sum(kappa^2)

    # Verify ELBO decomposition: elbo == elbo_unpenalized - penalty
    if (abs(elbo - (elbo_unpenalized - penalty)) > 1e-6) {
      warning(
        "ELBO decomposition check failed: ",
        "elbo (",
        elbo,
        ") != elbo_unpenalized (",
        elbo_unpenalized,
        ") - penalty (",
        penalty,
        ")"
      )
    }

    # BIC = 2 * loglik - npar * log(n) (higher is better, following mclust convention)
    bic <- 2 * elbo_unpenalized - npar * log(n)

    # ICL adapted for the partial membership setting.
    # In standard mixture models (mclust; Biernacki et al. 2000), the
    # ICL uses a MAP-based entropy: sum_i log(z[i, argmax_g z[i,g]]).
    # This is appropriate when the generative model assumes hard cluster
    # assignment and z_ig reflects uncertainty about which single cluster
    # observation i belongs to.
    #
    # In the partial membership model, tau_i ~ Dir(alpha) is genuinely
    # soft: each observation has fractional membership across components.
    # There is no single "true" cluster. The soft (Shannon) entropy
    # sum_i sum_g tau_ig * log(tau_ig) is the natural analogue, measuring
    # how diffuse the estimated memberships are. It penalizes models with
    # poor discrimination between components and reduces to the MAP-based
    # version when memberships concentrate on a single component.
    entropy <- sum(tau * log(tau + 1e-300), na.rm = TRUE)
    icl <- bic + 2 * entropy

    best_result <- list(
      parameters = list(
        mu = mu_transposed,
        kappa = kappa,
        theta = theta_transposed,
        alpha = alpha
      ),
      gamma = gamma,
      tau = tau,
      theta_i = theta_i,
      elbo = elbo,
      elbo_unpenalized = elbo_unpenalized,
      penalty = penalty,
      bic = bic,
      icl = icl,
      control = control,
      n = n,
      d = d,
      G = G,
      iterations = iter,
      converged = converged,
      elbo_trace = elbo_trace,
      kappa_trace = kappa_trace_mat
    )
  }

  class(best_result) <- "PMvMF"
  return(best_result)
}
