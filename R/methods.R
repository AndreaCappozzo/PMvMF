#' Predict method for PMvMF objects
#'
#' @description
#' Computes membership weights for new observations using the fitted
#' partial membership vMF model. For new data, the variational Dirichlet
#' parameters are optimized to maximize the ELBO.
#'
#' @param object A PMvMF or pm_movMF object
#' @param newdata Optional new data matrix (n x d). If missing, uses training data
#' @param ... Additional arguments (currently unused)
#' @return List with components:
#'   \item{gamma}{Variational Dirichlet parameters (n x G matrix)}
#'   \item{tau}{Expected membership weights matrix (n x G), where
#'     \code{tau[i,g] = gamma[i,g] / sum(gamma[i,])}}
#'   \item{theta_i}{Observation-level canonical parameters matrix (n x d)}
#' @export
predict.PMvMF <- function(object, newdata, ...) {
  if (missing(newdata)) {
    # Use the stored values from fitting
    gamma <- object$gamma
    tau <- object$tau
    theta_i <- object$theta_i
  } else {
    # Normalize newdata to unit vectors
    newdata <- newdata / sqrt(rowSums(newdata^2))

    # Extract parameters
    mu_internal <- t(object$parameters$mu)
    theta <- mu_internal * object$parameters$kappa
    d <- object$d
    G <- object$G
    n_new <- nrow(newdata)
    nu <- d / 2 - 1

    # Retrieve Dirichlet prior hyperparameters
    alpha <- object$parameters$alpha
    if (is.null(alpha)) {
      # Fallback: check control or use uniform prior
      alpha <- object$control$alpha
      if (is.null(alpha)) alpha <- rep(1, G)
    }

    # Initialize gamma from the prior
    gamma <- matrix(
      rep(alpha, each = n_new),
      nrow = n_new,
      ncol = G
    )

    # Optimize gamma for new data using E-step
    gamma <- e_step_all_cpp(
      x = newdata,
      theta = theta,
      gamma_init = gamma,
      alpha = alpha,
      nu = nu,
      delta_order = as.integer(object$control$delta_order),
      maxiter = object$control$gamma_maxiter,
      reltol = object$control$gamma_reltol
    )

    # Compute expected membership weights
    gamma_sum <- rowSums(gamma)
    tau <- gamma / gamma_sum

    # Compute observation-level canonical parameters theta_i
    theta_i <- tau %*% theta
  }

  # Set column names for matrices
  colnames(gamma) <- seq_len(object$G)
  colnames(tau) <- seq_len(object$G)

  return(list(gamma = gamma, tau = tau, theta_i = theta_i))
}

#' @rdname predict.PMvMF
#' @export
predict.pm_movMF <- function(object, newdata, ...) {
  predict.PMvMF(object, newdata, ...)
}

#' Print method for PMvMF objects
#'
#' @param x A PMvMF or pm_movMF object
#' @param ... Additional arguments passed to print
#' @export
print.PMvMF <- function(x, ...) {
  txt <- paste0(
    x$G,
    "-component partial membership von Mises-Fisher model"
  )

  cat(txt, "\n")

  cat("Estimation method: Variational EM\n")

  # Print Dirichlet prior info
  alpha <- x$parameters$alpha
  if (!is.null(alpha)) {
    cat(sprintf(
      "Dirichlet prior (alpha): %s\n",
      paste(round(alpha, 2), collapse = ", ")
    ))
  }

  cat(sprintf("Delta-method order: %d\n", x$control$delta_order))

  cat("\nAvailable components:\n")
  print(names(x))

  invisible(x)
}

#' @rdname print.PMvMF
#' @export
print.pm_movMF <- function(x, ...) {
  print.PMvMF(x, ...)
}

#' Summary method for PMvMF objects
#'
#' @param object A PMvMF or pm_movMF object
#' @param ... Additional arguments (currently unused)
#' @export
summary.PMvMF <- function(object, ...) {
  # Compute MAP classification from expected tau
  classification <- apply(object$tau, 1, which.max)

  # Compute uncertainty from tau (expected membership weights)
  tau <- object$tau
  uncertainty <- 1 - apply(tau, 1, max)

  # Compute posterior uncertainty from gamma
  # Variance of tau_g under Dirichlet(gamma) is:
  # Var(tau_g) = gamma_g * (gamma_0 - gamma_g) / (gamma_0^2 * (gamma_0 + 1))
  gamma <- object$gamma
  gamma_sum <- rowSums(gamma)
  posterior_variance <- sweep(gamma, 1, gamma_sum, "/") *
    (1 - sweep(gamma, 1, gamma_sum, "/")) /
    (gamma_sum + 1)

  result <- list(
    n = object$n,
    d = object$d,
    G = object$G,
    elbo = object$elbo,
    elbo_unpenalized = object$elbo_unpenalized,
    penalty = object$penalty,
    bic = object$bic,
    icl = object$icl,
    alpha = object$parameters$alpha,
    lambda = object$control$lambda,
    mu = object$parameters$mu,
    kappa = object$parameters$kappa,
    classification = classification,
    uncertainty = uncertainty,
    posterior_variance = posterior_variance,
    converged = object$converged,
    iterations = object$iterations,
    delta_order = object$control$delta_order
  )

  class(result) <- "summary.PMvMF"

  return(result)
}

#' @rdname summary.PMvMF
#' @export
summary.pm_movMF <- function(object, ...) {
  summary.PMvMF(object, ...)
}

#' Print method for summary.PMvMF objects
#'
#' @param x A summary.PMvMF object
#' @param digits Number of digits to print
#' @param ... Additional arguments passed to print
#' @export
print.summary.PMvMF <- function(x, digits = getOption("digits"), ...) {
  cat(paste(rep("-", 70), collapse = ""), "\n")
  cat("Partial Membership von Mises-Fisher Model (Variational EM)")
  cat("\n")
  cat(paste(rep("-", 70), collapse = ""), "\n\n")

  cat(sprintf("Number of observations: %d\n", x$n))
  cat(sprintf("Dimension: %d\n", x$d))
  cat(sprintf("Number of components: %d", x$G))
  cat("\n")

  cat(sprintf("Delta-method order: %d\n", x$delta_order))
  cat(sprintf(
    "Ridge penalty (lambda): %s\n",
    if (!is.null(x$lambda)) format(x$lambda) else "N/A"
  ))
  cat(sprintf("ELBO (regularized):  %.4f\n", x$elbo))
  cat(sprintf("  ELBO (unpenalized): %.4f\n", x$elbo_unpenalized))
  cat(sprintf("  Penalty:            %.4f\n", x$penalty))
  cat(sprintf("BIC: %.4f\n", x$bic))
  cat(sprintf("ICL: %.4f\n", x$icl))
  cat(sprintf("Converged: %s (iterations: %d)\n\n", x$converged, x$iterations))

  cat("Dirichlet prior parameters (alpha):\n")
  print(round(x$alpha, digits = digits))
  cat("\n")

  if (x$G > 0) {
    cat("Concentration parameters (kappa):\n")
    print(round(x$kappa, digits = digits))
    cat("\n")
  }

  cat("Classification table (based on max expected tau):\n")
  print(table(x$classification))
  cat("\n")

  cat("Mean posterior uncertainty (1 - max tau):\n")
  cat(sprintf("  %.4f (sd = %.4f)\n", mean(x$uncertainty), sd(x$uncertainty)))
  cat("\n")

  invisible(x)
}

#' @rdname print.summary.PMvMF
#' @export
print.summary.pm_movMF <- function(x, ...) {
  print.summary.PMvMF(x, ...)
}

#' Extract log-likelihood from PMvMF objects
#'
#' @description
#' Returns the ELBO (Evidence Lower Bound) from a fitted PMvMF model.
#' For variational inference, the ELBO is a lower bound on the marginal
#' log-likelihood.
#'
#' @param object A PMvMF or pm_movMF object
#' @param ... Additional arguments (currently unused)
#' @return The ELBO value with degrees of freedom attribute
#' @export
logLik.PMvMF <- function(object, ...) {
  val <- object$elbo
  attr(val, "df") <- object$G * object$d
  attr(val, "nobs") <- object$n
  class(val) <- "logLik"
  return(val)
}

#' @rdname logLik.PMvMF
#' @export
logLik.pm_movMF <- function(object, ...) {
  logLik.PMvMF(object, ...)
}

#' Compute posterior summary statistics for membership weights
#'
#' @description
#' Computes summary statistics for the posterior Dirichlet distributions
#' of membership weights, including means, modes (if defined), and
#' credible intervals.
#'
#' @param object A PMvMF or pm_movMF object
#' @param prob Probability level for credible intervals (default: 0.95)
#' @return List with:
#'   \item{mean}{Matrix of posterior means (n x G)}
#'   \item{mode}{Matrix of posterior modes (n x G), NA if alpha < 1}
#'   \item{lower}{Matrix of lower credible bounds (n x G)}
#'   \item{upper}{Matrix of upper credible bounds (n x G)}
#' @importFrom stats qbeta sd
#' @export
posterior_summary <- function(object, prob = 0.95) {
  if (!inherits(object, "PMvMF") && !inherits(object, "pm_movMF")) {
    stop("object must be of class 'PMvMF' or 'pm_movMF'")
  }

  gamma <- object$gamma
  n <- nrow(gamma)
  G <- ncol(gamma)
  gamma_sum <- rowSums(gamma)

  # Posterior mean: gamma_g / gamma_0
  post_mean <- gamma / gamma_sum

  # Posterior mode: (gamma_g - 1) / (gamma_0 - G) if all gamma_g > 1
  post_mode <- matrix(NA, n, G)
  valid_mode <- apply(gamma, 1, function(g) all(g > 1))
  if (any(valid_mode)) {
    post_mode[valid_mode, ] <- (gamma[valid_mode, , drop = FALSE] - 1) /
      (gamma_sum[valid_mode] - G)
  }

  # Credible intervals using Beta marginals
  # tau_g | gamma ~ Beta(gamma_g, gamma_0 - gamma_g) marginally
  alpha_level <- (1 - prob) / 2
  lower <- upper <- matrix(0, n, G)

  for (g in seq_len(G)) {
    shape1 <- gamma[, g]
    shape2 <- gamma_sum - gamma[, g]
    lower[, g] <- qbeta(alpha_level, shape1, shape2)
    upper[, g] <- qbeta(1 - alpha_level, shape1, shape2)
  }

  colnames(post_mean) <- colnames(post_mode) <- seq_len(G)
  colnames(lower) <- colnames(upper) <- seq_len(G)

  return(list(
    mean = post_mean,
    mode = post_mode,
    lower = lower,
    upper = upper
  ))
}
