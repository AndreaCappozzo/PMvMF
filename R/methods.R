#' Map observations to components based on posterior probabilities
#'
#' @param z Posterior probability matrix (n x G)
#' @return Vector of component assignments (1:G)
#' @keywords internal
map_classification <- function(z) {
  classification <- apply(z, 1, which.max)
  return(classification)
}

#' Predict method for pm_movMF objects
#'
#' @description
#' Computes membership weights for new observations using the fitted
#' partial membership vMF model. For new data, the variational Dirichlet
#' parameters are optimized to maximize the ELBO.
#'
#' @param object A pm_movMF object returned by pm_movMF
#' @param newdata Optional new data matrix (n x d). If missing, uses training data
#' @param ... Additional arguments (currently unused)
#' @return List with components:
#'   \item{gamma}{Variational Dirichlet parameters (n x G matrix)}
#'   \item{tau}{Expected membership weights matrix (n x G), where
#'     \code{tau[i,g] = gamma[i,g] / sum(gamma[i,])}}
#'   \item{theta_i}{Observation-level canonical parameters matrix (n x d)}
#' @export
predict.pm_movMF <- function(object, newdata, ...) {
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
    alpha <- object$parameters$alpha
    d <- object$d
    G <- object$G
    n_new <- nrow(newdata)
    nu <- d / 2 - 1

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

#' Print method for pm_movMF objects
#'
#' @param x A pm_movMF object
#' @param ... Additional arguments passed to print
#' @export
print.pm_movMF <- function(x, ...) {
  txt <- paste0("'pm_movMF' partial membership model object: ")

  txt <- paste0(
    txt,
    x$G,
    "-component partial membership von Mises-Fisher model"
  )

  cat(txt, "\n")

  cat("Estimation method: Variational EM\n")

  # Print Dirichlet prior info
  if (!is.null(x$parameters$alpha)) {
    cat(sprintf(
      "Dirichlet prior (alpha): %s\n",
      paste(round(x$parameters$alpha, 2), collapse = ", ")
    ))
  }

  cat(sprintf("Delta-method order: %d\n", x$control$delta_order))

  cat("\nAvailable components:\n")
  print(names(x))

  invisible(x)
}

#' Summary method for pm_movMF objects
#'
#' @param object A pm_movMF object
#' @param ... Additional arguments (currently unused)
#' @export
summary.pm_movMF <- function(object, ...) {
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
    bic = object$bic,
    icl = object$icl,
    alpha = object$parameters$alpha,
    mu = object$parameters$mu,
    kappa = object$parameters$kappa,
    classification = classification,
    uncertainty = uncertainty,
    posterior_variance = posterior_variance,
    converged = object$converged,
    iterations = object$iterations,
    delta_order = object$control$delta_order
  )

  class(result) <- "summary.pm_movMF"

  return(result)
}

#' Print method for summary.pm_movMF objects
#'
#' @param x A summary.pm_movMF object
#' @param digits Number of digits to print
#' @param ... Additional arguments passed to print
#' @export
print.summary.pm_movMF <- function(x, digits = getOption("digits"), ...) {
  cat(paste(rep("-", 70), collapse = ""), "\n")
  cat("Partial Membership von Mises-Fisher Model (Variational EM)")
  cat("\n")
  cat(paste(rep("-", 70), collapse = ""), "\n\n")

  cat(sprintf("Number of observations: %d\n", x$n))
  cat(sprintf("Dimension: %d\n", x$d))
  cat(sprintf("Number of components: %d", x$G))
  cat("\n")

  cat(sprintf("Delta-method order: %d\n", x$delta_order))
  cat(sprintf("ELBO: %.4f\n", x$elbo))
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

#' Extract log-likelihood from pm_movMF objects
#'
#' @description
#' Returns the ELBO (Evidence Lower Bound) from a fitted pm_movMF model.
#' For variational inference, the ELBO is a lower bound on the marginal
#' log-likelihood.
#'
#' @param object A pm_movMF object
#' @param ... Additional arguments (currently unused)
#' @return The ELBO value with degrees of freedom attribute
#' @export
logLik.pm_movMF <- function(object, ...) {
  val <- object$elbo
  attr(val, "df") <- object$G * object$d
  attr(val, "nobs") <- object$n
  class(val) <- "logLik"
  return(val)
}

#' Compute posterior summary statistics for membership weights
#'
#' @description
#' Computes summary statistics for the posterior Dirichlet distributions
#' of membership weights, including means, modes (if defined), and
#' credible intervals.
#'
#' @param object A pm_movMF object
#' @param prob Probability level for credible intervals (default: 0.95)
#' @return List with:
#'   \item{mean}{Matrix of posterior means (n x G)}
#'   \item{mode}{Matrix of posterior modes (n x G), NA if alpha < 1}
#'   \item{lower}{Matrix of lower credible bounds (n x G)}
#'   \item{upper}{Matrix of upper credible bounds (n x G)}
#' @export
posterior_summary <- function(object, prob = 0.95) {
  if (!inherits(object, "pm_movMF")) {
    stop("object must be of class 'pm_movMF'")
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
