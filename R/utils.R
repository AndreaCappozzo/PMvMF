#' Convert canonical parameters to mean direction and concentration
#'
#' @param theta Canonical parameter vector (theta = kappa * mu)
#' @return List containing:
#'   \item{mu}{Mean direction (unit vector)}
#'   \item{kappa}{Concentration parameter}
#' @export
canonical_to_mean <- function(theta) {
  kappa <- sqrt(sum(theta^2))
  mu <- if (kappa == 0) theta else theta / kappa
  return(list(mu = mu, kappa = kappa))
}

#' Compute MLE update for mu (mean direction)
#'
#' @param x Data matrix (n x d) where each row is a unit vector on the hypersphere
#' @return Normalized mean direction (unit vector)
#' @importFrom stats qbeta sd
#' @export
mu_update <- function(x) {
  # Compute the sample mean direction
  mean_direction <- colSums(x)

  # Normalize to unit length
  norm_val <- norm(mean_direction, type = "2")

  # Handle edge case where norm is zero
  mu <- if (norm_val > 0) {
    mean_direction / norm_val
  } else {
    mean_direction
  }

  return(mu)
}

#' Compute MLE update for kappa (concentration parameter)
#'
#' @param x Data matrix (n x d) where each row is a unit vector on the hypersphere
#' @param method Method for computing kappa (default: "Newton_Fourier")
#' @return Concentration parameter kappa
#' @export
kappa_update <- function(x, method = "Newton_Fourier") {
  n <- nrow(x)
  d <- ncol(x)

  # Compute the norm of the mean direction
  mean_direction <- colSums(x)
  R_bar <- norm(mean_direction, type = "2") / n

  # Get the solve_kappa function from movMF
  solve_kappa <- movMF:::get_solve_kappa(method)

  # Compute kappa using the specified method
  kappa <- solve_kappa$do_kappa(
    norms = R_bar * n,
    w = n,
    d = d,
    nu = 0
  )

  return(kappa)
}

#' Control Parameters for Partial Membership von Mises-Fisher Models
#'
#' @description
#' Auxiliary function for controlling the Variational EM algorithm used in
#' fitting partial membership von Mises-Fisher distributions. This function
#' specifies convergence criteria, initialization strategy, Dirichlet prior
#' hyperparameters, and the method for computing concentration parameters.
#'
#' @param maxiter Integer. Maximum number of VEM iterations. Default is 100.
#' @param reltol Numeric. Relative tolerance for ELBO convergence. The algorithm
#'   stops when the relative change in the ELBO is smaller than \code{reltol}.
#'   Default is \code{sqrt(.Machine$double.eps)}.
#' @param kappa_method Character. Method for computing the concentration parameter
#'   kappa. Default is \code{"Newton_Fourier"}. See \code{\link[movMF]{movMF}}
#'   for available methods.
#' @param nstart Integer. Number of random starts for the algorithm. The best
#'   solution (highest ELBO) across all starts is returned. Default is 10.
#' @param start Character or matrix. Initialization method for the algorithm:
#'   \describe{
#'     \item{\code{"p"}}{Partition-based initialization (default)}
#'     \item{\code{"s"} or \code{"S"}}{Seeds-based initialization}
#'     \item{\code{"i"}}{Random class IDs initialization}
#'     \item{matrix}{User-provided matrix of initial membership weights}
#'     \item{vector}{User-provided vector of initial class IDs}
#'   }
#' @param alpha Numeric vector of length G. Dirichlet prior hyperparameters for
#'   the latent membership vectors. If \code{NULL} (default), uses \code{rep(1, G)}
#'   which corresponds to a uniform prior on the simplex. Values > 1 encourage
#'   more diffuse memberships, values < 1 encourage sparser memberships.
#' @param lambda Numeric. Ridge penalty coefficient for regularization of
#'   component parameters. The penalty is \eqn{\lambda/2 \sum_g ||\theta_g||^2},
#'   which prevents unbounded growth of concentration parameters kappa. Default
#'   is 0.1. Set to 0 for no regularization (not recommended). Typical values
#'   range from 0.05 to 0.5. See the sensitivity analysis in the package
#'   examples for guidance on choosing lambda.
#' @param gamma_maxiter Integer. Maximum number of iterations for the E-step
#'   optimization (per observation). Default is 100.
#' @param gamma_reltol Numeric. Relative tolerance for convergence of the E-step
#'   optimization. Default is 1e-6.
#' @param delta_order Integer. Order of the delta-method approximation for the
#'   expected log-normalizing constant. Use 1 for first-order (plug-in) or 2 for

#'   second-order (with Hessian correction). Default is 1.
#'
#' @return A list with components corresponding to the control parameters.
#'
#' @details
#' The Variational EM algorithm approximates the posterior distribution over
#' membership weights \eqn{p(\tau_i | x_i, \Theta)} using a variational Dirichlet
#' distribution \eqn{q_i(\tau_i) = \text{Dir}(\gamma_i)}. The algorithm alternates
#' between:
#' \describe{
#'   \item{E-step}{Update the variational parameters \eqn{\gamma_i} for each observation}
#'   \item{M-step}{Update the component parameters \eqn{\Theta = \{\theta_g\}} using
#'     the expected membership weights \eqn{\bar{\tau}_{ig} = \gamma_{ig} / \sum_k \gamma_{ik}}}
#' }
#'
#' The \code{delta_order} parameter controls how the intractable expectation
#' \eqn{E_q[\log H(||\theta(\tau)||)]} is approximated:
#' \describe{
#'   \item{delta_order = 1}{Uses the plug-in approximation \eqn{\log H(||\bar{\theta}||)},
#'     which underestimates the true expectation due to Jensen's inequality}
#'   \item{delta_order = 2}{Adds a second-order correction based on the Hessian of
#'     the log-normalizer and the Dirichlet covariance, providing a more accurate
#'     approximation when posterior uncertainty is substantial}
#' }
#'
#' The \code{lambda} parameter controls regularization strength. Without
#' regularization (\code{lambda = 0}), the model may converge to degenerate
#' solutions with extremely large kappa values due to the unbounded nature of
#' the vMF likelihood. The ridge penalty on \eqn{||\theta_g||^2} prevents this
#' by penalizing large concentration parameters.
#'
#' @seealso \code{\link{pm_movMF}}
#'
#' @export
#'
#' @examples
#' # Default control parameters
#' control_PMmovMF()
#'
#' # Custom parameters for faster testing
#' control_PMmovMF(maxiter = 50, nstart = 5)
#'
#' # Tighter convergence tolerance with more iterations
#' control_PMmovMF(maxiter = 200, reltol = 1e-10)
#'
#' # Using seeds-based initialization
#' control_PMmovMF(start = "s")
#'
#' # Uniform Dirichlet prior (default)
#' control_PMmovMF(alpha = rep(1, 3))  # for G=3 components
#'
#' # Sparse membership prior (encourages assignments to few components)
#' control_PMmovMF(alpha = rep(0.5, 3))
#'
#' # Stronger ridge regularization (for problematic convergence)
#' control_PMmovMF(lambda = 0.1)
#'
#' # Weaker regularization (for well-separated components)
#' control_PMmovMF(lambda = 0.001)
#'
#' # Second-order delta-method approximation
#' control_PMmovMF(delta_order = 2)
control_PMmovMF <- function(
  maxiter = 100L,
  reltol = sqrt(.Machine$double.eps),
  kappa_method = "Newton_Fourier",
  nstart = 10L,
  start = "p",
  alpha = NULL,
  lambda = 0.1,
  gamma_maxiter = 100L,
  gamma_reltol = 1e-6,
  delta_order = 1L
) {
  # Validate delta_order

  if (!(delta_order %in% c(1L, 2L))) {
    stop("delta_order must be 1 or 2")
  }
  if (delta_order == 2L) {
    warning(
      "delta_order = 2 is currently disabled due to gradient bug. Using delta_order = 1."
    )
    delta_order <- 1L
  }

  # Validate lambda
  if (lambda < 0) {
    stop("lambda must be non-negative")
  }
  if (lambda == 0) {
    warning(
      "lambda = 0 disables regularization. ",
      "This may lead to degenerate solutions with unbounded kappa values."
    )
  }

  list(
    maxiter = maxiter,
    reltol = reltol,
    kappa_method = kappa_method,
    nstart = nstart,
    start = start,
    alpha = alpha,
    lambda = lambda,
    gamma_maxiter = gamma_maxiter,
    gamma_reltol = gamma_reltol,
    delta_order = delta_order
  )
}
