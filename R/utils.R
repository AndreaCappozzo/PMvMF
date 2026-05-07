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
#'   Default is \code{1e-05}.
#' @param kappa_method Character. Method for computing the concentration
#'   parameter kappa. Default is \code{"Newton_Fourier"}. See \code{\link[movMF]{movMF}}
#'   for available methods.
#' @param nstart Integer. Number of random starts for the algorithm. The best
#'   solution (highest ELBO) across all starts is returned. Default is 10.
#' @param start Character or matrix. Initialization method for the algorithm:
#'   \describe{
#'     \item{\code{"p"}}{Random partition-based initialization (default). Selects
#'       \code{G} random observations as prototypes. Stochastic — benefits from
#'       multiple random starts (\code{nstart > 1}).}
#'     \item{\code{"s"}}{Seeds-based initialization via maxmin-distance greedy
#'       algorithm from a random starting point. Stochastic — benefits from
#'       multiple random starts.}
#'     \item{\code{"S"}}{Seeds-based initialization via maxmin-distance greedy
#'       algorithm from the data centroid. \strong{Deterministic} —
#'       \code{nstart > 1} produces identical initializations (a warning is
#'       issued). Use with \code{nstart = 1} or prefer \code{"p"}/\code{"s"}.}
#'     \item{\code{"i"}}{Random class IDs initialization. Stochastic.}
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
  nstart = 10,
  vem_maxiter = 10,
  maxiter = 1000,
  reltol = 1e-05,
  start = "p",
  alpha = NULL,
  lambda = 0.1,
  gamma_maxiter = 100,
  gamma_reltol = 1e-6,
  delta_order = 1,
  kappa_method = "Newton_Fourier"
) {

  nstart <- as.numeric(nstart)
  vem_maxiter <- as.numeric(vem_maxiter)
  maxiter <- as.numeric(maxiter)
  vem_maxiter <- min(as.numeric(vem_maxiter), maxiter-1)
  reltol <- as.numeric(reltol)

  # Validate delta_order
  if (delta_order %notin% c(1, 2)) {
    stop("delta_order must be 1 or 2")
  }
  if (delta_order == 2) {
    warning(
      "delta_order = 2 is currently disabled due to gradient bug. Using delta_order = 1."
    )
    delta_order <- 1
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
    nstart = nstart,
    vem_maxiter = vem_maxiter,
    maxiter = maxiter,
    reltol = reltol,
    start = start,
    alpha = alpha,
    lambda = lambda,
    gamma_maxiter = gamma_maxiter,
    gamma_reltol = gamma_reltol,
    delta_order = delta_order,
    kappa_method = kappa_method
  )
}
