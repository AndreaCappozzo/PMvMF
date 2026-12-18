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
#'   stops when the relative increase of the regularized ELBO,
#'   \eqn{(L^{(t)} - L^{(t-1)}) / (1 + |L^{(t)}|)}, is non-negative and below \code{reltol}
#'   \emph{and} the largest change in the expected memberships is below
#'   \code{tau_tol}. A decrease of the ELBO triggers a warning and is never
#'   taken as convergence. Default is \code{1e-05}.
#' @param kappa_method Character. Method for computing the concentration
#'   parameter kappa. Default is \code{"Newton_Fourier"}. See \code{\link[movMF]{movMF}}
#'   for available methods.
#' @param nstart Integer. Number of random starts for the algorithm. The best
#'   solution (highest ELBO) across all starts is returned. Default is 10.
#' @param vemiter Integer. Number of short "emEM" iterations run from each
#'   random start; the best start (by ELBO) then continues up to \code{maxiter}
#'   full iterations. Default is 10.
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

#'   second-order (with Hessian correction). Default is 2.
#' @param m_maxiter Integer. Maximum number of BFGS iterations in each M-step
#'   of the long VEM run. Default is 500. (The short em-EM runs from the
#'   \code{nstart} random starts use 100.)
#' @param m_reltol Numeric. Relative gradient tolerance of the M-step BFGS in
#'   the long VEM run (the M-step stops when the gradient norm is below
#'   \code{m_reltol * max(1, |objective|)}). Default is \code{1e-8}; looser
#'   values let the M-step stall near convergence. (The short em-EM runs use
#'   \code{1e-6}.)
#' @param tau_tol Numeric. Tolerance on \eqn{\max_{i,g} |\Delta \bar{\tau}_{ig}|}
#'   between consecutive VEM iterations, used together with \code{reltol} in
#'   the convergence check. Default is \code{1e-4}.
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
#' control_PMvMF()
#'
#' # Custom parameters for faster testing
#' control_PMvMF(maxiter = 50, nstart = 5)
#'
#' # Tighter convergence tolerance with more iterations
#' control_PMvMF(maxiter = 200, reltol = 1e-10)
#'
#' # Using seeds-based initialization
#' control_PMvMF(start = "s")
#'
#' # Uniform Dirichlet prior (default)
#' control_PMvMF(alpha = rep(1, 3))  # for G=3 components
#'
#' # Sparse membership prior (encourages assignments to few components)
#' control_PMvMF(alpha = rep(0.5, 3))
#'
#' # Stronger ridge regularization (for problematic convergence)
#' control_PMvMF(lambda = 0.1)
#'
#' # Weaker regularization (for well-separated components)
#' control_PMvMF(lambda = 0.001)
#'
#' # Second-order delta-method approximation
#' control_PMvMF(delta_order = 2)
control_PMvMF <- function(
  nstart = 10,
  vemiter = 10,
  maxiter = 1000,
  reltol = 1e-05,
  start = "p",
  alpha = NULL,
  lambda = 0.1,
  gamma_maxiter = 100,
  gamma_reltol = 1e-6,
  delta_order = 2,
  kappa_method = "Newton_Fourier",
  m_maxiter = 500,
  m_reltol = 1e-8,
  tau_tol = 1e-4
) {
  nstart <- as.numeric(nstart)
  vemiter <- as.numeric(vemiter)
  maxiter <- as.numeric(maxiter)
  vemiter <- min(as.numeric(vemiter), maxiter - 1)
  reltol <- as.numeric(reltol)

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
    vemiter = vemiter,
    maxiter = maxiter,
    reltol = reltol,
    start = start,
    alpha = alpha,
    lambda = lambda,
    gamma_maxiter = gamma_maxiter,
    gamma_reltol = gamma_reltol,
    delta_order = delta_order,
    kappa_method = kappa_method,
    m_maxiter = m_maxiter,
    m_reltol = m_reltol,
    tau_tol = tau_tol
  )
}
