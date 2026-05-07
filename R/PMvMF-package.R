#' PMvMF: Partial Membership von Mises-Fisher Models via Variational EM
#'
#' @description
#' Fits partial membership von Mises-Fisher (vMF) models for directional data
#' on the unit hypersphere using Variational Expectation-Maximization. Unlike
#' standard mixture models with hard assignments, partial membership models
#' allow each observation to have membership weights across all components,
#' representing mixed characteristics.
#'
#' @section Main Functions:
#' \describe{
#'   \item{\code{\link{PMvMF}}}{Fit a partial membership vMF model using vemVEM algorithm}
#'   \item{\code{\link{pm_movMF}}}{Fit a partial membership vMF model using VEM with random restarts}
#'   \item{\code{\link{control_PMmovMF}}}{Set control parameters for the VEM algorithm}
#' }
#'
#' @section Model Description:
#' The partial membership vMF model assumes each observation \eqn{x_i} on the
#' unit sphere is generated as:
#' \enumerate{
#'   \item Draw membership weights \eqn{\tau_i \sim \text{Dirichlet}(\alpha)}
#'   \item Compute blended parameter \eqn{\theta_i = \sum_g \tau_{ig} \theta_g}
#'   \item Generate \eqn{x_i \sim \text{vMF}(\theta_i)}
#' }
#'
#' The algorithm approximates the posterior \eqn{p(\tau_i | x_i, \Theta)} using
#' a variational Dirichlet distribution and maximizes the Evidence Lower Bound
#' (ELBO).
#'
#' @section References:
#' Heller, K. A., Williamson, S., & Ghahramani, Z. (2008). Statistical models
#' for partial membership. In Proceedings of ICML.
#'
#' Hornik, K., & Grün, B. (2014). movMF: An R package for fitting mixtures of
#' von Mises-Fisher distributions. Journal of Statistical Software.
#'
#' @keywords internal
"_PACKAGE"

## useDynLib registration for Rcpp
#' @useDynLib PMvMF, .registration = TRUE
#' @importFrom Rcpp sourceCpp
NULL
