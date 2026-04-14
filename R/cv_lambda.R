#' Cross-Validation for Ridge Penalty Selection
#'
#' @description
#' Selects the ridge penalty parameter \eqn{\lambda} for the partial membership
#' vMF model via K-fold cross-validation. The CV objective is the held-out
#' conditional ELBO (cELBO), which is a lower bound on the held-out marginal
#' log-likelihood and is invariant to label permutations across folds.
#'
#' @param x Data matrix (n x d) where each row is a unit vector on the
#'   hypersphere. Will be normalized internally.
#' @param G Number of mixture components.
#' @param lambda_seq Numeric vector of candidate \eqn{\lambda} values to
#'   evaluate. Must be non-negative.
#' @param nfolds Integer. Number of cross-validation folds (default: 5).
#' @param control List of control parameters passed to \code{\link{pm_movMF}}.
#'   The \code{lambda} field is overridden by each candidate value. See
#'   \code{\link{control_PMmovMF}} for details.
#' @param seed Optional integer seed for reproducibility of fold assignments.
#' @param verbose Logical; if TRUE, print progress (default: FALSE).
#'
#' @details
#' For each candidate \eqn{\lambda} and each fold:
#' \enumerate{
#'   \item The model is fitted on the training set using \code{pm_movMF}.
#'   \item The variational parameters \eqn{\gamma_i} are optimized for each
#'     held-out observation using \code{predict.pm_movMF}, which runs the
#'     E-step with the training-set estimates \eqn{\hat{\Theta}} held fixed.
#'   \item The held-out conditional ELBO is computed \emph{without} the ridge
#'     penalty (i.e., \code{lambda = 0}), since the penalty regularizes
#'     training-time estimation and should not appear in the evaluation metric.
#' }
#'
#' The held-out cELBO for observation \eqn{i} is:
#' \deqn{
#'   \text{cELBO}_i = \bar{\theta}_i^\top x_i
#'                    - \log H(\|\bar{\theta}_i\|)
#'                    - \text{KL}(\gamma_i \| \alpha)
#' }
#' This quantity is invariant to label permutations of the components by
#' construction: the E-step freely re-assigns membership weights, absorbing
#' any index permutation. No alignment or matching step is needed.
#'
#' @return A list of class \code{"cv_pm_movMF"} with components:
#'   \item{lambda_seq}{The candidate \eqn{\lambda} values.}
#'   \item{mean_celbo}{Mean held-out cELBO across folds for each \eqn{\lambda}.}
#'   \item{se_celbo}{Standard error of the held-out cELBO for each \eqn{\lambda}.}
#'   \item{celbo_folds}{Matrix of per-fold cELBO values
#'     (length(lambda_seq) x nfolds).}
#'   \item{lambda_best}{The \eqn{\lambda} maximizing the mean held-out cELBO.}
#'   \item{lambda_1se}{The largest \eqn{\lambda} within one SE of the best
#'     (parsimonious choice, favouring stronger regularization).}
#'   \item{nfolds}{Number of folds used.}
#'   \item{G}{Number of components.}
#'
#' @importFrom stats sd
#' @export
#'
#' @examples
#' \dontrun{
#' library(movMF)
#' set.seed(42)
#' x <- rbind(rmovMF(50, c(5, 0, 0)), rmovMF(50, c(0, 5, 0)))
#' cv_res <- cv_lambda(x, G = 2,
#'                     lambda_seq = c(0.01, 0.05, 0.1, 0.5, 1),
#'                     nfolds = 5, seed = 1)
#' cv_res$lambda_best
#' plot(cv_res)
#' }
cv_lambda <- function(
  x,
  G,
  lambda_seq,
  nfolds = 5L,
  control = control_PMmovMF(),
  seed = NULL,
  verbose = FALSE
) {
  # --- Input validation ---
  x <- as.matrix(x)
  n <- nrow(x)
  d <- ncol(x)

  if (any(lambda_seq < 0)) {
    stop("All lambda values must be non-negative.")
  }
  lambda_seq <- sort(lambda_seq)

  if (nfolds < 2 || nfolds > n) {
    stop("nfolds must be between 2 and n.")
  }

  # --- Create folds ---
  if (!is.null(seed)) {
    set.seed(seed)
  }
  fold_ids <- sample(rep(seq_len(nfolds), length.out = n))

  # --- Storage ---
  n_lambda <- length(lambda_seq)
  celbo_folds <- matrix(NA_real_, nrow = n_lambda, ncol = nfolds)
  rownames(celbo_folds) <- paste0("lambda=", lambda_seq)
  colnames(celbo_folds) <- paste0("fold", seq_len(nfolds))

  # --- Merge control with defaults (lambda will be overridden per iteration) ---
  ctrl <- modifyList(control_PMmovMF(), control)

  # --- CV loop ---
  for (k in seq_len(nfolds)) {
    if (verbose) {
      cat(sprintf("Fold %d/%d\n", k, nfolds))
    }

    idx_test <- which(fold_ids == k)
    idx_train <- which(fold_ids != k)
    x_train <- x[idx_train, , drop = FALSE]
    x_test <- x[idx_test, , drop = FALSE]

    for (l in seq_along(lambda_seq)) {
      lam <- lambda_seq[l]
      if (verbose) {
        cat(sprintf("  lambda = %g ... ", lam))
      }

      # Fit on training fold
      ctrl_l <- ctrl
      ctrl_l$lambda <- lam
      fit <- tryCatch(
        pm_movMF(x_train, G = G, control = ctrl_l, verbose = FALSE),
        error = function(e) NULL
      )

      if (is.null(fit) || !fit$converged) {
        if (verbose) {
          cat("failed/not converged\n")
        }
        celbo_folds[l, k] <- NA_real_
        next
      }

      # Predict on held-out data: optimizes gamma for each test obs
      pred <- predict(fit, newdata = x_test)

      # Compute held-out cELBO (unpenalized: lambda = 0)
      # theta is stored as d x G in the model object; C++ expects G x d
      theta_Gxd <- t(fit$parameters$theta)
      nu <- d / 2 - 1
      alpha <- fit$parameters$alpha

      held_out_celbo <- compute_elbo_cpp(
        x = x_test,
        theta = theta_Gxd,
        gamma = pred$gamma,
        alpha = alpha,
        nu = nu,
        delta_order = as.integer(fit$control$delta_order),
        lambda = 0
      )

      celbo_folds[l, k] <- held_out_celbo
      if (verbose) cat(sprintf("cELBO = %.4f\n", held_out_celbo))
    }
  }

  # --- Aggregate across folds ---
  mean_celbo <- rowMeans(celbo_folds, na.rm = TRUE)
  se_celbo <- apply(celbo_folds, 1, sd, na.rm = TRUE) / sqrt(nfolds)

  # Best lambda: maximizes mean held-out cELBO
  idx_best <- which.max(mean_celbo)
  lambda_best <- lambda_seq[idx_best]

  # 1-SE rule: largest lambda within one SE of the best
  # (favours stronger regularization when performance is comparable)
  threshold <- mean_celbo[idx_best] - se_celbo[idx_best]
  candidates <- which(mean_celbo >= threshold)
  lambda_1se <- max(lambda_seq[candidates])

  result <- list(
    lambda_seq = lambda_seq,
    mean_celbo = mean_celbo,
    se_celbo = se_celbo,
    celbo_folds = celbo_folds,
    lambda_best = lambda_best,
    lambda_1se = lambda_1se,
    nfolds = nfolds,
    G = G
  )

  class(result) <- "cv_pm_movMF"
  return(result)
}

#' Print method for cv_pm_movMF objects
#'
#' @param x A cv_pm_movMF object
#' @param digits Number of significant digits
#' @param ... Additional arguments (currently unused)
#' @export
print.cv_pm_movMF <- function(x, digits = 4, ...) {
  cat("Cross-validation for PM-vMF ridge penalty (lambda)\n")
  cat(sprintf("  Components (G): %d  |  Folds: %d\n\n", x$G, x$nfolds))

  df <- data.frame(
    lambda = x$lambda_seq,
    mean_cELBO = round(x$mean_celbo, digits),
    se = round(x$se_celbo, digits)
  )
  print(df, row.names = FALSE)
  cat(sprintf(
    "\n  lambda_best = %g  (max mean cELBO)\n",
    x$lambda_best
  ))
  cat(sprintf(
    "  lambda_1se  = %g  (1-SE rule)\n",
    x$lambda_1se
  ))
  invisible(x)
}

#' Plot method for cv_pm_movMF objects
#'
#' @description
#' Produces a plot of mean held-out cELBO ± 1 SE as a function of
#' \eqn{\lambda}, with vertical lines indicating the best and 1-SE choices.
#'
#' @param x A cv_pm_movMF object
#' @param ... Additional arguments passed to plot
#' @importFrom graphics plot arrows abline legend
#' @export
plot.cv_pm_movMF <- function(x, ...) {
  lam <- x$lambda_seq
  mu <- x$mean_celbo
  se <- x$se_celbo

  ylim <- range(c(mu - se, mu + se), na.rm = TRUE)

  plot(
    lam,
    mu,
    type = "b",
    pch = 19,
    xlab = expression(lambda),
    ylab = "Mean held-out cELBO",
    ylim = ylim,
    log = if (all(lam > 0)) "x" else "",
    main = sprintf("CV for lambda  (G = %d, %d folds)", x$G, x$nfolds),
    ...
  )

  # Error bars (±1 SE)
  arrows(
    lam,
    mu - se,
    lam,
    mu + se,
    angle = 90,
    code = 3,
    length = 0.05,
    col = "grey40"
  )

  abline(v = x$lambda_best, lty = 2, col = "blue")
  abline(v = x$lambda_1se, lty = 3, col = "red")

  legend(
    "bottomleft",
    legend = c(
      sprintf("lambda_best = %g", x$lambda_best),
      sprintf("lambda_1se  = %g", x$lambda_1se)
    ),
    lty = c(2, 3),
    col = c("blue", "red"),
    bty = "n",
    cex = 0.85
  )

  invisible(x)
}
