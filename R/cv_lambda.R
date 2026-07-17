#' Cross-Validation for Joint Selection of G and Lambda
#'
#' @description
#' Selects the number of components \eqn{G} and the ridge penalty parameter
#' \eqn{\lambda} for the partial membership vMF model via K-fold
#' cross-validation. The CV objective is the held-out conditional ELBO (cELBO),
#' which is a lower bound on the held-out marginal log-likelihood and is
#' invariant to label permutations across folds.
#'
#' @param x Data matrix (n x d) where each row is a unit vector on the
#'   hypersphere. Will be normalized internally.
#' @param G Integer or integer vector of candidate numbers of mixture
#'   components (e.g. \code{G = 2:6}). A scalar is also accepted for
#'   backward compatibility.
#' @param lambda_seq Numeric vector of candidate \eqn{\lambda} values to
#'   evaluate. Must be non-negative.
#' @param nfolds Integer. Number of cross-validation folds (default: 5).
#' @param control List of control parameters passed to \code{\link{PMvMF}}.
#'   The \code{lambda} field is overridden by each candidate value. If
#'   \code{alpha} is a scalar it is replicated to \code{rep(alpha, G)} for
#'   each candidate \eqn{G}; if it is a vector its length must equal the
#'   (scalar) \code{G}. See \code{\link{control_PMmovMF}} for details.
#' @param seed Optional integer seed for reproducibility of fold assignments.
#' @param verbose Logical; if TRUE, print progress (default: FALSE).
#'
#' @details
#' For each candidate \eqn{(G, \lambda)} and each fold:
#' \enumerate{
#'   \item The model is fitted on the training set using \code{\link{PMvMF}}.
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
#'   \item{G_seq}{Integer vector of \eqn{G} values evaluated (sorted).}
#'   \item{lambda_seq}{The candidate \eqn{\lambda} values (sorted).}
#'   \item{cv_results}{Data frame with columns \code{G}, \code{lambda},
#'     \code{mean_celbo}, \code{se_celbo}.}
#'   \item{celbo_folds}{Data frame with columns \code{G}, \code{lambda},
#'     \code{fold}, \code{celbo} (long format, one row per fold).}
#'   \item{G_best}{The \eqn{G} value in the pair maximizing the mean
#'     held-out cELBO.}
#'   \item{lambda_best}{The \eqn{\lambda} maximizing the mean held-out cELBO.}
#'   \item{lambda_1se}{The largest \eqn{\lambda} within one SE of the best
#'     (within \code{G_best}), favouring stronger regularization.}
#'   \item{best_fit}{A \code{\link{PMvMF}} object refitted on the full data
#'     with \code{(G_best, lambda_best)}.}
#'   \item{nfolds}{Number of folds used.}
#'   \item{G}{Alias for \code{G_best} (backward compatibility).}
#'
#' @importFrom stats sd
#' @export
#'
#' @examples
#' \dontrun{
#' library(movMF)
#' set.seed(42)
#' x <- rbind(rmovMF(50, c(5, 0, 0)), rmovMF(50, c(0, 5, 0)))
#'
#' # Select lambda only (scalar G, backward-compatible)
#' cv_res <- cv_lambda(x, G = 2,
#'                     lambda_seq = c(0.01, 0.1, 0.5),
#'                     nfolds = 5, seed = 1)
#'
#' # Joint selection of G and lambda
#' cv_res <- cv_lambda(x, G = 2:4,
#'                     lambda_seq = c(0.01, 0.1, 0.5),
#'                     nfolds = 5, seed = 1)
#' cv_res$G_best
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

  G_seq <- sort(unique(as.integer(G)))
  if (any(G_seq < 1L)) {
    stop("All G values must be positive integers.")
  }

  if (any(lambda_seq < 0)) {
    stop("All lambda values must be non-negative.")
  }
  lambda_seq <- sort(lambda_seq)

  if (nfolds < 2 || nfolds > n) {
    stop("nfolds must be between 2 and n.")
  }

  # --- Merge control with defaults ---
  ctrl <- modifyList(control_PMmovMF(), control)

  # Capture user alpha before the loop; will be expanded per-G below

  alpha_user <- ctrl$alpha

  # Validate alpha x G interaction
  if (!is.null(alpha_user) && length(alpha_user) > 1L && length(G_seq) > 1L) {
    stop(
      "control$alpha is a vector of length ", length(alpha_user),
      " but G varies across ", paste(G_seq, collapse = ", "), ". ",
      "Use a scalar alpha (e.g. alpha = 0.1) so it can be replicated ",
      "to rep(alpha, G) for each candidate G."
    )
  }

  # --- Create folds ---
  if (!is.null(seed)) {
    set.seed(seed)
  }
  fold_ids <- sample(rep(seq_len(nfolds), length.out = n))

  # --- Storage: 3-D array (G x lambda x fold) ---
  n_G <- length(G_seq)
  n_lambda <- length(lambda_seq)
  celbo_arr <- array(
    NA_real_,
    dim = c(n_G, n_lambda, nfolds),
    dimnames = list(
      paste0("G=", G_seq),
      paste0("lambda=", lambda_seq),
      paste0("fold", seq_len(nfolds))
    )
  )

  # --- CV loop ---
  for (k in seq_len(nfolds)) {
    if (verbose) {
      cat(sprintf("Fold %d/%d\n", k, nfolds))
    }

    idx_test <- which(fold_ids == k)
    idx_train <- which(fold_ids != k)
    x_train <- x[idx_train, , drop = FALSE]
    x_test <- x[idx_test, , drop = FALSE]

    for (g_idx in seq_along(G_seq)) {
      g <- G_seq[g_idx]

      for (l in seq_along(lambda_seq)) {
        lam <- lambda_seq[l]
        if (verbose) {
          cat(sprintf("  G = %d, lambda = %g ... ", g, lam))
        }

        # Build per-cell control: override lambda and expand alpha
        ctrl_l <- ctrl
        ctrl_l$lambda <- lam
        ctrl_l$alpha <- if (is.null(alpha_user)) {
          NULL
        } else if (length(alpha_user) == 1L) {
          rep(alpha_user, g)
        } else {
          alpha_user
        }

        # Fit on training fold using PMvMF (two-stage VEM)
        fit <- tryCatch(
          PMvMF(x_train, G = g, control = ctrl_l, verbose = FALSE),
          error = function(e) NULL
        )

        if (is.null(fit) || !isTRUE(fit$converged)) {
          if (verbose) {
            cat("failed/not converged\n")
          }
          celbo_arr[g_idx, l, k] <- NA_real_
          next
        }

        # Predict on held-out data: optimize gamma for each test obs.
        # predict.pm_movMF works on PMvMF objects (identical structure).
        pred <- predict.pm_movMF(fit, newdata = x_test)

        # Compute held-out cELBO (unpenalized: lambda = 0)
        theta_Gxd <- t(fit$parameters$theta)
        nu <- d / 2 - 1
        alpha_fit <- fit$parameters$alpha

        held_out_celbo <- compute_elbo_cpp(
          x = x_test,
          theta = theta_Gxd,
          gamma = pred$gamma,
          alpha = alpha_fit,
          nu = nu,
          delta_order = as.integer(fit$control$delta_order),
          lambda = 0
        )

        celbo_arr[g_idx, l, k] <- held_out_celbo
        if (verbose) cat(sprintf("cELBO = %.4f\n", held_out_celbo))
      }
    }
  }

  # --- Aggregate across folds ---
  cv_results <- expand.grid(
    G = G_seq,
    lambda = lambda_seq,
    stringsAsFactors = FALSE
  )
  cv_results$mean_celbo <- NA_real_
  cv_results$se_celbo <- NA_real_

  for (i in seq_len(nrow(cv_results))) {
    g_idx <- match(cv_results$G[i], G_seq)
    l_idx <- match(cv_results$lambda[i], lambda_seq)
    fold_vals <- celbo_arr[g_idx, l_idx, ]
    n_valid <- sum(!is.na(fold_vals))
    cv_results$mean_celbo[i] <- mean(fold_vals, na.rm = TRUE)
    cv_results$se_celbo[i] <- if (n_valid > 1L) {
      sd(fold_vals, na.rm = TRUE) / sqrt(n_valid)
    } else {
      NA_real_
    }
  }

  # Best (G, lambda): maximizes mean held-out cELBO
  idx_best <- which.max(cv_results$mean_celbo)
  if (length(idx_best) == 0L) {
    stop("All CV fits failed or produced NA. Cannot select (G, lambda).")
  }
  G_best <- cv_results$G[idx_best]
  lambda_best <- cv_results$lambda[idx_best]

  # 1-SE rule within G_best: largest lambda whose mean cELBO is within
  # one SE of the best (favours stronger regularization)
  if (is.na(cv_results$se_celbo[idx_best])) {
    lambda_1se <- lambda_best
  } else {
    threshold <- cv_results$mean_celbo[idx_best] - cv_results$se_celbo[idx_best]
    within_best_G <- cv_results[cv_results$G == G_best, ]
    cands <- within_best_G[
      !is.na(within_best_G$mean_celbo) & within_best_G$mean_celbo >= threshold,
    ]
    lambda_1se <- max(cands$lambda)
  }

  # --- Refit best model on full data ---
  ctrl_best <- ctrl
  ctrl_best$lambda <- lambda_best
  ctrl_best$alpha <- if (is.null(alpha_user)) {
    NULL
  } else if (length(alpha_user) == 1L) {
    rep(alpha_user, G_best)
  } else {
    alpha_user
  }
  best_fit <- tryCatch(
    PMvMF(x, G = G_best, control = ctrl_best, verbose = FALSE),
    error = function(e) NULL
  )

  # --- Per-fold long-format data frame ---
  celbo_folds <- expand.grid(
    G = G_seq,
    lambda = lambda_seq,
    fold = seq_len(nfolds),
    stringsAsFactors = FALSE
  )
  celbo_folds$celbo <- as.vector(celbo_arr)

  result <- list(
    G_seq = G_seq,
    lambda_seq = lambda_seq,
    cv_results = cv_results,
    celbo_folds = celbo_folds,
    G_best = G_best,
    lambda_best = lambda_best,
    lambda_1se = lambda_1se,
    best_fit = best_fit,
    nfolds = nfolds,
    G = G_best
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
  cat("Cross-validation for PM-vMF (G, lambda) selection\n")
  cat(sprintf(
    "  G: %s  |  Folds: %d\n\n",
    paste(x$G_seq, collapse = ", "),
    x$nfolds
  ))

  df <- x$cv_results
  df$mean_cELBO <- round(df$mean_celbo, digits)
  df$se <- round(df$se_celbo, digits)
  print(df[, c("G", "lambda", "mean_cELBO", "se")], row.names = FALSE)

  cat(sprintf(
    "\n  Best: G = %d, lambda = %g  (max mean cELBO)\n",
    x$G_best, x$lambda_best
  ))
  cat(sprintf(
    "  1-SE: G = %d, lambda = %g  (within G_best)\n",
    x$G_best, x$lambda_1se
  ))
  invisible(x)
}

#' Plot method for cv_pm_movMF objects
#'
#' @description
#' Produces a plot of mean held-out cELBO +/- 1 SE as a function of
#' \eqn{\lambda}. When multiple \eqn{G} values were evaluated, one panel
#' is drawn per \eqn{G}.
#'
#' @param x A cv_pm_movMF object
#' @param ... Additional arguments passed to plot
#' @importFrom graphics plot arrows abline legend
#' @export
plot.cv_pm_movMF <- function(x, ...) {
  n_G <- length(x$G_seq)

  if (n_G > 1L) {
    old_par <- graphics::par(
      mfrow = c(1, n_G),
      mar = c(4, 4, 3, 1)
    )
    on.exit(graphics::par(old_par))
  }

  for (g in x$G_seq) {
    df_g <- x$cv_results[x$cv_results$G == g, ]
    lam <- df_g$lambda
    mu <- df_g$mean_celbo
    se <- df_g$se_celbo

    ylim <- range(c(mu - se, mu + se), na.rm = TRUE)

    plot(
      lam, mu,
      type = "b", pch = 19,
      xlab = expression(lambda),
      ylab = "Mean held-out cELBO",
      ylim = ylim,
      log = if (all(lam > 0)) "x" else "",
      main = sprintf("G = %d  (%d folds)", g, x$nfolds),
      ...
    )

    arrows(
      lam, mu - se, lam, mu + se,
      angle = 90, code = 3, length = 0.05, col = "grey40"
    )

    if (g == x$G_best) {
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
    }
  }

  invisible(x)
}
