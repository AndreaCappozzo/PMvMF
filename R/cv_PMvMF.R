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
#'   (scalar) \code{G}. See \code{\link{control_PMvMF}} for details.
#' @param seed Optional integer seed for reproducibility of fold assignments.
#' @param verbose Logical; if TRUE, print progress (default: FALSE).
#' @param use_1se Logical. If \code{TRUE}, the \code{best_fit} model is
#'   refitted using \code{lambda_1se} (the largest \eqn{\lambda} within one
#'   SE of the best) instead of \code{lambda_best}. Default: \code{FALSE}.
#' @param parallel Logical. If \code{TRUE}, cross-validation folds are
#'   processed in parallel using the \pkg{parallel} package. Default:
#'   \code{FALSE}.
#' @param ncores Integer. Number of cores to use when \code{parallel = TRUE}.
#'   Default: \code{parallel::detectCores() - 1}.
#' @param metric Character. The held-out score used for selection:
#'   \code{"celbo"} (default) for the held-out conditional ELBO, or
#'   \code{"marglik"} for the per-observation exact marginal log-likelihood
#'   \code{log p(x_i | theta, alpha)}, estimated by Monte Carlo integration
#'   over the membership vector. See Details.
#' @param mc_samples Integer. Number of importance-sampling draws per held-out
#'   observation when \code{metric = "marglik"}. Default: 10000.
#' @param mc_seed Integer. Base seed for the Monte Carlo draws (the effective
#'   seed differs per cell). The draws are sandboxed: the ambient RNG stream
#'   is restored afterwards, so \code{metric = "marglik"} does not affect the
#'   reproducibility of fits or of \code{metric = "celbo"} runs. Default: 0.
#'
#' @details
#' For each candidate \eqn{(G, \lambda)} and each fold:
#' \enumerate{
#'   \item The model is fitted on the training set using \code{\link{PMvMF}}.
#'   \item The variational parameters \eqn{\gamma_i} are optimized for each
#'     held-out observation using \code{\link{predict.PMvMF}}, which runs the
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
#' When \code{metric = "marglik"}, the held-out score is instead the exact
#' per-observation marginal log-likelihood
#' \deqn{\log p(x_i \mid \Theta, \alpha) = \log \int \mathrm{vMF}(x_i;
#'   \textstyle\sum_g \tau_g \theta_g)\, \mathrm{Dir}(\tau \mid \alpha)\, d\tau,}
#' estimated by importance sampling with \code{mc_samples} draws per held-out
#' observation from the proposal \eqn{\mathrm{Dir}(\hat\gamma_i / 2)}, where
#' \eqn{\hat\gamma_i} are the held-out variational parameters returned by
#' \code{\link{predict.PMvMF}} (same mean as the variational posterior, larger
#' spread). Sampling from the prior \eqn{\mathrm{Dir}(\alpha)} instead is
#' severely biased downwards when the posterior of \eqn{\tau_i} is concentrated
#' (high dimension, large \eqn{\kappa}, many components), and the bias grows
#' with \eqn{G}. The smallest effective sample size of the importance weights
#' in each fold cell is reported in \code{celbo_folds$min_ess}. This score is recommended
#' for selecting \eqn{G}: the cELBO is a variational bound whose tightness
#' degrades with \eqn{G} (it is exact at \eqn{G = 1} but strictly loose for
#' \eqn{G \ge 2}), which can bias selection toward smaller \eqn{G}; the
#' marginal score has no such \eqn{G}-dependent looseness. Simulation studies
#' show it recovers \eqn{G} more accurately than the cELBO in weak-signal
#' regimes at negligible extra cost. Note the scales differ: with
#' \code{"marglik"} the fold score is the per-observation mean, whereas
#' \code{"celbo"} fold scores are totals over held-out observations; scores
#' are not comparable across metrics. The cELBO is always computed and
#' reported in \code{cv_results} regardless of \code{metric}.
#'
#' Rows of \code{x} are rescaled to unit norm before fitting and scoring,
#' so held-out scores are always computed on normalized data.
#'
#' \strong{Failed-fold exclusion:} a \eqn{(G, \lambda)} cell in which any
#' fold fit failed to converge is excluded from selection
#' (\code{mean_score}/\code{se_score} set to \code{NA}) instead of being
#' silently averaged over the remaining folds; a warning is issued. The
#' partial fold means are kept in \code{mean_celbo}/\code{mean_marglik}
#' for diagnostics, and \code{n_folds_ok} records the number of usable
#' folds per cell.
#'
#' @return A list of class \code{"cv_PMvMF"} with components:
#'   \item{G_seq}{Integer vector of \eqn{G} values evaluated (sorted).}
#'   \item{lambda_seq}{The candidate \eqn{\lambda} values (sorted).}
#'   \item{cv_results}{Data frame with columns \code{G}, \code{lambda},
#'     \code{mean_celbo}, \code{se_celbo}, \code{mean_marglik},
#'     \code{se_marglik} (\code{NA} unless \code{metric = "marglik"}),
#'     \code{mean_score}/\code{se_score} (the active metric used for
#'     selection; \code{NA} for cells excluded by the failed-fold policy),
#'     and \code{n_folds_ok} (number of usable folds per cell).}
#'   \item{celbo_folds}{Data frame with columns \code{G}, \code{lambda},
#'     \code{fold}, \code{celbo} (long format, one row per fold) and
#'     \code{marglik} (the per-observation marginal mean per fold; \code{NA}
#'     unless \code{metric = "marglik"}), and \code{min_ess} (smallest
#'     importance-sampling effective sample size among the held-out
#'     observations of the fold; \code{NA} unless \code{metric = "marglik"}).}
#'   \item{cv_results}{also contains \code{mean_score}/\code{se_score} (the
#'     active metric used for selection), and \code{mean_marglik}/
#'     \code{se_marglik} (populated when \code{metric = "marglik"}).}
#'   \item{G_best}{The \eqn{G} value in the pair maximizing the mean
#'     held-out score (\code{metric}).}
#'   \item{lambda_best}{The \eqn{\lambda} maximizing the mean held-out
#'     score (\code{metric}).}
#'   \item{best_se}{The fold standard error of the mean held-out score at
#'     the selected \eqn{(G, \lambda)} cell.}
#'   \item{lambda_1se}{The largest \eqn{\lambda} within one SE of the best
#'     (within \code{G_best}), favouring stronger regularization.}
#'   \item{best_fit}{A \code{\link{PMvMF}} object refitted on the full data
#'     with \code{(G_best, lambda_best)} or \code{(G_best, lambda_1se)} if
#'     \code{use_1se = TRUE}.}
#'   \item{nfolds}{Number of folds used.}
#'   \item{use_1se}{Whether the 1-SE rule was used for refitting.}
#'   \item{G}{Alias for \code{G_best} (backward compatibility).}
#'
#' @importFrom stats sd predict
#' @export
#'
#' @examples
#' \dontrun{
#' library(movMF)
#' set.seed(42)
#' x <- rbind(rmovMF(50, c(5, 0, 0)), rmovMF(50, c(0, 5, 0)))
#'
#' # Select lambda only (scalar G, backward-compatible)
#' cv_res <- cv_PMvMF(x, G = 2,
#'                    lambda_seq = c(0.01, 0.1, 0.5),
#'                    nfolds = 5, seed = 1)
#'
#' # Joint selection of G and lambda
#' cv_res <- cv_PMvMF(x, G = 2:4,
#'                    lambda_seq = c(0.01, 0.1, 0.5),
#'                    nfolds = 5, seed = 1)
#' cv_res$G_best
#' cv_res$lambda_best
#' plot(cv_res)
#'
#' # Use 1-SE rule for best_fit
#' cv_res_1se <- cv_PMvMF(x, G = 2,
#'                        lambda_seq = c(0.01, 0.1, 0.5),
#'                        nfolds = 5, seed = 1, use_1se = TRUE)
#'
#' # Run folds in parallel
#' cv_res_par <- cv_PMvMF(x, G = 2:4,
#'                        lambda_seq = c(0.01, 0.1, 0.5),
#'                        nfolds = 5, seed = 1,
#'                        parallel = TRUE, ncores = 2)
#' }
cv_PMvMF <- function(
  x,
  G,
  lambda_seq,
  nfolds = 5L,
  control = control_PMvMF(),
  seed = NULL,
  verbose = FALSE,
  use_1se = FALSE,
  parallel = FALSE,
  ncores = parallel::detectCores() - 1L,
  metric = c("celbo", "marglik"),
  mc_samples = 10000L,
  mc_seed = 0L
) {
  # --- Input validation ---
  x <- as.matrix(x)
  n <- nrow(x)
  d <- ncol(x)

  # Normalize rows to unit norm once, so that training fits, prediction
  # and the held-out scoring path (compute_elbo_cpp / log_marginal_cpp)
  # all see the same unit-norm data. PMvMF() normalizes internally and
  # predict() normalizes newdata, but without this the held-out scores
  # would be computed on the raw x_test rows.
  x <- x / sqrt(rowSums(x^2))

  G_seq <- sort(unique(as.integer(G)))
  if (any(G_seq < 1L)) {
    stop("All G values must be positive integers.")
  }

  if (any(lambda_seq < 0)) {
    stop("All lambda values must be non-negative.")
  }
  lambda_seq <- sort(lambda_seq)

  metric <- match.arg(metric)
  mc_samples <- as.integer(mc_samples)
  if (is.na(mc_samples) || mc_samples < 1L) {
    stop("mc_samples must be a positive integer.")
  }
  mc_seed <- as.integer(mc_seed)

  if (nfolds < 2 || nfolds > n) {
    stop("nfolds must be between 2 and n.")
  }

  # --- Merge control with defaults ---
  ctrl <- modifyList(control_PMvMF(), control)

  # Capture user alpha before the loop; will be expanded per-G below
  alpha_user <- ctrl$alpha

  # Validate alpha x G interaction
  if (!is.null(alpha_user) && length(alpha_user) > 1L && length(G_seq) > 1L) {
    stop(
      "control$alpha is a vector of length ",
      length(alpha_user),
      " but G varies across ",
      paste(G_seq, collapse = ", "),
      ". ",
      "Use a scalar alpha (e.g. alpha = 0.1) so it can be replicated ",
      "to rep(alpha, G) for each candidate G."
    )
  }

  # --- Create folds ---
  if (!is.null(seed)) {
    set.seed(seed)
  }
  fold_ids <- sample(rep(seq_len(nfolds), length.out = n))

  # --- Storage dimensions ---
  n_G <- length(G_seq)
  n_lambda <- length(lambda_seq)

  # --- Worker function: process one fold ---
  .cv_one_fold <- function(k) {
    idx_test <- which(fold_ids == k)
    idx_train <- which(fold_ids != k)
    x_train <- x[idx_train, , drop = FALSE]
    x_test <- x[idx_test, , drop = FALSE]

    # Result matrices for this fold: n_G x n_lambda
    fold_celbo <- matrix(NA_real_, nrow = n_G, ncol = n_lambda)
    fold_marglik <- matrix(NA_real_, nrow = n_G, ncol = n_lambda)
    fold_min_ess <- matrix(NA_real_, nrow = n_G, ncol = n_lambda)

    for (g_idx in seq_along(G_seq)) {
      g <- G_seq[g_idx]

      for (l in seq_along(lambda_seq)) {
        lam <- lambda_seq[l]
        if (verbose) {
          cat(sprintf("  Fold %d: G = %d, lambda = %g ... ", k, g, lam))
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
          next
        }

        # Predict on held-out data: optimize gamma for each test obs.
        pred <- predict(fit, newdata = x_test)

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

        fold_celbo[g_idx, l] <- held_out_celbo

        fold_score <- held_out_celbo
        if (metric == "marglik") {
          # [patch] importance sampling with the held-out variational
          # posteriors (pred$gamma) as proposal; prior MC is biased here
          lml <- .log_marginal_is_scored(
            x_test = x_test,
            fit = fit,
            gamma = pred$gamma,
            S = mc_samples,
            mc_seed = as.integer(mc_seed + 10000L * k + 100L * g + l)
          )
          fold_marglik[g_idx, l] <- mean(lml)
          fold_min_ess[g_idx, l] <- min(attr(lml, "ess"))
          fold_score <- fold_marglik[g_idx, l]
        }
        if (verbose) cat(sprintf("%s = %.4f\n", metric, fold_score))
      }
    }
    list(celbo = fold_celbo, marglik = fold_marglik, min_ess = fold_min_ess)
  }

  # --- CV loop (sequential or parallel) ---
  if (parallel) {
    if (verbose) {
      message(sprintf(
        "Running %d folds in parallel on %d cores",
        nfolds,
        ncores
      ))
    }
    if (.Platform$OS.type == "unix") {
      fold_results <- parallel::mclapply(
        seq_len(nfolds),
        .cv_one_fold,
        mc.cores = ncores
      )
    } else {
      cl <- parallel::makeCluster(ncores)
      on.exit(parallel::stopCluster(cl), add = TRUE)
      # Export required objects and functions to workers
      parallel::clusterExport(
        cl,
        varlist = c(
          "x",
          "fold_ids",
          "G_seq",
          "lambda_seq",
          "ctrl",
          "alpha_user",
          "metric",
          "mc_samples",
          "mc_seed",
          "n_G",
          "n_lambda",
          "d",
          "verbose"
        ),
        envir = environment()
      )
      parallel::clusterEvalQ(cl, library(PMvMF))
      fold_results <- parallel::parLapply(cl, seq_len(nfolds), .cv_one_fold)
    }
  } else {
    fold_results <- lapply(seq_len(nfolds), function(k) {
      if (verbose) {
        cat(sprintf("Fold %d/%d\n", k, nfolds))
      }
      .cv_one_fold(k)
    })
  }

  # --- Assemble results into 3-D arrays ---
  make_arr <- function() {
    array(
      NA_real_,
      dim = c(n_G, n_lambda, nfolds),
      dimnames = list(
        paste0("G=", G_seq),
        paste0("lambda=", lambda_seq),
        paste0("fold", seq_len(nfolds))
      )
    )
  }
  celbo_arr <- make_arr()
  marglik_arr <- make_arr()
  min_ess_arr <- make_arr()
  for (k in seq_len(nfolds)) {
    celbo_arr[,, k] <- fold_results[[k]]$celbo
    marglik_arr[,, k] <- fold_results[[k]]$marglik
    min_ess_arr[,, k] <- fold_results[[k]]$min_ess
  }

  # --- Aggregate across folds ---
  # Exclusion policy: a (G, lambda) cell with ANY failed fold is excluded
  # from selection (mean_score/se_score set to NA) rather than silently
  # scored on fewer folds than its rivals; the partial fold means are kept
  # in mean_celbo/mean_marglik for diagnostics, and n_folds_ok records the
  # number of usable folds per cell.
  agg <- .cv_aggregate(celbo_arr, marglik_arr, metric, G_seq, lambda_seq)
  cv_results <- agg$cv_results
  if (agg$n_excluded > 0L) {
    warning(
      sprintf(
        paste0(
          "%d of %d (G, lambda) cells had at least one failed fold ",
          "and were excluded from selection (partial fold means are kept ",
          "in cv_results; see n_folds_ok)."
        ),
        agg$n_excluded,
        nrow(cv_results)
      ),
      call. = FALSE
    )
  }

  # Best (G, lambda): maximizes the mean held-out score (metric)
  idx_best <- which.max(cv_results$mean_score)
  if (length(idx_best) != 1L || is.na(idx_best)) {
    stop(paste0(
      "All (G, lambda) cells had failed folds and were excluded. ",
      "Cannot select (G, lambda)."
    ))
  }
  G_best <- cv_results$G[idx_best]
  lambda_best <- cv_results$lambda[idx_best]
  best_se <- cv_results$se_score[idx_best]

  # 1-SE rule within G_best: largest lambda whose mean score is within
  # one SE of the best (favours stronger regularization)
  if (is.na(cv_results$se_score[idx_best])) {
    lambda_1se <- lambda_best
  } else {
    threshold <- cv_results$mean_score[idx_best] - cv_results$se_score[idx_best]
    within_best_G <- cv_results[cv_results$G == G_best, ]
    cands <- within_best_G[
      !is.na(within_best_G$mean_score) & within_best_G$mean_score >= threshold,
    ]
    lambda_1se <- max(cands$lambda)
  }

  # --- Refit best model on full data ---
  lambda_refit <- if (use_1se) lambda_1se else lambda_best
  ctrl_best <- ctrl
  ctrl_best$lambda <- lambda_refit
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
  celbo_folds$marglik <- as.vector(marglik_arr)
  celbo_folds$min_ess <- as.vector(min_ess_arr)

  result <- list(
    G_seq = G_seq,
    lambda_seq = lambda_seq,
    cv_results = cv_results,
    celbo_folds = celbo_folds,
    G_best = G_best,
    lambda_best = lambda_best,
    best_se = best_se,
    lambda_1se = lambda_1se,
    best_fit = best_fit,
    nfolds = nfolds,
    use_1se = use_1se,
    metric = metric,
    mc_samples = mc_samples,
    mc_seed = mc_seed,
    G = G_best
  )

  class(result) <- "cv_PMvMF"
  return(result)
}

#' Print method for cv_PMvMF objects
#'
#' @param x A cv_PMvMF object
#' @param digits Number of significant digits
#' @param ... Additional arguments (currently unused)
#' @export
print.cv_PMvMF <- function(x, digits = 4, ...) {
  cat("Cross-validation for PMvMF (G, lambda) selection\n")
  cat(sprintf(
    "  G: %s  |  Folds: %d  |  Metric: %s\n\n",
    paste(x$G_seq, collapse = ", "),
    x$nfolds,
    if (is.null(x$metric)) "celbo" else x$metric
  ))

  df <- x$cv_results
  df$mean_score <- round(df$mean_score, digits)
  df$se <- round(df$se_score, digits)
  print(df[, c("G", "lambda", "mean_score", "se")], row.names = FALSE)

  if (any(df$n_folds_ok < x$nfolds, na.rm = TRUE)) {
    n_excl <- sum(df$n_folds_ok < x$nfolds, na.rm = TRUE)
    cat(sprintf(
      "\n  %d cell(s) excluded from selection (failed folds; see n_folds_ok)\n",
      n_excl
    ))
  }

  cat(sprintf(
    "\n  Best: G = %d, lambda = %g  (mean score %.4f, SE %.4f, metric = %s)\n",
    x$G_best,
    x$lambda_best,
    round(
      x$cv_results$mean_score[
        x$cv_results$G == x$G_best & x$cv_results$lambda == x$lambda_best
      ],
      digits
    ),
    round(x$best_se, digits),
    if (is.null(x$metric)) "celbo" else x$metric
  ))
  cat(sprintf(
    "  1-SE: G = %d, lambda = %g  (within G_best)\n",
    x$G_best,
    x$lambda_1se
  ))
  if (isTRUE(x$use_1se)) {
    cat("  best_fit refitted with lambda_1se\n")
  }
  invisible(x)
}

#' Plot method for cv_PMvMF objects
#'
#' @description
#' Produces a plot of mean held-out cELBO +/- 1 SE as a function of
#' \eqn{\lambda}. When multiple \eqn{G} values were evaluated, one panel
#' is drawn per \eqn{G}.
#'
#' @param x A cv_PMvMF object
#' @param ... Additional arguments passed to plot
#' @importFrom graphics plot arrows abline legend par
#' @export
plot.cv_PMvMF <- function(x, ...) {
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
    mu <- df_g$mean_score
    se <- df_g$se_score

    ylim <- range(c(mu - se, mu + se), na.rm = TRUE)

    plot(
      lam,
      mu,
      type = "b",
      pch = 19,
      xlab = expression(lambda),
      ylab = if (identical(x$metric, "marglik")) {
        "Mean held-out marginal log-lik"
      } else {
        "Mean held-out cELBO"
      },
      ylim = ylim,
      log = if (all(lam > 0)) "x" else "",
      main = sprintf("G = %d  (%d folds)", g, x$nfolds),
      ...
    )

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

# Aggregate fold-level CV scores into the per-cell cv_results table.
# Exclusion policy: a (G, lambda) cell with ANY failed fold (NA in the
# active metric's fold scores) is excluded from selection — its
# mean_score/se_score are set to NA — so cells are never compared on
# different numbers of folds. Partial fold means remain in
# mean_celbo/mean_marglik for diagnostics, and n_folds_ok records the
# number of usable folds per cell for the active metric.
# Returns list(cv_results = <data.frame>, n_excluded = <integer>).
.cv_aggregate <- function(celbo_arr, marglik_arr, metric, G_seq, lambda_seq) {
  n_G <- length(G_seq)
  n_L <- length(lambda_seq)
  nfolds <- dim(celbo_arr)[3L]

  cell_stats <- function(arr) {
    mean_m <- matrix(NA_real_, n_G, n_L)
    se_m <- matrix(NA_real_, n_G, n_L)
    n_ok <- matrix(0L, n_G, n_L)
    for (gi in seq_len(n_G)) {
      for (li in seq_len(n_L)) {
        fold_vals <- arr[gi, li, ]
        k <- sum(!is.na(fold_vals))
        n_ok[gi, li] <- k
        if (k > 0L) {
          mean_m[gi, li] <- mean(fold_vals, na.rm = TRUE)
        }
        if (k > 1L) {
          se_m[gi, li] <- sd(fold_vals, na.rm = TRUE) / sqrt(k)
        }
      }
    }
    list(mean = mean_m, se = se_m, n_ok = n_ok)
  }

  st_celbo <- cell_stats(celbo_arr)
  st_marglik <- cell_stats(marglik_arr)
  active <- if (metric == "marglik") st_marglik else st_celbo

  cv_results <- expand.grid(
    G = G_seq,
    lambda = lambda_seq,
    stringsAsFactors = FALSE
  )
  cv_results$mean_celbo <- as.vector(st_celbo$mean)
  cv_results$se_celbo <- as.vector(st_celbo$se)
  cv_results$mean_marglik <- as.vector(st_marglik$mean)
  cv_results$se_marglik <- as.vector(st_marglik$se)
  cv_results$mean_score <- as.vector(active$mean)
  cv_results$se_score <- as.vector(active$se)
  cv_results$n_folds_ok <- as.vector(active$n_ok)

  excluded <- cv_results$n_folds_ok < nfolds
  cv_results$mean_score[excluded] <- NA_real_
  cv_results$se_score[excluded] <- NA_real_

  list(cv_results = cv_results, n_excluded = sum(excluded))
}

# Exact per-observation marginal log-likelihood on held-out data.
# RNG-sandboxed: the Monte Carlo draws use a dedicated seed and the ambient
# .Random.seed state is restored on exit, so fold-fit reproducibility is
# unaffected by metric = "marglik" evaluation. Used by cv_PMvMF when
# metric = "marglik".
.log_marginal_scored <- function(x_test, fit, S, mc_seed) {
  had_state <- exists(".Random.seed")
  if (had_state) {
    old_state <- .Random.seed
  }
  on.exit(
    {
      if (had_state) {
        assign(".Random.seed", old_state, envir = .GlobalEnv)
      } else if (exists(".Random.seed")) {
        rm(".Random.seed", envir = .GlobalEnv)
      }
    },
    add = TRUE
  )
  set.seed(mc_seed)
  log_marginal_cpp(
    x = x_test,
    theta = t(fit$parameters$theta),
    alpha = fit$parameters$alpha,
    nu = fit$d / 2 - 1,
    S = as.integer(S)
  )
}

# [patch] Importance-sampling estimate of log p(x_i | Theta, alpha) for
# held-out observations with proposal Dir(shrink * gamma_i), where gamma_i
# are the held-out variational parameters (pred$gamma). RNG-sandboxed like
# .log_marginal_scored(). The ESS is attached as attribute "ess".
.log_marginal_is_scored <- function(x_test, fit, gamma, S, mc_seed, shrink = 0.5) {
  had_state <- exists(".Random.seed", envir = .GlobalEnv)
  if (had_state) old_state <- get(".Random.seed", envir = .GlobalEnv)
  on.exit({
    if (had_state) assign(".Random.seed", old_state, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv)) rm(".Random.seed", envir = .GlobalEnv)
  }, add = TRUE)
  set.seed(mc_seed)
  out <- log_marginal_is_cpp(
    x = x_test,
    theta = t(fit$parameters$theta),
    alpha = fit$parameters$alpha,
    gamma = gamma,
    nu = fit$d / 2 - 1,
    S = as.integer(S),
    shrink = shrink
  )
  structure(out[, 1], ess = out[, 2])
}
