# Unit tests for the audit-flagged fixes in cv_PMvMF: row normalization on
# the held-out scoring path, failed-fold exclusion, and SE reporting.

library(movMF)

# ---------------------------------------------------------------------------
# Normalization of the evaluation path
# ---------------------------------------------------------------------------

test_that("cv_PMvMF normalizes x before fitting and scoring (celbo)", {
  set.seed(31)
  x <- rbind(rmovMF(30, c(4, 0, 0)), rmovMF(30, c(0, 4, 0)))
  # scaling by 2 is exact in floating point, so normalization recovers the
  # unit-norm rows bit-for-bit and the comparison below is exact
  cv_n <- cv_PMvMF(x, G = 2:3, lambda_seq = c(0.01, 0.1), nfolds = 3, seed = 3)
  cv_r <- cv_PMvMF(
    x * 2,
    G = 2:3,
    lambda_seq = c(0.01, 0.1),
    nfolds = 3,
    seed = 3
  )
  expect_identical(cv_r$cv_results$mean_score, cv_n$cv_results$mean_score)
  expect_identical(cv_r$cv_results$se_score, cv_n$cv_results$se_score)
  expect_identical(cv_r$G_best, cv_n$G_best)
  expect_identical(cv_r$lambda_best, cv_n$lambda_best)
})

test_that("cv_PMvMF normalizes x on the marglik scoring path", {
  set.seed(31)
  x <- rbind(rmovMF(30, c(4, 0, 0)), rmovMF(30, c(0, 4, 0)))
  args <- list(
    G = 2,
    lambda_seq = c(0.01, 0.1),
    nfolds = 3,
    seed = 3,
    metric = "marglik",
    mc_samples = 500L
  )
  cv_n <- do.call(cv_PMvMF, c(list(x), args))
  cv_r <- do.call(cv_PMvMF, c(list(x * 2), args))
  expect_identical(cv_r$cv_results$mean_score, cv_n$cv_results$mean_score)
})

# ---------------------------------------------------------------------------
# Failed-fold exclusion policy
# ---------------------------------------------------------------------------

test_that(".cv_aggregate excludes cells with failed folds from selection", {
  G_seq <- 1:2
  lambda_seq <- c(0.01, 0.1)
  celbo <- array(runif(12), c(2, 2, 3))
  celbo[2, 2, 3] <- NA # (G = 2, lambda = 0.1): fold 3 failed
  celbo[1, 1, 2] <- NA # (G = 1, lambda = 0.01): fold 2 failed
  marglik <- array(NA_real_, c(2, 2, 3))

  agg <- .cv_aggregate(celbo, marglik, "celbo", G_seq, lambda_seq)
  cv <- agg$cv_results
  expect_equal(agg$n_excluded, 2L)
  # expand.grid order: G varies fastest -> (1,0.01) (2,0.01) (1,0.1) (2,0.1)
  expect_equal(cv$n_folds_ok, c(2L, 3L, 3L, 2L))
  # excluded cells: selection columns NA, partial mean kept for diagnostics
  bad1 <- cv[cv$G == 1 & cv$lambda == 0.01, ]
  expect_true(is.na(bad1$mean_score))
  expect_true(is.na(bad1$se_score))
  expect_false(is.na(bad1$mean_celbo))
  expect_equal(bad1$mean_celbo, mean(celbo[1, 1, c(1, 3)]))
  # complete cells: selection columns equal the celbo aggregation
  good <- cv[cv$G == 2 & cv$lambda == 0.01, ]
  expect_equal(good$mean_score, good$mean_celbo)

  # the active metric drives exclusion: all-NA marglik -> all cells excluded
  agg_m <- .cv_aggregate(celbo, marglik, "marglik", G_seq, lambda_seq)
  expect_equal(agg_m$n_excluded, 4L)
  expect_true(all(is.na(agg_m$cv_results$mean_score)))
  expect_true(all(agg_m$cv_results$n_folds_ok == 0L))
})

test_that("cv_PMvMF errors when every cell has a failed fold", {
  set.seed(31)
  x <- rbind(rmovMF(20, c(4, 0, 0)), rmovMF(20, c(0, 4, 0)))
  # maxiter = vemiter: the long VEM phase is empty, so no fit converges
  ctrl <- control_PMvMF(nstart = 1, vemiter = 1, maxiter = 1, reltol = 1e-14)
  expect_warning(
    expect_error(
      cv_PMvMF(
        x,
        G = 2,
        lambda_seq = 0.01,
        nfolds = 3,
        seed = 3,
        control = ctrl
      ),
      "excluded"
    ),
    "excluded"
  )
})

# ---------------------------------------------------------------------------
# SE reporting at the selected cell
# ---------------------------------------------------------------------------

test_that("clean runs have complete folds; best_se reported and printed", {
  set.seed(31)
  x <- rbind(rmovMF(30, c(4, 0, 0)), rmovMF(30, c(0, 4, 0)))
  cv <- expect_no_warning(
    cv_PMvMF(x, G = 2:3, lambda_seq = c(0.01, 0.1), nfolds = 3, seed = 3)
  )
  expect_true(all(cv$cv_results$n_folds_ok == cv$nfolds))
  sel <- cv$cv_results$G == cv$G_best &
    cv$cv_results$lambda == cv$lambda_best
  expect_false(is.na(cv$best_se))
  expect_equal(cv$best_se, cv$cv_results$se_score[sel])
  expect_output(print(cv), "SE")
})
