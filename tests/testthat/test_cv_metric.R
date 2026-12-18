# Unit tests for metric = "marglik" (exact marginal scoring) in cv_PMvMF,
# and for its C++ engine log_marginal_cpp().

library(movMF)

# ---------------------------------------------------------------------------
# log_marginal_cpp
# ---------------------------------------------------------------------------

test_that("log_marginal_cpp is exact for G = 1 (Dirichlet is a point mass)", {
  d <- 5
  nu <- d / 2 - 1
  set.seed(1)
  x <- as.matrix(rmovMF(20, c(3, 0, 0, 0, 0)))
  theta <- matrix(c(3, 0, 0, 0, 0), nrow = 1) # G x d
  set.seed(2)
  lp <- log_marginal_cpp(x, theta, 1, nu, 1000L)
  # closed form vMF log density in the package's lH convention
  lp_exact <- as.numeric(x %*% t(theta)) - lH_cpp(3, nu)
  expect_equal(as.numeric(lp), lp_exact)
})

test_that("log_marginal_cpp matches 1-D quadrature at G = 2, alpha = (1, 1)", {
  d <- 4
  nu <- d / 2 - 1
  theta <- rbind(c(2, 1, 0, 0), c(0, 0, 2, 1)) # G x d
  set.seed(11)
  x <- as.matrix(rmovMF(10, rep(0, d))) # uniform rows on the sphere
  set.seed(12)
  lp <- log_marginal_cpp(x, theta, c(1, 1), nu, 20000L)

  # trapezoid reference over tau2 in (0, 1): Dir(1, 1) is uniform
  t <- seq(1e-6, 1 - 1e-6, length.out = 4001)
  w <- rep(diff(t)[1], length(t))
  w[1] <- w[1] / 2
  w[length(w)] <- w[length(w)] / 2
  lp_ref <- vapply(
    seq_len(nrow(x)),
    function(i) {
      th <- cbind(1 - t, t) %*% theta
      kb <- sqrt(rowSums(th^2))
      ker <- as.numeric(x[i, ] %*% t(th)) -
        vapply(kb, function(k) lH_cpp(k, nu), numeric(1))
      m <- max(ker)
      m + log(sum(w * exp(ker - m)))
    },
    numeric(1)
  )

  expect_equal(mean(lp), mean(lp_ref), tolerance = 0.02)
})

test_that("log_marginal_cpp validates its inputs", {
  set.seed(21)
  x <- as.matrix(rmovMF(5, rep(0, 3))) # 5 x 3
  expect_error(log_marginal_cpp(x, matrix(1, 1, 3), 1, 0.5, S = 0L), "S")
  expect_error(
    log_marginal_cpp(x, matrix(1, 1, 3), -1, 0.5, S = 10L),
    "positive"
  )
  expect_error(
    log_marginal_cpp(x, matrix(1, 2, 3), 1, 0.5, S = 10L),
    "length"
  )
  expect_error(
    log_marginal_cpp(x, matrix(1, 1, 4), 1, 0.5, S = 10L),
    "incompatible dimensions"
  )
})

# ---------------------------------------------------------------------------
# RNG sandbox
# ---------------------------------------------------------------------------

test_that("marginal evaluation is RNG-sandboxed (ambient stream untouched)", {
  set.seed(41)
  x <- rbind(rmovMF(20, c(4, 0, 0)), rmovMF(20, c(0, 4, 0)))
  fit <- PMvMF(x, G = 2, control = control_PMvMF(nstart = 1), verbose = FALSE)

  set.seed(99)
  a <- rnorm(5)
  set.seed(99)
  invisible(.log_marginal_scored(x, fit, S = 200L, mc_seed = 7))
  b <- rnorm(5)
  expect_identical(a, b)

  # and the draws themselves are seed-controlled
  l1 <- .log_marginal_scored(x, fit, S = 200L, mc_seed = 7)
  l2 <- .log_marginal_scored(x, fit, S = 200L, mc_seed = 7)
  l3 <- .log_marginal_scored(x, fit, S = 200L, mc_seed = 8)
  expect_identical(l1, l2)
  expect_false(identical(l1, l3))
})

# ---------------------------------------------------------------------------
# cv_PMvMF: metric plumbing, backward compatibility, selection
# ---------------------------------------------------------------------------

test_that("default metric = 'celbo' keeps current behaviour and structure", {
  set.seed(31)
  x <- rbind(rmovMF(30, c(4, 0, 0)), rmovMF(30, c(0, 4, 0)))
  cv <- cv_PMvMF(x, G = 1:3, lambda_seq = c(0.01, 0.1), nfolds = 3, seed = 3)
  expect_identical(cv$metric, "celbo")
  expect_equal(cv$cv_results$mean_score, cv$cv_results$mean_celbo)
  expect_equal(cv$cv_results$se_score, cv$cv_results$se_celbo)
  expect_true(all(is.na(cv$cv_results$mean_marglik)))
  expect_true(all(is.na(cv$celbo_folds$marglik)))
  expect_equal(cv$G_best, 2)
  expect_error(
    cv_PMvMF(x, G = 2, lambda_seq = 0.1, metric = "bogus"),
    "should be one of"
  )
})

test_that("metric = 'marglik' selects on the marginal score; fold fits unchanged", {
  set.seed(31)
  x <- rbind(rmovMF(30, c(4, 0, 0)), rmovMF(30, c(0, 4, 0)))
  cv_c <- cv_PMvMF(x, G = 1:3, lambda_seq = c(0.01, 0.1), nfolds = 3, seed = 3)
  cv_m <- cv_PMvMF(
    x,
    G = 1:3,
    lambda_seq = c(0.01, 0.1),
    nfolds = 3,
    seed = 3,
    metric = "marglik",
    mc_samples = 2000L
  )

  # sandbox proof: identical RNG stream -> identical fits -> identical cELBO
  expect_identical(cv_c$celbo_folds$celbo, cv_m$celbo_folds$celbo)
  expect_identical(cv_c$G_best, cv_m$G_best) # both 2 on this easy data
  expect_identical(cv_m$metric, "marglik")
  expect_false(isTRUE(all.equal(
    cv_m$cv_results$mean_score,
    cv_m$cv_results$mean_celbo
  ))) # per-obs scale differs from fold totals
  expect_equal(cv_m$cv_results$mean_score, cv_m$cv_results$mean_marglik)
  expect_false(all(is.na(cv_m$celbo_folds$marglik)))
  expect_output(print(cv_m), "Metric: marglik")
})

test_that("marglik runs are reproducible; mc_seed changes draws, not fits", {
  set.seed(41)
  x <- rbind(rmovMF(20, c(4, 0, 0)), rmovMF(20, c(0, 4, 0)))
  base_args <- list(G = 2, lambda_seq = c(0.01, 0.1), nfolds = 3, seed = 5)

  m1 <- do.call(
    cv_PMvMF,
    c(
      list(x),
      base_args,
      list(metric = "marglik", mc_samples = 500L)
    )
  )
  m2 <- do.call(
    cv_PMvMF,
    c(
      list(x),
      base_args,
      list(metric = "marglik", mc_samples = 500L)
    )
  )
  expect_identical(
    m1$cv_results$mean_marglik,
    m2$cv_results$mean_marglik
  )

  m3 <- do.call(
    cv_PMvMF,
    c(
      list(x),
      base_args,
      list(metric = "marglik", mc_samples = 500L, mc_seed = 1L)
    )
  )
  # same fold fits, different MC draws
  expect_identical(m1$celbo_folds$celbo, m3$celbo_folds$celbo)
  expect_false(identical(
    m1$cv_results$mean_marglik,
    m3$cv_results$mean_marglik
  ))
  expect_equal(
    m1$cv_results$mean_marglik,
    m3$cv_results$mean_marglik,
    tolerance = 0.05
  )

  expect_error(
    cv_PMvMF(x, G = 2, lambda_seq = 0.1, metric = "marglik", mc_samples = 0L),
    "positive integer"
  )
})
