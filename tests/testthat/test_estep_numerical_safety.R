# =============================================================================
# Regression tests for E-step numerical safety (KL guard + step cap)
# =============================================================================
# These tests verify the fixes for a CV-ELBO failure caused by numerical
# instability in the E-step:
#   1. kl_dirichlet_cpp returns +Inf (not garbage) for huge gamma
#   2. e_step_all_cpp produces well-behaved gamma from a cold start
#      even when the BFGS direction would previously explode
# =============================================================================

library(testthat)
library(PMvMF)
library(movMF)

# =============================================================================
# Test 1: KL guard — kl_dirichlet_cpp returns +Inf for huge gamma
# =============================================================================

test_that("kl_dirichlet_cpp returns +Inf for gamma causing catastrophic cancellation", {
  skip_on_cran()

  # gamma = exp(z) with z from the markdown's accepted garbage trial point
  z <- c(20.6, 121.5, 16.1, 270.0, -18.5, 131.1)
  gamma_huge <- exp(z)
  alpha <- rep(1, 6)

  kl <- kl_dirichlet_cpp(gamma_huge, alpha)

  # On the old code, kl would be a finite but hugely negative value (~ -2.3e59).
  # On the fixed code, the guard returns +Inf because KL < 0 is impossible.
  expect_true(is.infinite(kl))
  expect_true(kl > 0) # +Inf, not -Inf
})

# =============================================================================
# Test 2: KL guard does not trigger for valid (clamped) gamma values
# =============================================================================

test_that("kl_dirichlet_cpp returns finite positive KL for clamped gamma", {
  skip_on_cran()

  # gamma at the clamp boundaries [1e-10, 1e6] — these are the values that
  # compute_elbo_cpp would evaluate. The KL is large but finite and positive.
  gamma_clamped <- c(1e6, 1e6, 1e6, 1e6, 1e-10, 1e6)
  alpha <- rep(1, 6)

  kl <- kl_dirichlet_cpp(gamma_clamped, alpha)

  expect_true(is.finite(kl))
  expect_true(kl > 0)
  # Should be approximately 1e10 (one clamped component at 1e-10)
  expect_equal(kl, 1e10, tolerance = 1e-3)
})

# =============================================================================
# Test 3: KL guard allows small negative values from rounding
# =============================================================================

test_that("kl_dirichlet_cpp allows tiny negative KL from floating-point rounding", {
  skip_on_cran()

  # When gamma == alpha, KL = 0. Rounding can make it slightly negative.
  gamma <- rep(1, 4)
  alpha <- rep(1, 4)

  kl <- kl_dirichlet_cpp(gamma, alpha)

  expect_true(is.finite(kl))
  expect_true(abs(kl) < 1e-6)
})

# =============================================================================
# Test 4: E-step cold start produces bounded gamma for high-dim, low-lambda
# =============================================================================

test_that("e_step_all_cpp cold start produces bounded gamma (no clamp collapse)", {
  skip_on_cran()

  set.seed(7331)

  # Create a scenario that triggers the BFGS explosion: high dimension,
  # multiple components, large kappa (simulating low lambda), cold start
  # from gamma = alpha = 1.
  d <- 50
  G <- 4

  # Well-separated components with large kappa (as in low-lambda fits)
  mu <- matrix(0, nrow = G, ncol = d)
  mu[1, 1] <- 1
  mu[2, 2] <- 1
  mu[3, 3] <- 1
  mu[4, 4] <- 1
  kappa <- c(200, 200, 200, 200) # large kappa (low lambda)
  theta <- mu * kappa # G x d

  # Generate a few held-out observations
  n_new <- 10
  x <- matrix(0, nrow = n_new, ncol = d)
  for (i in 1:n_new) {
    x[i, ] <- rmovMF(1, theta[1 + (i %% G), ])
  }
  x <- x / sqrt(rowSums(x^2))

  # Cold start: gamma = alpha = 1 (as in predict.PMvMF)
  alpha <- rep(1, G)
  gamma_init <- matrix(rep(alpha, each = n_new), nrow = n_new, ncol = G)
  nu <- d / 2 - 1

  gamma_new <- e_step_all_cpp(
    x = x,
    theta = theta,
    gamma_init = gamma_init,
    alpha = alpha,
    nu = nu,
    delta_order = 2L,
    maxiter = 100L,
    reltol = 1e-6
  )

  # On the old code, some gamma values would be at the clamp boundaries
  # (1e-10 or 1e6), indicating the BFGS accepted a garbage step.
  # On the fixed code, gamma should be in a reasonable range.
  expect_true(all(is.finite(as.vector(gamma_new))))

  # No gamma should be at the lower clamp (1e-10) — that's the fingerprint
  # of the bug. With the fix, all gamma should be well above 1e-10.
  expect_true(all(gamma_new > 1e-8), info = paste("Min gamma:", min(gamma_new)))

  # No gamma should be at the upper clamp (1e6) either.
  expect_true(all(gamma_new < 1e5), info = paste("Max gamma:", max(gamma_new)))
})

# =============================================================================
# Test 5: Held-out cELBO is finite and not hugely negative after fix
# =============================================================================

test_that("predict on held-out data gives finite cELBO (no -1e10 values)", {
  skip_on_cran()

  set.seed(8424)

  d <- 30
  G <- 4

  # Generate training data
  mu <- matrix(0, nrow = G, ncol = d)
  mu[1, 1] <- 1
  mu[2, 2] <- 1
  mu[3, 3] <- 1
  mu[4, 4] <- 1
  kappa <- c(100, 100, 100, 100)
  theta_true <- mu * kappa
  alpha <- rep(1, G)

  n_train <- 100
  n_test <- 20
  tau_train <- MCMCpack::rdirichlet(n_train, alpha)
  theta_i_train <- tau_train %*% theta_true
  x_train <- matrix(0, nrow = n_train, ncol = d)
  for (i in 1:n_train) {
    x_train[i, ] <- rmovMF(1, theta_i_train[i, ])
  }
  x_train <- x_train / sqrt(rowSums(x_train^2))

  # Fit with low lambda (the regime where the bug manifests)
  fit <- PMvMF(
    x_train,
    G = G,
    control = control_PMvMF(
      lambda = 0.001,
      alpha = alpha,
      nstart = 3,
      delta_order = 2
    ),
    verbose = FALSE
  )

  # Generate test data
  tau_test <- MCMCpack::rdirichlet(n_test, alpha)
  theta_i_test <- tau_test %*% theta_true
  x_test <- matrix(0, nrow = n_test, ncol = d)
  for (i in 1:n_test) {
    x_test[i, ] <- rmovMF(1, theta_i_test[i, ])
  }
  x_test <- x_test / sqrt(rowSums(x_test^2))

  # Predict on held-out data (cold start — the path that was buggy)
  pred <- predict(fit, newdata = x_test)

  # Compute held-out cELBO (unpenalized)
  theta_Gxd <- t(fit$parameters$theta)
  nu <- d / 2 - 1
  celbo <- compute_elbo_cpp(
    x = x_test,
    theta = theta_Gxd,
    gamma = pred$gamma,
    alpha = fit$parameters$alpha,
    nu = nu,
    delta_order = as.integer(fit$control$delta_order),
    lambda = 0
  )

  # On the old code, celbo could be ~ -1e10 or worse.
  # On the fixed code, it should be a reasonable finite value.
  expect_true(is.finite(celbo))
  expect_true(celbo > -1e6, info = paste("cELBO:", celbo))
})
