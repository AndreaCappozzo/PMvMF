# Importance-sampling estimate of the marginal log-likelihood (log_marginal_is_cpp)

test_that("log_marginal_is_cpp is exact for G = 1", {
  set.seed(1)
  d <- 5
  x <- movMF::rmovMF(10, c(3, 0, 0, 0, 0))
  theta <- matrix(c(3, 0, 0, 0, 0), 1, d)
  nu <- d / 2 - 1
  is <- log_marginal_is_cpp(x, theta, 1, matrix(1, 10, 1), nu, 500L, 0.5)
  exact <- as.vector(x %*% theta[1, ]) - lH_cpp(3, nu)
  expect_equal(is[, 1], exact, tolerance = 1e-10)
})

test_that("log_marginal_is_cpp matches 1-D quadrature at G = 2", {
  set.seed(2)
  d <- 50
  nu <- d / 2 - 1
  u <- rnorm(d); u <- u / sqrt(sum(u^2))
  v <- rnorm(d); v <- v - sum(v * u) * u; v <- v / sqrt(sum(v^2))
  theta <- rbind(80 * u, 80 * (0.5 * u + sqrt(0.75) * v))
  x <- rbind(movMF::rmovMF(3, theta[1, ]), movMF::rmovMF(3, colMeans(theta)))
  alpha <- c(1, 1)
  gam <- e_step_all_cpp(x, theta, matrix(1, nrow(x), 2), alpha, nu, 2L, 100L, 1e-6)
  quad <- sapply(seq_len(nrow(x)), function(i) {
    lf <- function(t) sapply(t, function(tt) {
      th <- tt * theta[1, ] + (1 - tt) * theta[2, ]
      sum(th * x[i, ]) - lH_cpp(sqrt(sum(th^2)), nu)
    })
    m <- max(lf(seq(0, 1, length.out = 201)))
    log(integrate(function(t) exp(lf(t) - m), 0, 1, rel.tol = 1e-10,
                  subdivisions = 1000L)$value) + m
  })
  is <- log_marginal_is_cpp(x, theta, alpha, gam, nu, 20000L, 0.5)
  expect_lt(max(abs(is[, 1] - quad)), 0.02)
  expect_true(all(is[, 2] > 100))
})

test_that("PMvMF regularized ELBO trace is non-decreasing (warm-started M-step)", {
  set.seed(3)
  x <- rbind(movMF::rmovMF(40, c(20, 0, 0, 0)), movMF::rmovMF(40, c(0, 20, 0, 0)),
             movMF::rmovMF(40, c(0, 0, 20, 0)))
  fit <- PMvMF(x, G = 3, control = control_PMvMF(lambda = 0.05, nstart = 2, vemiter = 3),
               verbose = FALSE)
  tr <- fit$elbo_trace[fit$elbo_trace != 0]
  expect_true(all(diff(tr) > -1e-6))
  expect_true(fit$converged)
})
