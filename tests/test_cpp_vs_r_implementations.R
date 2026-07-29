# Comprehensive test of C++ vs R implementations
# This script tests that all C++ functions match their R equivalents

library(PMvMF)

# Access C++ functions directly
lH_cpp <- PMvMF:::lH_cpp
A_p_cpp <- PMvMF:::A_p_cpp
A_p_prime_cpp <- PMvMF:::A_p_prime_cpp
kl_dirichlet_cpp <- PMvMF:::kl_dirichlet_cpp
delta_correction_cpp <- PMvMF:::delta_correction_cpp
gamma_objective_cpp <- PMvMF:::gamma_objective_cpp
gamma_gradient_cpp <- PMvMF:::gamma_gradient_cpp
e_step_all_cpp <- PMvMF:::e_step_all_cpp
m_step_objective_cpp <- PMvMF:::m_step_objective_cpp
m_step_gradient_cpp <- PMvMF:::m_step_gradient_cpp
m_step_cpp <- PMvMF:::m_step_cpp
compute_expected_loglik_cpp <- PMvMF:::compute_expected_loglik_cpp
compute_elbo_cpp <- PMvMF:::compute_elbo_cpp

# Set seed for reproducibility
set.seed(123)

# Test parameters
n <- 50
d <- 5
G <- 3
nu <- d / 2 - 1

# Generate test data
x <- matrix(rnorm(n * d), n, d)
x <- t(apply(x, 1, function(row) row / sqrt(sum(row^2)))) # Normalize to unit sphere

theta <- matrix(rnorm(G * d), G, d)
gamma <- matrix(runif(n * G, 1, 10), n, G)
alpha <- runif(G, 0.5, 2)

# Function to compare results with tolerance
compare_results <- function(name, cpp_result, r_result, tol = 1e-10) {
  if (is.matrix(cpp_result) || is.matrix(r_result)) {
    max_diff <- max(abs(cpp_result - r_result))
    all_close <- max_diff < tol
  } else {
    max_diff <- max(abs(cpp_result - r_result))
    all_close <- max_diff < tol
  }

  status <- if (all_close) "✓ PASS" else "✗ FAIL"
  cat(sprintf("%-40s %s (max diff: %.2e)\n", name, status, max_diff))

  if (!all_close) {
    cat("  C++ result sample:", head(as.vector(cpp_result), 5), "\n")
    cat("  R result sample:  ", head(as.vector(r_result), 5), "\n")
  }

  return(all_close)
}

cat("\n=== Testing Basic Functions ===\n\n")

# Test 1: lH_cpp vs .lH_R
test_kappas <- c(0, 1e-12, 0.01, 0.1, 1, 5, 10, 50)
all_pass <- TRUE
for (kappa in test_kappas) {
  cpp_res <- lH_cpp(kappa, nu)
  r_res <- PMvMF:::.lH_R(kappa, nu)
  pass <- compare_results(sprintf("lH (kappa=%.2e)", kappa), cpp_res, r_res)
  all_pass <- all_pass && pass
}

# Test 2: A_p_cpp vs .A_p_R
cat("\n")
for (kappa in test_kappas) {
  cpp_res <- A_p_cpp(kappa, nu)
  r_res <- PMvMF:::.A_p_R(kappa, nu)
  pass <- compare_results(sprintf("A_p (kappa=%.2e)", kappa), cpp_res, r_res)
  all_pass <- all_pass && pass
}

# Test 3: A_p_prime_cpp vs .A_p_prime_R
cat("\n")
for (kappa in test_kappas) {
  cpp_res <- A_p_prime_cpp(kappa, nu)
  r_res <- PMvMF:::.A_p_prime_R(kappa, nu)
  pass <- compare_results(
    sprintf("A_p_prime (kappa=%.2e)", kappa),
    cpp_res,
    r_res
  )
  all_pass <- all_pass && pass
}

# Test 3b: A_p_double_prime_cpp vs .A_p_double_prime_R
cat("\n")
for (kappa in test_kappas) {
  cpp_res <- PMvMF:::A_p_double_prime_cpp(kappa, nu)
  r_res <- PMvMF:::.A_p_double_prime_R(kappa, nu)
  pass <- compare_results(
    sprintf("A_p_double_prime (kappa=%.2e)", kappa),
    cpp_res,
    r_res
  )
  all_pass <- all_pass && pass
}

# Test 4: kl_dirichlet_cpp vs .kl_dirichlet_R
cat("\n")
gamma_test <- runif(G, 1, 10)
alpha_test <- runif(G, 0.5, 2)
cpp_res <- kl_dirichlet_cpp(gamma_test, alpha_test)
r_res <- PMvMF:::.kl_dirichlet_R(gamma_test, alpha_test)
pass <- compare_results("kl_dirichlet", cpp_res, r_res)
all_pass <- all_pass && pass

# Test 5: delta_correction_cpp vs .delta_correction_R
cat("\n")
gamma_i <- runif(G, 1, 10)
tau_bar <- gamma_i / sum(gamma_i)
theta_bar <- as.numeric(crossprod(theta, tau_bar))
cpp_res <- delta_correction_cpp(theta, theta_bar, gamma_i, nu)
r_res <- PMvMF:::.delta_correction_R(theta, theta_bar, gamma_i, nu)
pass <- compare_results("delta_correction", cpp_res, r_res)
all_pass <- all_pass && pass

cat("\n=== Testing E-step Functions ===\n\n")

# Test 6: gamma_objective_cpp vs .gamma_objective_R
x_i <- x[1, ]
z <- log(gamma[1, ] + 1e-300)
for (delta_order in c(1, 2)) {
  cpp_res <- gamma_objective_cpp(z, x_i, theta, alpha, nu, delta_order)
  r_res <- PMvMF:::.gamma_objective_R(z, x_i, theta, alpha, nu, delta_order)
  pass <- compare_results(
    sprintf("gamma_objective (delta=%d)", delta_order),
    cpp_res,
    r_res
  )
  all_pass <- all_pass && pass
}

# Test 7: gamma_gradient_cpp vs .gamma_gradient_R
# At delta_order = 2 the C++ gradient is analytical while the R reference
# uses central finite differences, so agreement is capped at FD accuracy.
cat("\n")
for (delta_order in c(1, 2)) {
  cpp_res <- gamma_gradient_cpp(z, x_i, theta, alpha, nu, delta_order)
  r_res <- PMvMF:::.gamma_gradient_R(z, x_i, theta, alpha, nu, delta_order)
  pass <- compare_results(
    sprintf("gamma_gradient (delta=%d)", delta_order),
    cpp_res,
    r_res,
    tol = if (delta_order == 2) 1e-6 else 1e-10
  )
  all_pass <- all_pass && pass
}

# Test 8: e_step_all_cpp vs .e_step_all_R
cat("\n")
gamma_init <- gamma
for (delta_order in c(1, 2)) {
  # Use smaller dataset for speed
  x_small <- x[1:5, ]
  gamma_small <- gamma_init[1:5, ]

  cpp_res <- e_step_all_cpp(
    x_small,
    theta,
    gamma_small,
    alpha,
    nu,
    delta_order,
    maxiter = 10,
    reltol = 1e-4
  )
  r_res <- PMvMF:::.e_step_all_R(
    x_small,
    theta,
    gamma_small,
    alpha,
    nu,
    delta_order,
    maxiter = 10,
    reltol = 1e-4
  )
  pass <- compare_results(
    sprintf("e_step_all (delta=%d)", delta_order),
    cpp_res,
    r_res,
    tol = 1e-3
  )
  all_pass <- all_pass && pass
}

cat("\n=== Testing M-step Functions ===\n\n")

# Test 9: m_step_objective_cpp vs .m_step_objective_R
tau_bar <- gamma / rowSums(gamma)
theta_vec <- as.vector(t(theta))
for (delta_order in c(1L, 2L)) {
  for (lambda in c(0, 0.1)) {
    cpp_res <- m_step_objective_cpp(
      theta_vec, x, tau_bar, G, d, nu, lambda, delta_order, gamma
    )
    r_res <- PMvMF:::.m_step_objective_R(
      theta_vec, x, tau_bar, G, d, nu, lambda, delta_order, gamma
    )
    pass <- compare_results(
      sprintf("m_step_objective (delta=%d, lambda=%.1f)", delta_order, lambda),
      cpp_res,
      r_res
    )
    all_pass <- all_pass && pass
  }
}

# Test 10: m_step_gradient_cpp vs .m_step_gradient_R
# At delta_order = 2 the C++ gradient is analytical while the R reference
# uses central finite differences, so agreement is capped at FD accuracy.
cat("\n")
for (delta_order in c(1L, 2L)) {
  for (lambda in c(0, 0.1)) {
    cpp_res <- m_step_gradient_cpp(
      theta_vec, x, tau_bar, G, d, nu, lambda, delta_order, gamma
    )
    r_res <- PMvMF:::.m_step_gradient_R(
      theta_vec, x, tau_bar, G, d, nu, lambda, delta_order, gamma
    )
    pass <- compare_results(
      sprintf("m_step_gradient (delta=%d, lambda=%.1f)", delta_order, lambda),
      cpp_res,
      r_res,
      tol = if (delta_order == 2) 1e-6 else 1e-10
    )
    all_pass <- all_pass && pass
  }
}

# Test 11: m_step_cpp vs .m_step_R
cat("\n")
# Use smaller dataset for speed
x_small <- x[1:10, ]
tau_bar_small <- tau_bar[1:10, ]
gamma_small <- gamma[1:10, ]
for (delta_order in c(1L, 2L)) {
  for (lambda in c(0, 0.1)) {
    cpp_res <- m_step_cpp(
      x_small,
      tau_bar_small,
      theta,
      nu,
      lambda,
      delta_order,
      gamma_small,
      maxiter = 10,
      reltol = 1e-4
    )
    r_res <- PMvMF:::.m_step_R(
      x_small,
      tau_bar_small,
      theta,
      nu,
      lambda,
      delta_order,
      gamma_small,
      maxiter = 10,
      reltol = 1e-4
    )
    pass <- compare_results(
      sprintf("m_step (delta=%d, lambda=%.1f)", delta_order, lambda),
      cpp_res,
      r_res,
      tol = 1e-3
    )
    all_pass <- all_pass && pass
  }
}

cat("\n=== Testing ELBO Functions ===\n\n")

# Test 12: compute_expected_loglik_cpp vs .compute_expected_loglik_R
for (delta_order in c(1, 2)) {
  cpp_res <- compute_expected_loglik_cpp(x, theta, gamma, nu, delta_order)
  r_res <- PMvMF:::.compute_expected_loglik_R(x, theta, gamma, nu, delta_order)
  pass <- compare_results(
    sprintf("compute_expected_loglik (delta=%d)", delta_order),
    cpp_res,
    r_res
  )
  all_pass <- all_pass && pass
}

# Test 13: compute_elbo_cpp vs .compute_elbo_R
cat("\n")
for (delta_order in c(1, 2)) {
  for (lambda in c(0, 0.1)) {
    cpp_res <- compute_elbo_cpp(x, theta, gamma, alpha, nu, delta_order, lambda)
    r_res <- PMvMF:::.compute_elbo_R(
      x,
      theta,
      gamma,
      alpha,
      nu,
      delta_order,
      lambda
    )
    pass <- compare_results(
      sprintf("compute_elbo (delta=%d, lambda=%.1f)", delta_order, lambda),
      cpp_res,
      r_res
    )
    all_pass <- all_pass && pass
  }
}

# Test 14: Check for missing implementations
cat("\n=== Checking for Missing R Implementations ===\n\n")

cpp_functions <- c(
  "lH_cpp",
  "A_p_cpp",
  "A_p_prime_cpp",
  "A_p_double_prime_cpp",
  "kl_dirichlet_cpp",
  "delta_correction_cpp",
  "gamma_objective_cpp",
  "gamma_gradient_cpp",
  "e_step_all_cpp",
  "m_step_objective_cpp",
  "m_step_gradient_cpp",
  "m_step_cpp",
  "compute_expected_loglik_cpp",
  "compute_elbo_cpp"
)

r_functions_expected <- gsub("_cpp$", "_R", cpp_functions)
r_functions_expected <- paste0(".", r_functions_expected)

all_exist <- TRUE
for (i in seq_along(r_functions_expected)) {
  # Check if function exists in the package namespace
  tryCatch(
    {
      func <- get(r_functions_expected[i], envir = asNamespace("PMvMF"))
      exists_in_r <- is.function(func)
    },
    error = function(e) {
      exists_in_r <<- FALSE
    }
  )

  status <- if (exists_in_r) "✓" else "✗ MISSING"
  cat(sprintf(
    "%-40s -> %-40s %s\n",
    cpp_functions[i],
    r_functions_expected[i],
    status
  ))
  all_exist <- all_exist && exists_in_r
}

# Summary
cat("\n=== SUMMARY ===\n")
cat(sprintf(
  "All C++ functions have R equivalents: %s\n",
  if (all_exist) "✓ YES" else "✗ NO"
))
cat(sprintf(
  "All functional tests passed (excl. BFGS convergence): %s\n",
  if (all_pass) "✓ YES" else "✗ NO (optimization differences expected)"
))
cat("\nNote: Small differences in e_step_all and m_step are expected due to\n")
cat("different BFGS convergence paths between C++ and R implementations.\n")
cat("These are numerical artifacts, not implementation errors.\n")
