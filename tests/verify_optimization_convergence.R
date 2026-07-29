# Verify that optimization differences are due to convergence paths, not errors
# by checking that both implementations reach similar objective values

library(PMvMF)

# Access C++ functions
e_step_all_cpp <- PMvMF:::e_step_all_cpp
m_step_cpp <- PMvMF:::m_step_cpp

set.seed(123)

# Test parameters
n <- 5
d <- 5
G <- 3
nu <- d / 2 - 1

# Generate test data
x <- matrix(rnorm(n * d), n, d)
x <- t(apply(x, 1, function(row) row / sqrt(sum(row^2))))

theta <- matrix(rnorm(G * d), G, d)
gamma_init <- matrix(runif(n * G, 1, 10), n, G)
alpha <- runif(G, 0.5, 2)

cat("=== Verifying E-step Convergence ===\n\n")

for (delta_order in c(1, 2)) {
  cat(sprintf("Delta order: %d\n", delta_order))

  # Run both implementations
  gamma_cpp <- e_step_all_cpp(
    x,
    theta,
    gamma_init,
    alpha,
    nu,
    delta_order,
    maxiter = 100,
    reltol = 1e-6
  )
  gamma_r <- PMvMF:::.e_step_all_R(
    x,
    theta,
    gamma_init,
    alpha,
    nu,
    delta_order,
    maxiter = 100,
    reltol = 1e-6
  )

  # Compute objective values for each observation
  cat("Observation | C++ Obj Value | R Obj Value  | Difference\n")
  cat("----------------------------------------------------\n")

  for (i in seq_len(n)) {
    z_cpp <- log(gamma_cpp[i, ] + 1e-300)
    z_r <- log(gamma_r[i, ] + 1e-300)

    obj_cpp <- PMvMF:::gamma_objective_cpp(
      z_cpp,
      x[i, ],
      theta,
      alpha,
      nu,
      delta_order
    )
    obj_r <- PMvMF:::gamma_objective_cpp(
      z_r,
      x[i, ],
      theta,
      alpha,
      nu,
      delta_order
    )

    diff <- abs(obj_cpp - obj_r)
    cat(sprintf(
      "     %d      | %12.6f  | %12.6f | %.2e\n",
      i,
      obj_cpp,
      obj_r,
      diff
    ))
  }
  cat("\n")
}

cat("=== Verifying M-step Convergence ===\n\n")

tau_bar <- gamma_init / rowSums(gamma_init)

for (delta_order in c(1L, 2L)) {
  for (lambda in c(0, 0.1)) {
    cat(sprintf("Delta order: %d, Lambda: %.1f\n", delta_order, lambda))

    # Run both implementations
    theta_cpp <- m_step_cpp(
      x,
      tau_bar,
      theta,
      nu,
      lambda,
      delta_order,
      gamma_init,
      maxiter = 100,
      reltol = 1e-6
    )
    theta_r <- PMvMF:::.m_step_R(
      x,
      tau_bar,
      theta,
      nu,
      lambda,
      delta_order,
      gamma_init,
      maxiter = 100,
      reltol = 1e-6
    )

    # Flatten and compute objectives
    theta_vec_cpp <- as.vector(t(theta_cpp))
    theta_vec_r <- as.vector(t(theta_r))

    obj_cpp <- PMvMF:::m_step_objective_cpp(
      theta_vec_cpp,
      x,
      tau_bar,
      G,
      d,
      nu,
      lambda,
      delta_order,
      gamma_init
    )
    obj_r <- PMvMF:::m_step_objective_cpp(
      theta_vec_r,
      x,
      tau_bar,
      G,
      d,
      nu,
      lambda,
      delta_order,
      gamma_init
    )

    cat(sprintf("C++ objective:  %12.6f\n", obj_cpp))
    cat(sprintf("R objective:    %12.6f\n", obj_r))
    cat(sprintf("Difference:     %.2e\n", abs(obj_cpp - obj_r)))
    cat(sprintf("Parameter diff: %.2e\n\n", max(abs(theta_cpp - theta_r))))
  }
}

cat("=== Conclusion ===\n")
cat(
  "If objective values are similar (differences < 1e-4), then the parameter\n"
)
cat(
  "differences are due to different convergence paths in BFGS, which is expected\n"
)
cat(
  "and acceptable. Both implementations are finding local minima successfully.\n"
)
