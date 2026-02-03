// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>

using namespace Rcpp;
using namespace arma;

// Forward declarations
double lH_cpp(double kappa, double nu);
double A_p_cpp(double kappa, double nu);
double A_p_prime_cpp(double kappa, double nu);

//' Compute log of the normalizing constant H(kappa) for vMF
//' 
//' This computes log(0F1(nu+1; kappa^2/4)), matching the convention used by movMF:::lH.
//' The relationship to the Bessel function is:
//' 0F1(nu+1; kappa^2/4) = Gamma(nu+1) * (2/kappa)^nu * I_nu(kappa)
//' 
//' This uses the scaled Bessel function for numerical stability.
//' @param kappa Concentration parameter
//' @param nu Order parameter (d/2 - 1)
//' @return log H(kappa) matching movMF:::lH convention
// [[Rcpp::export]]
double lH_cpp(double kappa, double nu) {
  if (kappa < 1e-10) {
    // For kappa -> 0, 0F1(nu+1; 0) = 1, so log(0F1) = 0
    return 0.0;
  }
  
  // Use scaled Bessel function: besselI(x, nu, scaled=TRUE) = exp(-|x|) * I_nu(x)
  // So I_nu(kappa) = exp(kappa) * besselI_scaled(kappa, nu)
  // log I_nu(kappa) = kappa + log(besselI_scaled(kappa, nu))
  double log_bessel_scaled = std::log(R::bessel_i(kappa, nu, 2)); // 2 = exponentially scaled
  double log_bessel = kappa + log_bessel_scaled;
  
  // log(0F1(nu+1; kappa^2/4)) = lgamma(nu+1) + nu*log(2) - nu*log(kappa) + log(I_nu(kappa))
  return std::lgamma(nu + 1.0) + nu * std::log(2.0) - nu * std::log(kappa) + log_bessel;
}

//' Compute A_p(kappa) = I_{nu+1}(kappa) / I_nu(kappa)
//' 
//' This is the mean resultant length function, the derivative of log H w.r.t. kappa.
//' Also known as A'(kappa) in the VEM derivation.
//' @param kappa Concentration parameter
//' @param nu Order parameter (d/2 - 1)
//' @return A_p(kappa)
// [[Rcpp::export]]
double A_p_cpp(double kappa, double nu) {
  if (kappa < 1e-10) {
    return 0.0;
  }
  
  // Use scaled Bessel functions for numerical stability
  double bessel_nu_scaled = R::bessel_i(kappa, nu, 2);
  double bessel_nup1_scaled = R::bessel_i(kappa, nu + 1.0, 2);
  
  if (bessel_nu_scaled < 1e-300) {
    return 1.0; // For very large kappa, A_p -> 1
  }
  
  return bessel_nup1_scaled / bessel_nu_scaled;
}

//' Compute derivative of A_p(kappa)
//' 
//' A''(kappa) = 1 - A_p^2 - (2*nu + 1)/kappa * A_p
//' This is used in the second-order delta-method correction.
//' @param kappa Concentration parameter
//' @param nu Order parameter (d/2 - 1)
//' @return A''(kappa)
// [[Rcpp::export]]
double A_p_prime_cpp(double kappa, double nu) {
  if (kappa < 1e-10) {
    return 1.0 / (2.0 * nu + 3.0);  // Limiting value as kappa -> 0
  }
  
  double A_p = A_p_cpp(kappa, nu);
  double d = 2.0 * (nu + 1.0);  // dimension p
  
  // A''(kappa) = 1 - A_p^2 - (d-1)/kappa * A_p
  return 1.0 - A_p * A_p - (d - 1.0) / kappa * A_p;
}

//' Compute KL divergence between two Dirichlet distributions
//' 
//' KL(Dir(gamma) || Dir(alpha)) in closed form
//' @param gamma Variational parameters (length G)
//' @param alpha Prior parameters (length G)
//' @return KL divergence (scalar)
// [[Rcpp::export]]
double kl_dirichlet_cpp(const arma::vec& gamma, const arma::vec& alpha) {
  int G = gamma.n_elem;
  double gamma0 = arma::sum(gamma);
  double alpha0 = arma::sum(alpha);
  
  double kl = std::lgamma(gamma0) - std::lgamma(alpha0);
  
  for (int g = 0; g < G; g++) {
    kl += std::lgamma(alpha(g)) - std::lgamma(gamma(g));
    kl += (gamma(g) - alpha(g)) * (R::digamma(gamma(g)) - R::digamma(gamma0));
  }
  
  return kl;
}

//' Compute second-order delta-method correction for expected log-normalizer
//' 
//' Computes (1/2) * tr(nabla^2 f(tau_bar) * Cov_q(tau)) where
//' f(tau) = log H(||theta(tau)||)
//' 
//' @param theta Component canonical parameters (G x d)
//' @param theta_bar Expected blended parameter (length d)
//' @param gamma Variational Dirichlet parameters (length G)
//' @param nu Order parameter (d/2 - 1)
//' @return Correction term (scalar, non-negative)
// [[Rcpp::export]]
double delta_correction_cpp(const arma::mat& theta,
                            const arma::vec& theta_bar,
                            const arma::vec& gamma,
                            double nu) {
  int G = gamma.n_elem;
  double gamma0 = arma::sum(gamma);
  double kappa_bar = arma::norm(theta_bar, 2);
  
  if (kappa_bar < 1e-10) {
    return 0.0;
  }
  
  // Compute A'(kappa) and A''(kappa)
  double A_p = A_p_cpp(kappa_bar, nu);
  double A_pp = A_p_prime_cpp(kappa_bar, nu);
  
  // Mean direction
  arma::vec mu_bar = theta_bar / kappa_bar;
  
  // Compute the Hessian of f(tau) = log H(||theta(tau)||)
  // d^2f / d tau_g d tau_h = theta_g' * nabla^2 A(theta_bar) * theta_h
  // 
  // nabla^2 A(theta) = A''(kappa) * (theta theta') / kappa^2 
  //                  + A'(kappa) * (I/kappa - theta theta'/kappa^3)
  
  // For efficiency, compute the quadratic form directly
  // Hess_{gh} = A''(kappa) * (theta_g' mu_bar)(theta_h' mu_bar)
  //           + A'(kappa)/kappa * (theta_g' theta_h - (theta_g' mu_bar)(theta_h' mu_bar))
  
  // Compute projections: theta_g' mu_bar and theta_g' theta_h
  arma::vec proj_mu(G);
  for (int g = 0; g < G; g++) {
    proj_mu(g) = arma::dot(theta.row(g).t(), mu_bar);
  }
  
  arma::mat theta_prod = theta * theta.t();  // G x G matrix of theta_g' theta_h
  
  // Build Hessian matrix
  arma::mat Hess(G, G);
  double coef1 = A_pp;
  double coef2 = A_p / kappa_bar;
  
  for (int g = 0; g < G; g++) {
    for (int h = 0; h < G; h++) {
      double pm_g = proj_mu(g);
      double pm_h = proj_mu(h);
      Hess(g, h) = coef1 * pm_g * pm_h + coef2 * (theta_prod(g, h) - pm_g * pm_h);
    }
  }
  
  // Dirichlet covariance: Cov(tau_g, tau_h)
  // Cov(tau_g, tau_g) = gamma_g * (gamma0 - gamma_g) / (gamma0^2 * (gamma0 + 1))
  // Cov(tau_g, tau_h) = -gamma_g * gamma_h / (gamma0^2 * (gamma0 + 1))  for g != h
  double denom = gamma0 * gamma0 * (gamma0 + 1.0);
  
  // Compute trace(Hess * Cov)
  double trace_term = 0.0;
  for (int g = 0; g < G; g++) {
    for (int h = 0; h < G; h++) {
      double cov_gh;
      if (g == h) {
        cov_gh = gamma(g) * (gamma0 - gamma(g)) / denom;
      } else {
        cov_gh = -gamma(g) * gamma(h) / denom;
      }
      trace_term += Hess(g, h) * cov_gh;
    }
  }
  
  return 0.5 * trace_term;
}

//' E-step objective function (for minimization)
//' 
//' Computes the negative ELBO contribution for observation i:
//' -[theta_bar' x_i - log H(||theta_bar||) - correction - KL(gamma || alpha)]
//' 
//' @param z Unconstrained parameters (log(gamma))
//' @param x_i Observation vector (length d)
//' @param theta Component canonical parameters (G x d matrix)
//' @param alpha Dirichlet prior parameters (length G)
//' @param nu Order parameter (d/2 - 1)
//' @param delta_order Order of delta approximation (1 or 2)
//' @return Negative ELBO contribution (scalar)
// [[Rcpp::export]]
double gamma_objective_cpp(const arma::vec& z, 
                           const arma::vec& x_i,
                           const arma::mat& theta,
                           const arma::vec& alpha,
                           double nu,
                           int delta_order) {
  int G = z.n_elem;
  
  // Transform z to gamma (gamma = exp(z) to ensure positivity)
  arma::vec gamma_i = arma::exp(z);
  double gamma0 = arma::sum(gamma_i);
  
  // Compute expected tau: tau_bar = gamma / gamma0
  arma::vec tau_bar = gamma_i / gamma0;
  
  // Compute theta_bar = sum_g tau_bar_g * theta_g
  arma::vec theta_bar = theta.t() * tau_bar;  // (d x G) * (G x 1) = d x 1
  double kappa_bar = arma::norm(theta_bar, 2);
  
  // Expected log-likelihood (first-order approximation)
  // E_q[theta(tau)' x] = theta_bar' x
  // E_q[log H(kappa)] ≈ log H(kappa_bar)
  double ll_term = arma::dot(theta_bar, x_i) - lH_cpp(kappa_bar, nu);
  
  // Add second-order correction if requested
  if (delta_order == 2 && kappa_bar > 1e-10) {
    double correction = delta_correction_cpp(theta, theta_bar, gamma_i, nu);
    ll_term -= correction;  // Subtract because correction is positive
  }
  
  // KL divergence term
  double kl_term = kl_dirichlet_cpp(gamma_i, alpha);
  
  // ELBO contribution for observation i
  double elbo_i = ll_term - kl_term;
  
  // Return negative (for minimization)
  return -elbo_i;
}

//' E-step gradient function
//' 
//' Computes the gradient of the negative ELBO w.r.t. z = log(gamma)
//' 
//' @param z Unconstrained parameters (log(gamma))
//' @param x_i Observation vector (length d)
//' @param theta Component canonical parameters (G x d matrix)
//' @param alpha Dirichlet prior parameters (length G)
//' @param nu Order parameter (d/2 - 1)
//' @param delta_order Order of delta approximation (1 or 2)
//' @return Gradient vector (length G)
// [[Rcpp::export]]
arma::vec gamma_gradient_cpp(const arma::vec& z,
                             const arma::vec& x_i,
                             const arma::mat& theta,
                             const arma::vec& alpha,
                             double nu,
                             int delta_order) {
  int G = z.n_elem;
  int d = x_i.n_elem;
  
  // Transform to gamma
  arma::vec gamma_i = arma::exp(z);
  double gamma0 = arma::sum(gamma_i);
  
  // tau_bar and theta_bar
  arma::vec tau_bar = gamma_i / gamma0;
  arma::vec theta_bar = theta.t() * tau_bar;
  double kappa_bar = arma::norm(theta_bar, 2);
  
  // Gradient w.r.t. tau_bar of the expected log-likelihood
  // d/d tau_bar [theta_bar' x - log H(kappa_bar)]
  // = theta_g' (x_i - A_p(kappa_bar) * mu_bar)
  arma::vec grad_ll_tau(G);
  if (kappa_bar > 1e-10) {
    double A_p = A_p_cpp(kappa_bar, nu);
    arma::vec mu_bar = theta_bar / kappa_bar;
    arma::vec residual = x_i - A_p * mu_bar;
    grad_ll_tau = theta * residual;
  } else {
    grad_ll_tau = theta * x_i;
  }
  
  // For delta_order = 2, would need additional gradient terms for the correction
  // This is complex; for now, we use numerical differentiation or first-order only
  // TODO: Implement analytical gradient for second-order correction if needed
  
  // Gradient w.r.t. gamma of tau_bar
  // tau_bar_k = gamma_k / gamma0
  // d tau_bar_k / d gamma_g = (delta_{kg} * gamma0 - gamma_k) / gamma0^2
  //                        = (delta_{kg} - tau_bar_k) / gamma0
  
  // Gradient of LL w.r.t. gamma
  // d LL / d gamma_g = sum_k (d LL / d tau_bar_k) * (d tau_bar_k / d gamma_g)
  //                  = sum_k grad_ll_tau_k * (delta_{kg} - tau_bar_k) / gamma0
  double sum_grad_tau = arma::dot(grad_ll_tau, tau_bar);
  arma::vec grad_ll_gamma = (grad_ll_tau - sum_grad_tau) / gamma0;
  
  // Gradient of KL divergence w.r.t. gamma
  // d KL / d gamma_g = psi(gamma_g) - psi(gamma0) - psi(alpha_g) + psi(alpha0)
  double alpha0 = arma::sum(alpha);
  arma::vec grad_kl_gamma(G);
  double gamma0_minus_alpha0 = gamma0 - alpha0;
  double trigamma_gamma0 = R::trigamma(gamma0);
  for (int g = 0; g < G; g++) {
    grad_kl_gamma(g) = (gamma_i(g) - alpha(g)) * R::trigamma(gamma_i(g))
                     - gamma0_minus_alpha0 * trigamma_gamma0;
  }
  
  // Total gradient w.r.t. gamma
  arma::vec grad_gamma = grad_ll_gamma - grad_kl_gamma;
  
  // Chain rule for z = log(gamma): d f / d z = (d f / d gamma) * gamma
  arma::vec grad_z = grad_gamma % gamma_i;
  
  // Return negative gradient (for minimization)
  return -grad_z;
}

//' E-step: Optimize gamma for all observations using BFGS
//' 
//' This function performs the E-step, optimizing gamma_i for each observation
//' using the BFGS algorithm.
//' 
//' @param x Data matrix (n x d)
//' @param theta Component canonical parameters (G x d)
//' @param gamma_init Initial variational parameters (n x G)
//' @param alpha Dirichlet prior parameters (length G)
//' @param nu Order parameter (d/2 - 1)
//' @param delta_order Order of delta approximation (1 or 2)
//' @param maxiter Maximum iterations for optimization
//' @param reltol Relative tolerance for convergence
//' @return Updated gamma matrix (n x G)
// [[Rcpp::export]]
arma::mat e_step_all_cpp(const arma::mat& x,
                         const arma::mat& theta,
                         const arma::mat& gamma_init,
                         const arma::vec& alpha,
                         double nu,
                         int delta_order,
                         int maxiter = 100,
                         double reltol = 1e-6) {
  int n = x.n_rows;
  int G = theta.n_rows;
  
  arma::mat gamma_new(n, G);
  
  // Optimize each observation independently using BFGS
  for (int i = 0; i < n; i++) {
    arma::vec x_i = x.row(i).t();
    
    // Initialize z = log(gamma)
    arma::vec gamma_i = gamma_init.row(i).t();
    arma::vec z = arma::log(gamma_i + 1e-300);
    
    // Initialize BFGS inverse Hessian approximation as identity
    arma::mat H = arma::eye(G, G);
    
    double f_old = gamma_objective_cpp(z, x_i, theta, alpha, nu, delta_order);
    arma::vec grad_old = gamma_gradient_cpp(z, x_i, theta, alpha, nu, delta_order);
    
    for (int iter = 0; iter < maxiter; iter++) {
      // Check convergence
      double grad_norm = arma::norm(grad_old, 2);
      if (grad_norm < reltol * std::max(1.0, std::abs(f_old))) {
        break;
      }
      
      // BFGS search direction: p = -H * grad
      arma::vec p = -H * grad_old;
      
      // Armijo line search with backtracking
      double step = 1.0;
      double c1 = 1e-4;
      double rho = 0.5;
      int ls_iter = 0;
      double slope = arma::dot(grad_old, p);
      
      // Ensure descent direction
      if (slope >= 0) {
        p = -grad_old;
        slope = -arma::dot(grad_old, grad_old);
        H = arma::eye(G, G);
      }
      
      arma::vec z_new;
      double f_new;
      
      while (ls_iter < 20) {
        z_new = z + step * p;
        f_new = gamma_objective_cpp(z_new, x_i, theta, alpha, nu, delta_order);
        
        if (f_new <= f_old + c1 * step * slope) {
          break;
        }
        step *= rho;
        ls_iter++;
      }
      
      if (ls_iter >= 20) {
        break;
      }
      
      // Compute new gradient
      arma::vec grad_new = gamma_gradient_cpp(z_new, x_i, theta, alpha, nu, delta_order);
      
      // BFGS update
      arma::vec s = z_new - z;
      arma::vec y = grad_new - grad_old;
      double sy = arma::dot(s, y);
      
      if (sy > 1e-10) {
        arma::vec Hy = H * y;
        double yHy = arma::dot(y, Hy);
        H = H + ((sy + yHy) / (sy * sy)) * (s * s.t()) 
              - (1.0 / sy) * (Hy * s.t() + s * Hy.t());
      }
      
      z = z_new;
      f_old = f_new;
      grad_old = grad_new;
    }
    
    // Transform back to gamma with bounds to prevent numerical overflow
    arma::vec gamma_unbounded = arma::exp(z);
    gamma_new.row(i) = arma::clamp(gamma_unbounded, 1e-10, 1e6).t();
  }
  
  return gamma_new;
}

//' M-step objective function (for minimization)
//' 
//' Computes the negative expected log-likelihood portion of ELBO
//' using the plug-in approximation, plus ridge penalty on theta norms.
//' 
//' @param theta_vec Flattened theta parameters (G*d vector, row-major)
//' @param x Data matrix (n x d)
//' @param tau_bar Expected membership weights (n x G)
//' @param G Number of components
//' @param d Number of dimensions
//' @param nu Order parameter (d/2 - 1)
//' @param lambda Ridge penalty coefficient (default 0, no penalty)
//' @return Negative log-likelihood plus penalty (scalar)
// [[Rcpp::export]]
double m_step_objective_cpp(const arma::vec& theta_vec,
                            const arma::mat& x,
                            const arma::mat& tau_bar,
                            int G, int d, double nu,
                            double lambda = 0.0) {
  int n = x.n_rows;
  
  // Reshape theta_vec to G x d matrix (row-major order)
  arma::mat theta(G, d);
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < d; j++) {
      theta(g, j) = theta_vec(g * d + j);
    }
  }
  
  double loglik = 0.0;
  
  for (int i = 0; i < n; i++) {
    arma::vec tau_i = tau_bar.row(i).t();
    arma::vec x_i = x.row(i).t();
    
    // theta_bar_i = sum_g tau_bar_ig * theta_g
    arma::vec theta_bar_i = theta.t() * tau_i;
    double kappa_bar_i = arma::norm(theta_bar_i, 2);
    
    loglik += arma::dot(x_i, theta_bar_i) - lH_cpp(kappa_bar_i, nu);
  }
  
  // Add ridge penalty: (lambda/2) * sum_g ||theta_g||^2
  double penalty = 0.0;
  if (lambda > 0.0) {
    for (int g = 0; g < G; g++) {
      double norm_sq = 0.0;
      for (int j = 0; j < d; j++) {
        norm_sq += theta(g, j) * theta(g, j);
      }
      penalty += norm_sq;
    }
    penalty *= 0.5 * lambda;
  }
  
  // Return negative (loglik - penalty) = -loglik + penalty for minimization
  return -loglik + penalty;
}

//' M-step gradient function
//' 
//' Computes the gradient of the negative expected log-likelihood w.r.t. theta
//' d/d(theta_g) = sum_i tau_bar_ig * (x_i - A_p(kappa_bar_i) * mu_bar_i)
//' Plus the gradient of the ridge penalty: lambda * theta_g
//' 
//' @param theta_vec Flattened theta parameters (G*d vector, row-major)
//' @param x Data matrix (n x d)
//' @param tau_bar Expected membership weights (n x G)
//' @param G Number of components
//' @param d Number of dimensions
//' @param nu Order parameter (d/2 - 1)
//' @param lambda Ridge penalty coefficient (default 0, no penalty)
//' @return Gradient vector (G*d, row-major)
// [[Rcpp::export]]
arma::vec m_step_gradient_cpp(const arma::vec& theta_vec,
                              const arma::mat& x,
                              const arma::mat& tau_bar,
                              int G, int d, double nu,
                              double lambda = 0.0) {
  int n = x.n_rows;
  
  // Reshape theta_vec to G x d matrix
  arma::mat theta(G, d);
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < d; j++) {
      theta(g, j) = theta_vec(g * d + j);
    }
  }
  
  arma::mat grad_theta(G, d, arma::fill::zeros);
  
  for (int i = 0; i < n; i++) {
    arma::vec tau_i = tau_bar.row(i).t();
    arma::vec x_i = x.row(i).t();
    
    arma::vec theta_bar_i = theta.t() * tau_i;
    double kappa_bar_i = arma::norm(theta_bar_i, 2);
    
    arma::vec residual(d);
    if (kappa_bar_i > 1e-10) {
      double A_p = A_p_cpp(kappa_bar_i, nu);
      arma::vec mu_bar_i = theta_bar_i / kappa_bar_i;
      residual = x_i - A_p * mu_bar_i;
    } else {
      residual = x_i;
    }
    
    for (int g = 0; g < G; g++) {
      grad_theta.row(g) += tau_i(g) * residual.t();
    }
  }
  
  // Add gradient of ridge penalty: d/d(theta_g) of (lambda/2) ||theta_g||^2 = lambda * theta_g
  if (lambda > 0.0) {
    grad_theta -= lambda * theta;
  }
  
  // Flatten to vector (row-major)
  arma::vec grad_vec(G * d);
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < d; j++) {
      grad_vec(g * d + j) = grad_theta(g, j);
    }
  }
  
  return -grad_vec;
}

//' M-step using BFGS optimizer
//' 
//' @param x Data matrix (n x d)
//' @param tau_bar Expected membership weights (n x G)
//' @param theta_init Initial theta parameters (G x d)
//' @param nu Order parameter (d/2 - 1)
//' @param lambda Ridge penalty coefficient (default 0, no penalty)
//' @param maxiter Maximum iterations
//' @param reltol Relative tolerance
//' @return Optimized theta matrix (G x d)
// [[Rcpp::export]]
arma::mat m_step_cpp(const arma::mat& x,
                     const arma::mat& tau_bar,
                     const arma::mat& theta_init,
                     double nu,
                     double lambda = 0.0,
                     int maxiter = 100,
                     double reltol = 1e-6) {
  int G = theta_init.n_rows;
  int d = theta_init.n_cols;
  int Gd = G * d;
  
  // Flatten theta to vector (row-major)
  arma::vec z(Gd);
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < d; j++) {
      z(g * d + j) = theta_init(g, j);
    }
  }
  
  arma::mat H = arma::eye(Gd, Gd);
  
  double f_old = m_step_objective_cpp(z, x, tau_bar, G, d, nu, lambda);
  arma::vec grad_old = m_step_gradient_cpp(z, x, tau_bar, G, d, nu, lambda);
  
  for (int iter = 0; iter < maxiter; iter++) {
    double grad_norm = arma::norm(grad_old, 2);
    if (grad_norm < reltol * std::max(1.0, std::abs(f_old))) {
      break;
    }
    
    arma::vec p = -H * grad_old;
    
    double step = 1.0;
    double c1 = 1e-4;
    double rho = 0.5;
    int ls_iter = 0;
    double slope = arma::dot(grad_old, p);
    
    if (slope >= 0) {
      p = -grad_old;
      slope = -arma::dot(grad_old, grad_old);
      H = arma::eye(Gd, Gd);
    }
    
    arma::vec z_new;
    double f_new;
    
    while (ls_iter < 20) {
      z_new = z + step * p;
      f_new = m_step_objective_cpp(z_new, x, tau_bar, G, d, nu, lambda);
      
      if (f_new <= f_old + c1 * step * slope) {
        break;
      }
      step *= rho;
      ls_iter++;
    }
    
    if (ls_iter >= 20) {
      break;
    }
    
    arma::vec grad_new = m_step_gradient_cpp(z_new, x, tau_bar, G, d, nu, lambda);
    
    arma::vec s = z_new - z;
    arma::vec y = grad_new - grad_old;
    double sy = arma::dot(s, y);
    
    if (sy > 1e-10) {
      arma::vec Hy = H * y;
      double yHy = arma::dot(y, Hy);
      H = H + ((sy + yHy) / (sy * sy)) * (s * s.t()) 
            - (1.0 / sy) * (Hy * s.t() + s * Hy.t());
    }
    
    z = z_new;
    f_old = f_new;
    grad_old = grad_new;
  }
  
  // Reshape back to matrix
  arma::mat theta_opt(G, d);
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < d; j++) {
      theta_opt(g, j) = z(g * d + j);
    }
  }
  
  return theta_opt;
}

//' Compute expected log-likelihood only (for BIC computation)
//' 
//' This computes only the expected log-likelihood portion of the ELBO,
//' without the KL divergence or ridge penalty terms.
//' 
//' Expected LL = sum_i [E_q[log p(x_i | tau_i)]]
//'             = sum_i [theta_bar_i' x_i - log H(||theta_bar_i||) - correction]
//' 
//' @param x Data matrix (n x d)
//' @param theta Component canonical parameters (G x d)
//' @param gamma Variational Dirichlet parameters (n x G)
//' @param nu Order parameter (d/2 - 1)
//' @param delta_order Order of delta approximation (1 or 2)
//' @return Expected log-likelihood value
// [[Rcpp::export]]
double compute_expected_loglik_cpp(const arma::mat& x,
                                   const arma::mat& theta,
                                   const arma::mat& gamma,
                                   double nu,
                                   int delta_order) {
  int n = x.n_rows;
  
  double loglik = 0.0;
  
  for (int i = 0; i < n; i++) {
    arma::vec x_i = x.row(i).t();
    arma::vec gamma_i = gamma.row(i).t();
    double gamma0 = arma::sum(gamma_i);
    
    // Expected tau
    arma::vec tau_bar = gamma_i / gamma0;
    
    // theta_bar and kappa_bar
    arma::vec theta_bar = theta.t() * tau_bar;
    double kappa_bar = arma::norm(theta_bar, 2);
    
    // Expected log-likelihood (first-order)
    double ll_term = arma::dot(theta_bar, x_i) - lH_cpp(kappa_bar, nu);
    
    // Second-order correction
    if (delta_order == 2 && kappa_bar > 1e-10) {
      double correction = delta_correction_cpp(theta, theta_bar, gamma_i, nu);
      ll_term -= correction;
    }
    
    loglik += ll_term;
  }
  
  return loglik;
}

//' Compute the full ELBO
//' 
//' ELBO = sum_i [E_q[log p(x_i | tau_i)] - KL(q_i || p(tau_i | alpha))]
//'        - (lambda/2) * sum_g ||theta_g||^2
//' 
//' @param x Data matrix (n x d)
//' @param theta Component canonical parameters (G x d)
//' @param gamma Variational Dirichlet parameters (n x G)
//' @param alpha Dirichlet prior parameters (length G)
//' @param nu Order parameter (d/2 - 1)
//' @param delta_order Order of delta approximation (1 or 2)
//' @param lambda Ridge penalty coefficient (default 0, no penalty)
//' @return ELBO value
// [[Rcpp::export]]
double compute_elbo_cpp(const arma::mat& x,
                        const arma::mat& theta,
                        const arma::mat& gamma,
                        const arma::vec& alpha,
                        double nu,
                        int delta_order,
                        double lambda = 0.0) {
  int n = x.n_rows;
  int G = theta.n_rows;
  int d = theta.n_cols;
  
  double elbo = 0.0;
  
  for (int i = 0; i < n; i++) {
    arma::vec x_i = x.row(i).t();
    arma::vec gamma_i = gamma.row(i).t();
    double gamma0 = arma::sum(gamma_i);
    
    // Expected tau
    arma::vec tau_bar = gamma_i / gamma0;
    
    // theta_bar and kappa_bar
    arma::vec theta_bar = theta.t() * tau_bar;
    double kappa_bar = arma::norm(theta_bar, 2);
    
    // Expected log-likelihood (first-order)
    double ll_term = arma::dot(theta_bar, x_i) - lH_cpp(kappa_bar, nu);
    
    // Second-order correction
    if (delta_order == 2 && kappa_bar > 1e-10) {
      double correction = delta_correction_cpp(theta, theta_bar, gamma_i, nu);
      ll_term -= correction;
    }
    
    // KL divergence
    double kl_term = kl_dirichlet_cpp(gamma_i, alpha);
    
    elbo += ll_term - kl_term;
  }
  
  // Subtract ridge penalty: (lambda/2) * sum_g ||theta_g||^2
  if (lambda > 0.0) {
    double penalty = 0.0;
    for (int g = 0; g < G; g++) {
      double norm_sq = 0.0;
      for (int j = 0; j < d; j++) {
        norm_sq += theta(g, j) * theta(g, j);
      }
      penalty += norm_sq;
    }
    elbo -= 0.5 * lambda * penalty;
  }
  
  return elbo;
}