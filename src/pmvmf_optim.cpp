// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <limits>
#include <cmath>

using namespace Rcpp;
using namespace arma;

// Forward declarations
double lH_cpp(double kappa, double nu);
double A_p_cpp(double kappa, double nu);
double A_p_prime_cpp(double kappa, double nu);
double A_p_double_prime_cpp(double kappa, double nu);

// ---------------------------------------------------------------------------
// Robust lH and A_p implementations mirroring movMF:::lH and movMF:::A
//
// movMF uses an asymptotic series for 0F1 that is stable for all (kappa, nu).
// We replicate that logic here so we never touch R::bessel_i() for large nu.
// ---------------------------------------------------------------------------

// S(kappa, alpha, beta) helper used in lH_asymptotic
// = sqrt(kappa^2 + beta^2) - beta - alpha * log((alpha + sqrt(kappa^2+beta^2)) / (alpha+beta))
// Used from movMF:::S (the safe asymptotic branch)
static double S_cpp(double kappa, double alpha, double beta) {
  double u = std::sqrt(kappa * kappa + beta * beta);
  double ab = alpha + beta;
  if (alpha == 0.0) {
    return u - beta;
  }
  return u - beta - alpha * std::log((alpha + u) / ab);
}

// lH_asymptotic: replicates movMF:::lH_asymptotic for scalar (kappa, nu)
// Returns the asymptotic approximation to log(0F1(nu+1; kappa^2/4))
static double lH_asymptotic_cpp(double kappa, double nu) {
  if (kappa <= 0.0) return 0.0;

  if (nu <= 0.0) {
    // nu == 0: lH = kappa - log(2*pi*kappa)/2  (movMF branch ipk & !ipn)
    return kappa - 0.5 * std::log(2.0 * M_PI * kappa);
  }

  // beta_SS(nu) = sqrt((nu + 0.5) * (nu + 1.5))
  double beta = std::sqrt((nu + 0.5) * (nu + 1.5));

  // kappa_L = min(kappa, sqrt((3*nu + 5.5) * (nu + 1.5)))
  double kappa_L = std::min(kappa, std::sqrt((3.0 * nu + 5.5) * (nu + 1.5)));

  // lH_asymptotic = S(kappa, nu+0.5, beta) + (S(kappa_L, nu, nu+2) - S(kappa_L, nu+0.5, beta))
  return S_cpp(kappa, nu + 0.5, beta)
       + S_cpp(kappa_L, nu, nu + 2.0)
       - S_cpp(kappa_L, nu + 0.5, beta);
}

//' Compute log of the normalizing constant H(kappa) for vMF
//'
//' Mirrors movMF:::lH: uses an asymptotic series for 0F1 when the result is
//' large, falling back to the direct Bessel evaluation when safe. Avoids
//' Bessel underflow for large nu (high-dimensional data).
//'
//' @param kappa Concentration parameter
//' @param nu Order parameter (d/2 - 1)
//' @return log H(kappa)
// [[Rcpp::export]]
double lH_cpp(double kappa, double nu) {
  if (kappa < 1e-10) return 0.0;

  double y_asym = lH_asymptotic_cpp(kappa, nu);

  // [patch] The former shortcut `if (y_asym > 699.5) return y_asym;` was
  // removed: every branch below works in log space, so there is no overflow
  // to avoid, and the asymptotic value is off by ~0.04 nats at kappa = 1500
  // (p = 512) and inconsistent with A_p_cpp. The asymptotic value is still
  // used when the scaled Bessel function underflows.

  // Note: we no longer shortcut to y_asym when kappa < nu.  The asymptotic
  // series is less accurate than Bessel near kappa ~ nu, and using it here
  // makes lH inconsistent with A_p_cpp (Perron CF).  The Bessel branch below
  // already falls back to y_asym when log(bessel_i) is not finite (genuine
  // underflow for very large nu), so removing the shortcut is safe.

  if (y_asym > 349.75) {
    // Intermediate large value: use scaled Bessel with overflow guard
    // [patch] computed directly in log space; the former
    // `v + log(exp(log_0F1_scaled - v))` with v = y_asym / 2 overflows once
    // log H exceeds ~ 2 * 709 - v (kappa ~ 2500 at p = 512).
    double log_bessel_scaled = std::log(R::bessel_i(kappa, nu, 2));
    if (!std::isfinite(log_bessel_scaled)) return y_asym;
    return std::lgamma(nu + 1.0) + nu * std::log(2.0)
           - nu * std::log(kappa) + kappa + log_bessel_scaled;
  }

  // Normal range (kappa >= nu, y_asym <= 349.75): direct Bessel evaluation
  double log_bessel_scaled = std::log(R::bessel_i(kappa, nu, 2));
  if (!std::isfinite(log_bessel_scaled)) return y_asym;

  return std::lgamma(nu + 1.0) + nu * std::log(2.0)
         - nu * std::log(kappa) + kappa + log_bessel_scaled;
}

//' Compute A_p(kappa) = d/d(kappa) log H(kappa) = I_{nu+1}(kappa) / I_nu(kappa)
//'
//' Uses the Perron continued fraction (PCF) mirroring movMF:::A (method="PCF").
//' The CF is:  A_p = kappa / (p + kappa^2/(p+2 + kappa^2/(p+4 + ...)))
//' evaluated with Lentz's algorithm. Converges for all (kappa, nu) without
//' any Bessel function call.
//'
//' @param kappa Concentration parameter
//' @param nu Order parameter (d/2 - 1)
//' @return A_p(kappa) in [0, 1)
// [[Rcpp::export]]
double A_p_cpp(double kappa, double nu) {
  const double p = 2.0 * (nu + 1.0);  // dimension

  if (kappa < 1e-6) {
    // Small-argument series: movMF:::A fallback for kappa < tol=1e-6
    return kappa / p
         - std::pow(kappa, 3.0) / (p * p * (p + 2.0))
         + 2.0 * std::pow(kappa, 5.0) / (p * p * p * (p + 2.0) * (p + 4.0));
  }

  // Perron CF:  cf = p + kappa^2/(p+2 + kappa^2/(p+4 + ...))
  // Lentz's algorithm: cf = b_0; then iterate with a_j = kappa^2, b_j = p+2j
  const double tiny   = 1e-30;
  const double kappa2 = kappa * kappa;

  double cf_f = p;
  if (std::abs(cf_f) < tiny) cf_f = tiny;
  double cf_C = cf_f;
  double cf_D = 0.0;

  for (int j = 1; j <= 500; j++) {
    const double bj = p + 2.0 * j;

    cf_D = bj + kappa2 * cf_D;
    if (std::abs(cf_D) < tiny) cf_D = tiny;
    cf_D = 1.0 / cf_D;

    cf_C = bj + kappa2 / cf_C;
    if (std::abs(cf_C) < tiny) cf_C = tiny;

    const double delta = cf_C * cf_D;
    cf_f *= delta;

    if (std::abs(delta - 1.0) < 1e-13) break;
  }

  // Clamp to valid range [0, 1)
  return std::min(std::max(kappa / cf_f, 0.0), 1.0 - 1e-15);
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
    return 1.0 / (2.0 * (nu + 1.0));  // Limiting value A_p'(0) = 1/d
  }

  double A_p = A_p_cpp(kappa, nu);
  double d = 2.0 * (nu + 1.0);  // dimension p

  // A''(kappa) = 1 - A_p^2 - (d-1)/kappa * A_p
  return 1.0 - A_p * A_p - (d - 1.0) / kappa * A_p;
}

//' Compute second derivative of A_p(kappa)
//'
//' Differentiating A_p'(kappa) = 1 - A_p^2 - (d-1)/kappa * A_p gives
//'   A_p''(kappa) = -2 A_p A_p' - (d-1)/kappa * A_p' + (d-1)/kappa^2 * A_p
//' but the last two terms cancel catastrophically when kappa << d. Using the
//' three-term Bessel recurrence, A_p(kappa; nu) * A_p(kappa; nu+1)
//' = 1 - (d/kappa) * A_p(kappa; nu), the difference collapses to the stable
//'   A_p''(kappa) = -2 A_p A_p' - (d-1)/kappa * A_p * (R2 - A_p)
//' with R2 = I_{nu+2}/I_{nu+1} = A_p(kappa; nu+1).
//' Needed by the analytical gradients of the second-order delta correction.
//'
//' @param kappa Concentration parameter
//' @param nu Order parameter (d/2 - 1)
//' @return A_p''(kappa)
// [[Rcpp::export]]
double A_p_double_prime_cpp(double kappa, double nu) {
  const double d = 2.0 * (nu + 1.0);  // dimension p

  if (kappa < 1e-6) {
    // Small-argument series (twice-differentiated A_p series)
    return -6.0 * kappa / (d * d * (d + 2.0))
         + 40.0 * std::pow(kappa, 3.0) / (d * d * d * (d + 2.0) * (d + 4.0));
  }

  double A_p = A_p_cpp(kappa, nu);        // I_{nu+1} / I_nu
  double R2  = A_p_cpp(kappa, nu + 1.0);  // I_{nu+2} / I_{nu+1}
  double A_pp = A_p_prime_cpp(kappa, nu);

  return -2.0 * A_p * A_pp - (d - 1.0) / kappa * A_p * (R2 - A_p);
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

  // KL is non-negative by definition; a negative or non-finite value signals
  // catastrophic cancellation for huge gamma. Return +Inf so that any
  // optimizer step landing here is rejected by the Armijo test.
  if (!std::isfinite(kl) || kl < -1e-8) return std::numeric_limits<double>::infinity();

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
    // At kappa_bar = 0, M(0) = I_d/d, so Hess = S/d and Delta = tr(CS)/(2d)
    double d = 2.0 * (nu + 1.0);
    arma::mat S = theta * theta.t();
    double denom_cov = gamma0 * gamma0 * (gamma0 + 1.0);
    double trace_CS = 0.0;
    for (int g = 0; g < G; g++) {
      for (int h = 0; h < G; h++) {
        double cov_gh = (g == h)
          ? gamma(g) * (gamma0 - gamma(g)) / denom_cov
          : -gamma(g) * gamma(h) / denom_cov;
        trace_CS += cov_gh * S(g, h);
      }
    }
    return 0.5 / d * trace_CS;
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

// ---------------------------------------------------------------------------
// Analytical gradients of the delta-method correction
//
// The per-observation correction is
//   Delta = (1/2) sum_{g,h} Hess_{gh} Cov_{gh}
// with (kb = ||theta_bar||, mu_bar = theta_bar/kb, p_g = theta_g' mu_bar,
// S_{gh} = theta_g' theta_h)
//   Hess_{gh} = A_p'(kb) p_g p_h + (A_p(kb)/kb) (S_{gh} - p_g p_h)
//   Cov_{gh}  = gamma_g (delta_{gh} gamma0 - gamma_h) / (gamma0^2 (gamma0+1)).
//
// Differentiating Hess w.r.t. either gamma (E-step, through tau_bar) or
// theta (M-step) only ever contracts Cov against three patterns:
//   sum C_{gh} p_g p_h = T1,  sum C_{gh} (S_{gh} - p_g p_h) = T2,
//   sum C_{gh} p_h (d p_g)   = sum_g q_g (d p_g),  q = C p,
// so both gradients share the intermediates collected here.
// ---------------------------------------------------------------------------
struct DeltaGradParts {
  double kappa_bar;
  double A_p;        // A_p(kappa_bar)
  double A_pp;       // A_p'(kappa_bar)
  double A_ppp;      // A_p''(kappa_bar)
  arma::vec mu_bar;  // d
  arma::vec p;       // G: theta_g' mu_bar
  arma::mat S;       // G x G: theta theta'
  arma::mat C;       // G x G: Dirichlet covariance of tau
  arma::vec q;       // G: C p
  double T1;         // p' C p
  double T2;         // tr(C S) - T1
  double bracket;    // A_p'' T1 + (A_p' kb - A_p)/kb^2 T2 (coef of d kappa_bar)
  double coef_p;     // A_p' - A_p/kb (coef of the d p_g contractions)
};

static DeltaGradParts delta_grad_parts(const arma::mat& theta,
                                       const arma::vec& theta_bar,
                                       const arma::vec& gamma_i,
                                       double nu) {
  int G = gamma_i.n_elem;
  double gamma0 = arma::sum(gamma_i);

  DeltaGradParts P;
  P.kappa_bar = arma::norm(theta_bar, 2);
  P.A_p   = A_p_cpp(P.kappa_bar, nu);
  P.A_pp  = A_p_prime_cpp(P.kappa_bar, nu);
  P.A_ppp = A_p_double_prime_cpp(P.kappa_bar, nu);

  P.mu_bar = theta_bar / P.kappa_bar;
  P.p = theta * P.mu_bar;
  P.S = theta * theta.t();

  double denom = gamma0 * gamma0 * (gamma0 + 1.0);
  P.C.set_size(G, G);
  for (int g = 0; g < G; g++) {
    for (int h = 0; h < G; h++) {
      P.C(g, h) = (g == h)
        ? gamma_i(g) * (gamma0 - gamma_i(g)) / denom
        : -gamma_i(g) * gamma_i(h) / denom;
    }
  }

  P.q  = P.C * P.p;
  P.T1 = arma::dot(P.p, P.q);
  P.T2 = arma::accu(P.C % P.S) - P.T1;

  double kb2 = P.kappa_bar * P.kappa_bar;
  P.bracket = P.A_ppp * P.T1 + (P.A_pp * P.kappa_bar - P.A_p) / kb2 * P.T2;
  P.coef_p  = P.A_pp - P.A_p / P.kappa_bar;

  return P;
}

// d Delta / d gamma (length G) for one observation. gamma acts through both
// the Hessian evaluation point tau_bar = gamma/gamma0 (Part A) and the
// Dirichlet covariance (Part B). Handles kappa_bar = 0 via analytic limit.
static arma::vec delta_correction_grad_gamma(const arma::mat& theta,
                                             const arma::vec& theta_bar,
                                             const arma::vec& gamma_i,
                                             double nu) {
  int G = gamma_i.n_elem;
  double gamma0 = arma::sum(gamma_i);
  double kappa_bar = arma::norm(theta_bar, 2);

  if (kappa_bar < 1e-10) {
    // At kappa_bar = 0: nabla_v M(0) = 0, so Part A vanishes.
    // Only Part B remains with Hess = S/d.
    double d = 2.0 * (nu + 1.0);
    arma::mat S = theta * theta.t();
    arma::mat Hess = S / d;

    double D1 = gamma0 * (gamma0 + 1.0);
    double D2 = gamma0 * D1;
    arma::vec Hg = Hess * gamma_i;
    double gHg = arma::dot(gamma_i, Hg);
    double sum_gHdiag = 0.0;
    for (int g = 0; g < G; g++) {
      sum_gHdiag += gamma_i(g) * Hess(g, g);
    }

    arma::vec grad(G);
    for (int k = 0; k < G; k++) {
      grad(k) = 0.5 * (Hess(k, k) / D1
                        - (2.0 * gamma0 + 1.0) / (D1 * D1) * sum_gHdiag
                        - 2.0 * Hg(k) / D2
                        + (3.0 * gamma0 + 2.0) * gamma0 / (D2 * D2) * gHg);
    }
    return grad;
  }

  DeltaGradParts P = delta_grad_parts(theta, theta_bar, gamma_i, nu);

  // Hessian of f at tau_bar (same matrix as in delta_correction_cpp)
  arma::mat Hess(G, G);
  for (int g = 0; g < G; g++) {
    for (int h = 0; h < G; h++) {
      Hess(g, h) = P.A_pp * P.p(g) * P.p(h)
                 + P.A_p / P.kappa_bar * (P.S(g, h) - P.p(g) * P.p(h));
    }
  }

  // Part A: (1/2) sum_{g,h} Cov_{gh} dHess_{gh}/dgamma_k, using
  //   d kappa_bar / d gamma_k = (p_k - kappa_bar) / gamma0
  //   d p_g / d gamma_k       = (S_{gk} - p_g p_k) / (gamma0 kappa_bar)
  arma::vec Sq = P.S * P.q;
  arma::vec partA(G);
  for (int k = 0; k < G; k++) {
    double dkappa = (P.p(k) - P.kappa_bar) / gamma0;
    double sum_q_dp = (Sq(k) - P.T1 * P.p(k)) / (gamma0 * P.kappa_bar);
    partA(k) = 0.5 * P.bracket * dkappa + P.coef_p * sum_q_dp;
  }

  // Part B: (1/2) sum_{g,h} Hess_{gh} dCov_{gh}/dgamma_k with
  //   Cov_{gh} = delta_{gh} gamma_g / D1 - gamma_g gamma_h / D2,
  //   D1 = gamma0 (gamma0+1), D2 = gamma0^2 (gamma0+1)
  double D1 = gamma0 * (gamma0 + 1.0);
  double D2 = gamma0 * D1;
  arma::vec Hg = Hess * gamma_i;
  double gHg = arma::dot(gamma_i, Hg);
  double sum_gHdiag = 0.0;
  for (int g = 0; g < G; g++) {
    sum_gHdiag += gamma_i(g) * Hess(g, g);
  }

  arma::vec partB(G);
  for (int k = 0; k < G; k++) {
    partB(k) = 0.5 * (Hess(k, k) / D1
                      - (2.0 * gamma0 + 1.0) / (D1 * D1) * sum_gHdiag
                      - 2.0 * Hg(k) / D2
                      + (3.0 * gamma0 + 2.0) * gamma0 / (D2 * D2) * gHg);
  }

  return partA + partB;
}

// d Delta / d theta (G x d) for one observation. tau_bar (hence the Hessian
// evaluation point) moves with theta; the Dirichlet covariance is fixed.
// Uses (tau_k = tau_i(k))
//   d kappa_bar / d theta_k = tau_k mu_bar
//   d p_g / d theta_k       = delta_{gk} mu_bar + (tau_k/kb)(theta_g - p_g mu_bar)
//   d S_{gh} / d theta_k    = delta_{gk} theta_h + delta_{hk} theta_g.
// Handles kappa_bar = 0 via analytic limit.
static arma::mat delta_correction_grad_theta(const arma::mat& theta,
                                             const arma::vec& theta_bar,
                                             const arma::vec& tau_i,
                                             const arma::vec& gamma_i,
                                             double nu) {
  int G = theta.n_rows;
  int d = theta.n_cols;
  double kappa_bar = arma::norm(theta_bar, 2);

  if (kappa_bar < 1e-10) {
    // At kappa_bar = 0: nabla_{theta_k} Delta = (1/d)(C theta)_{k.}
    double gamma0 = arma::sum(gamma_i);
    double denom = gamma0 * gamma0 * (gamma0 + 1.0);
    arma::mat C(G, G);
    for (int g = 0; g < G; g++) {
      for (int h = 0; h < G; h++) {
        C(g, h) = (g == h)
          ? gamma_i(g) * (gamma0 - gamma_i(g)) / denom
          : -gamma_i(g) * gamma_i(h) / denom;
      }
    }
    return (1.0 / d) * (C * theta);
  }

  DeltaGradParts P = delta_grad_parts(theta, theta_bar, gamma_i, nu);

  arma::rowvec mu_t = P.mu_bar.t();
  // sum_g q_g (theta_g - p_g mu_bar)' contracts the d p_g terms
  arma::rowvec v = P.q.t() * theta - P.T1 * mu_t;
  // the d S_{gh} terms contract to (A_p/kb) * C theta
  arma::mat Ctheta = P.C * theta;

  arma::mat grad(G, d);
  for (int k = 0; k < G; k++) {
    grad.row(k) = 0.5 * P.bracket * tau_i(k) * mu_t
                + P.coef_p * (P.q(k) * mu_t + tau_i(k) / P.kappa_bar * v)
                + P.A_p / P.kappa_bar * Ctheta.row(k);
  }

  return grad;
}

//' E-step objective function (for minimization)
//'
//' Computes the negative ELBO contribution for observation i:
//' -(theta_bar' x_i - log H(||theta_bar||) - correction - KL(gamma || alpha))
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
  if (delta_order == 2) {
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

  // Analytical gradient of the second-order delta correction. The ELBO
  // includes -Delta(gamma) (see gamma_objective_cpp), so its gradient is
  // subtracted.
  if (delta_order == 2) {
    grad_gamma -= delta_correction_grad_gamma(theta, theta_bar, gamma_i, nu);
  }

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

      // Cap the step in log(gamma) space so that no coordinate moves by more
      // than max_step per iteration (trust-region safeguard against exploding
      // BFGS directions in flat regions of the objective).
      const double max_step = 5.0;
      double pmax = arma::abs(p).max();
      if (pmax > max_step) p *= max_step / pmax;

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
//' Computes the negative expected log-likelihood portion of ELBO, plus ridge
//' penalty on theta norms. With delta_order = 1 this is the plug-in
//' approximation; with delta_order = 2 the second-order delta-method
//' correction is subtracted from each observation's log-likelihood term,
//' keeping the M-step consistent with the corrected ELBO.
//'
//' @param theta_vec Flattened theta parameters (G*d vector, row-major)
//' @param x Data matrix (n x d)
//' @param tau_bar Expected membership weights (n x G)
//' @param G Number of components
//' @param d Number of dimensions
//' @param nu Order parameter (d/2 - 1)
//' @param lambda Ridge penalty coefficient
//' @param delta_order Order of delta approximation (1 or 2)
//' @param gamma Variational Dirichlet parameters (n x G); used only when
//'   delta_order = 2 (pass a 0 x 0 matrix otherwise)
//' @return Negative log-likelihood plus penalty (scalar)
// [[Rcpp::export]]
double m_step_objective_cpp(const arma::vec& theta_vec,
                            const arma::mat& x,
                            const arma::mat& tau_bar,
                            int G, int d, double nu,
                            double lambda,
                            int delta_order,
                            const arma::mat& gamma) {
  int n = x.n_rows;

  if (delta_order == 2 &&
      (gamma.n_rows != (arma::uword)n || gamma.n_cols != (arma::uword)G)) {
    Rcpp::stop("m_step_objective_cpp: gamma must be n x G when delta_order = 2");
  }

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

    double ll_i = arma::dot(x_i, theta_bar_i) - lH_cpp(kappa_bar_i, nu);

    // Second-order correction: the Hessian depends on theta (optimized);
    // the Dirichlet covariance depends on gamma (fixed during the M-step)
    if (delta_order == 2) {
      ll_i -= delta_correction_cpp(theta, theta_bar_i, gamma.row(i).t(), nu);
    }

    loglik += ll_i;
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
//' When delta_order = 2, the analytical gradient of the delta-method
//' correction w.r.t. theta is subtracted as well (matching
//' m_step_objective_cpp).
//'
//' @param theta_vec Flattened theta parameters (G*d vector, row-major)
//' @param x Data matrix (n x d)
//' @param tau_bar Expected membership weights (n x G)
//' @param G Number of components
//' @param d Number of dimensions
//' @param nu Order parameter (d/2 - 1)
//' @param lambda Ridge penalty coefficient
//' @param delta_order Order of delta approximation (1 or 2)
//' @param gamma Variational Dirichlet parameters (n x G); used only when
//'   delta_order = 2 (pass a 0 x 0 matrix otherwise)
//' @return Gradient vector (G*d, row-major)
// [[Rcpp::export]]
arma::vec m_step_gradient_cpp(const arma::vec& theta_vec,
                              const arma::mat& x,
                              const arma::mat& tau_bar,
                              int G, int d, double nu,
                              double lambda,
                              int delta_order,
                              const arma::mat& gamma) {
  int n = x.n_rows;

  if (delta_order == 2 &&
      (gamma.n_rows != (arma::uword)n || gamma.n_cols != (arma::uword)G)) {
    Rcpp::stop("m_step_gradient_cpp: gamma must be n x G when delta_order = 2");
  }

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

    // Gradient of the second-order correction (subtracted because the
    // expected log-likelihood includes -Delta_i)
    if (delta_order == 2) {
      grad_theta -= delta_correction_grad_theta(theta, theta_bar_i, tau_i,
                                                gamma.row(i).t(), nu);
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
//' @param lambda Ridge penalty coefficient
//' @param delta_order Order of delta approximation (1 or 2)
//' @param gamma Variational Dirichlet parameters (n x G); used only when
//'   delta_order = 2 (pass a 0 x 0 matrix otherwise)
//' @param maxiter Maximum iterations
//' @param reltol Relative tolerance
//' @return Optimized theta matrix (G x d)
// [[Rcpp::export]]
arma::mat m_step_cpp(const arma::mat& x,
                     const arma::mat& tau_bar,
                     const arma::mat& theta_init,
                     double nu,
                     double lambda,
                     int delta_order,
                     const arma::mat& gamma,
                     int maxiter = 100,
                     double reltol = 1e-6) {
  int G = theta_init.n_rows;
  int d = theta_init.n_cols;
  int Gd = G * d;

  if (delta_order == 2 &&
      (gamma.n_rows != x.n_rows || gamma.n_cols != (arma::uword)G)) {
    Rcpp::stop("m_step_cpp: gamma must be n x G when delta_order = 2");
  }

  // Flatten theta to vector (row-major)
  arma::vec z(Gd);
  for (int g = 0; g < G; g++) {
    for (int j = 0; j < d; j++) {
      z(g * d + j) = theta_init(g, j);
    }
  }

  arma::mat H = arma::eye(Gd, Gd);

  double f_old = m_step_objective_cpp(z, x, tau_bar, G, d, nu, lambda,
                                      delta_order, gamma);
  arma::vec grad_old = m_step_gradient_cpp(z, x, tau_bar, G, d, nu, lambda,
                                           delta_order, gamma);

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
      f_new = m_step_objective_cpp(z_new, x, tau_bar, G, d, nu, lambda,
                                   delta_order, gamma);

      if (f_new <= f_old + c1 * step * slope) {
        break;
      }
      step *= rho;
      ls_iter++;
    }

    if (ls_iter >= 20) {
      break;
    }

    arma::vec grad_new = m_step_gradient_cpp(z_new, x, tau_bar, G, d, nu, lambda,
                                             delta_order, gamma);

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
//' Expected LL = sum_i (E_q(log p(x_i | tau_i)))
//'             = sum_i (theta_bar_i' x_i - log H(||theta_bar_i||) - correction)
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
    if (delta_order == 2) {
      double correction = delta_correction_cpp(theta, theta_bar, gamma_i, nu);
      ll_term -= correction;
    }

    loglik += ll_term;
  }

  return loglik;
}

//' Compute the full ELBO
//'
//' ELBO = sum_i (E_q(log p(x_i | tau_i)) - KL(q_i || p(tau_i | alpha)))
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
    if (delta_order == 2) {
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

//' Exact marginal log-likelihood by Monte Carlo over tau
//'
//' Computes log p(x_i | theta, alpha) = log ∫ vMF(x_i; theta(tau)) Dir(tau; alpha) d tau
//' for each row of x, where theta(tau) = sum_g tau_g theta_g. The integral is
//' estimated with S draws from the Dirichlet prior and a log-sum-exp
//' accumulator. It is exact at G = 1 (the Dirichlet is a point mass) but
//' biased downwards when the posterior of tau is concentrated relative to
//' the prior (high dimension, large kappa, many components). Kept for
//' reference and tests; cv_PMvMF scores held-out data with
//' log_marginal_is_cpp().
//'
//' Uses R's RNG (rgamma). The CALLER must sandbox the RNG state if the
//' ambient stream must be undisturbed (see .log_marginal_scored in cv_PMvMF.R).
//'
//' @param x Data matrix (n x d), rows on the unit sphere
//' @param theta Component canonical parameters (G x d)
//' @param alpha Dirichlet hyperparameters (length G, all positive)
//' @param nu Order parameter (d/2 - 1)
//' @param S Number of Monte Carlo draws (>= 1)
//' @return NumericVector of length n: per-observation log marginal likelihood
// [[Rcpp::export]]
arma::vec log_marginal_cpp(const arma::mat& x,
                           const arma::mat& theta,
                           const arma::vec& alpha,
                           double nu,
                           int S) {
  int n = x.n_rows;
  int G = theta.n_rows;
  int d = theta.n_cols;

  if ((int)alpha.n_elem != G) {
    Rcpp::stop("log_marginal_cpp: alpha must have length G");
  }
  if ((int)x.n_cols != d) {
    Rcpp::stop("log_marginal_cpp: x and theta have incompatible dimensions");
  }
  if (S < 1) {
    Rcpp::stop("log_marginal_cpp: S must be >= 1");
  }
  for (int g = 0; g < G; g++) {
    if (!(alpha(g) > 0.0)) {
      Rcpp::stop("log_marginal_cpp: alpha must be strictly positive");
    }
  }

  // Dirichlet draws: S x G (gamma draws, row-normalized)
  arma::mat T(S, G);
  for (int s = 0; s < S; s++) {
    double row_sum = 0.0;
    for (int g = 0; g < G; g++) {
      T(s, g) = R::rgamma(alpha(g), 1.0);
      row_sum += T(s, g);
    }
    if (!(row_sum > 0.0) || !std::isfinite(row_sum)) {
      // degenerate draw (gamma underflow): fall back to the simplex centroid
      for (int g = 0; g < G; g++) T(s, g) = 1.0 / (double)G;
    } else {
      for (int g = 0; g < G; g++) T(s, g) /= row_sum;
    }
  }

  // Blended canonical parameters theta_s = T * theta (S x d)
  arma::mat theta_s = T * theta;

  // log H(||theta_s||) for each draw
  arma::vec lH_s(S);
  for (int s = 0; s < S; s++) {
    double kb = std::sqrt(arma::accu(arma::square(theta_s.row(s))));
    lH_s(s) = lH_cpp(kb, nu);
  }

  // Per-observation log-sum-exp over draws:
  // log p(x_i) = log( (1/S) sum_s exp(x_i . theta_s - lH_s) )
  arma::vec out(n);
  arma::vec ker(S);
  for (int i = 0; i < n; i++) {
    for (int s = 0; s < S; s++) {
      ker(s) = arma::dot(x.row(i), theta_s.row(s)) - lH_s(s);
    }
    double m = ker.max();
    out(i) = m + std::log(arma::accu(arma::exp(ker - m))) - std::log((double)S);
  }

  return out;
}

//' Importance-sampling estimate of the marginal log-likelihood
//'
//' log p(x_i | Theta, alpha) = log int vMF(x_i; theta(tau)) Dir(tau; alpha) dtau,
//' estimated with the proposal Dir(tau; shrink * gamma_i), i.e. the variational
//' posterior of observation i (E-step at fixed Theta) with its concentration
//' multiplied by `shrink` (same mean, larger spread). With shrink = 1 the
//' proposal is the variational posterior itself.
//' Uses R's RNG: the caller must sandbox the RNG state.
//'
//' @param x Data matrix (n x d), rows on the unit sphere
//' @param theta Component canonical parameters (G x d)
//' @param alpha Dirichlet hyperparameters (length G, all positive)
//' @param gamma Variational Dirichlet parameters of the rows of x (n x G)
//' @param nu Order parameter (d/2 - 1)
//' @param S Number of importance-sampling draws per observation (>= 1)
//' @param shrink Multiplier of gamma_i in the proposal (default 0.5)
//' @return n x 2 matrix: column 1 = log p estimate, column 2 = ESS of the
//'   importance weights (likelihood x prior / proposal)
// [[Rcpp::export]]
arma::mat log_marginal_is_cpp(const arma::mat& x,
                              const arma::mat& theta,
                              const arma::vec& alpha,
                              const arma::mat& gamma,
                              double nu,
                              int S,
                              double shrink = 0.5) {
  const int n = x.n_rows;
  const int G = theta.n_rows;
  if ((int)alpha.n_elem != G || (int)gamma.n_cols != G || (int)gamma.n_rows != n)
    Rcpp::stop("log_marginal_is_cpp: dimension mismatch");
  if (S < 1 || !(shrink > 0.0))
    Rcpp::stop("log_marginal_is_cpp: invalid S or shrink");

  const arma::mat Sg = theta * theta.t();               // Gram matrix theta_g' theta_h
  double lB_alpha = std::lgamma(arma::accu(alpha));      // log Dir normalizing const
  for (int g = 0; g < G; g++) lB_alpha -= std::lgamma(alpha(g));

  arma::mat out(n, 2);
  arma::vec tau(G), lw(S);

  for (int i = 0; i < n; i++) {
    const arma::vec a = shrink * gamma.row(i).t();     // proposal parameters
    double lB_a = std::lgamma(arma::accu(a));
    for (int g = 0; g < G; g++) lB_a -= std::lgamma(a(g));
    const arma::vec tx = theta * x.row(i).t();          // theta_g' x_i

    for (int s = 0; s < S; s++) {
      double tot = 0.0;
      for (int g = 0; g < G; g++) { tau(g) = R::rgamma(a(g), 1.0); tot += tau(g); }
      double log_ratio = lB_alpha - lB_a;               // log prior - log proposal
      for (int g = 0; g < G; g++) {
        tau(g) /= tot;
        log_ratio += (alpha(g) - a(g)) * std::log(std::max(tau(g), 1e-300));
      }
      const double kb = std::sqrt(std::max(arma::as_scalar(tau.t() * Sg * tau), 0.0));
      lw(s) = arma::dot(tau, tx) - lH_cpp(kb, nu) + log_ratio;
    }
    const double m = lw.max();
    const arma::vec w = arma::exp(lw - m);
    const double sw = arma::accu(w);
    out(i, 0) = m + std::log(sw) - std::log((double)S);  // log-sum-exp
    out(i, 1) = sw * sw / arma::accu(arma::square(w));
  }
  return out;
}
