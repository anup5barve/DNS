#include "fft/Fft.hpp"

#include <cmath>
#include <stdexcept>

namespace dns {

using cd = std::complex<double>;

FftPlan::FftPlan(int n) : n_(n) {
  if (n < 1) throw std::invalid_argument("FftPlan: n must be >= 1");
  int m = n;
  while (m % 4 == 0) radix_.push_back(4), m /= 4;
  while (m % 2 == 0) radix_.push_back(2), m /= 2;
  for (int p = 3; p * p <= m; p += 2)
    while (m % p == 0) radix_.push_back(p), m /= p;
  if (m > 1) radix_.push_back(m);
  tw_.resize(n);
  const double pi = 3.14159265358979323846;
  for (int k = 0; k < n; ++k) tw_[k] = std::polar(1.0, -2 * pi * double(k) / n);
}

void FftPlan::forward(cd* x, cd* work) const { run(x, work, false); }
void FftPlan::inverse(cd* x, cd* work) const { run(x, work, true); }

void FftPlan::run(cd* x, cd* work, bool inverse) const {
  if (n_ == 1) return;
  for (int k = 0; k < n_; ++k) work[k] = x[k];
  int pmax = 4;
  for (int p : radix_) pmax = std::max(pmax, p);
  std::vector<cd> scratch(pmax);
  pass(x, work, 1, 0, inverse, scratch.data());
}

// Recursive decimation in time: out[0, n) = DFT of in[0], in[stride], ... with
// n = N / stride; the sub-transforms of the p decimated sequences go to
// out[q m, (q+1) m), then radix-p butterflies combine them.
void FftPlan::pass(cd* out, const cd* in, int stride, int f, bool inverse, cd* s) const {
  const int p = radix_[f], n = n_ / stride, m = n / p;
  if (m == 1)
    for (int q = 0; q < p; ++q) out[q] = in[idx_t(q) * stride];
  else
    for (int q = 0; q < p; ++q) pass(out + idx_t(q) * m, in + idx_t(q) * stride, stride * p, f + 1, inverse, s);

  // W_n^e = e^{-2 pi i e / n} = tw_[e * stride mod N] (conjugated for the inverse).
  const auto W = [&](long long e) {
    const cd w = tw_[std::size_t((e * stride) % n_)];
    return inverse ? std::conj(w) : w;
  };
  const cd I = inverse ? cd(0, 1) : cd(0, -1); // W_4
  for (int u = 0; u < m; ++u) {
    for (int q = 0; q < p; ++q) s[q] = out[idx_t(q) * m + u] * (u ? W(1LL * q * u) : cd(1));
    if (p == 2) {
      out[u] = s[0] + s[1];
      out[m + u] = s[0] - s[1];
    } else if (p == 4) {
      const cd a = s[0] + s[2], b = s[0] - s[2], c = s[1] + s[3], d = I * (s[1] - s[3]);
      out[u] = a + c;
      out[m + u] = b + d;
      out[2 * m + u] = a - c;
      out[3 * m + u] = b - d;
    } else {
      for (int k = 0; k < p; ++k) {
        cd sum = s[0];
        for (int q = 1; q < p; ++q) sum += s[q] * W(1LL * q * k * m);
        out[idx_t(k) * m + u] = sum;
      }
    }
  }
}

} // namespace dns
