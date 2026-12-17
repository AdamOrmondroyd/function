# ![`function`](function.png "function")

## Notes
- `jax` CMB likelihoods: [clipy](https://github.com/benabed/clipy)
- How to denote derivatives? Trailing underscore for tau derivative?

```math
\frac{\mathrm d\log T}{\mathrm d\log a} = \frac{a}{T} \frac{\mathrm d T}{\mathrm d a}
= \frac{a}{T} \frac{\mathrm d T}{\mathrm d a}\frac{\mathrm d T}{\mathrm d \tau} \frac{\mathrm d \tau}{\mathrm d a} = \frac{a}{T} \frac{T'}{a'}
```

## Symbols and meanings
### Background

| maths | code | meaning |
|-------|------|---------|
| $\tau$ | `tau` | conformal time $\mathrm d\tau = \frac{\mathrm dt}{a} |
| $\mathcal H$ | `hubble` | Hubble parameter in conformal time $\frac 1 a \frac{\mathrm d a}{\mathrm d \tau}$ |
| $a$ | `a` | scale factor |
| $\rho_i$ | `rho_i` | energy density of fluid $i$ |
| $P_i$ | `p_i` | conjugate momentum to (comoving) position $x^i$ |

### Metric
```math
\begin{aligned}
\mathrm ds^2 &= a^2(\tau)(-\mathrm d\tau^2 + (\delta_{ij} + h_{ij})\mathrm dx^i\mathrm dx^j) \text,\\
h_{ij}(\vec x, \tau) &= \int \mathrm d^3k e^{i\vec k \cdot \vec x}
\left\{
  \hat k_i\hat k_jh(\vec k, \tau) + \left(\hat k_i\hat k_j - \frac 1 3 \delta_{ij}\right)6\eta(\vec k, \tau)
\right\}\text,\\
\vec k &= k\hat k
\end{aligned}
```

| maths | code | meaning |
|-------|------|---------|
| $h$ | `h` | trace of metric perturbation |
| $\eta$ | `eta` | trace-free (curvature) part of metric perturbation |

### Perturbations
| maths | code | meaning |
|-------|------|---------|
|
