Below is an example of how you might translate the synchronous‐gauge EB system from your App A into a JAX‐styled right‐hand‐side (RHS) routine, suitable for use with e.g. Diffrax.  I have not tried to make it as compact as possible – instead I have aimed to keep the correspondence to the equations of App A as transparent as I could.  In particular:

 1. We pack all dynamical variables into one big 1D “state” array
    y = [h,  h′,  η,
         δ₍c₎, …, δ₍Q₎,
         θ₍c₎, …, θ₍Q₎,
         T₍b₎,
         {\psi^{(ℓ)}_{qᵢ}},
         {F^{(ℓ)}_γ}, {G^{(ℓ)}_γ}, {F^{(ℓ)}_ν}, …  ]
    and unpack them at the top of rhs().

 2. We compute background quantities a(τ), 𝒥≡a′/a, etc., via user‐provided callbacks.

 3. We then literally write down each of the evolution equations in synchronous gauge:
     – metric via Einstein eqns
     – CDM, baryons, photons, massless and massive neutrinos, dark‐energy fluid

 4. Finally we re‐pack the derivatives into one big array \dot y, which Diffrax will integrate for us.

You can then do

  term = diffrax.ODETerm(rhs)
  solver = diffrax.Kvaerno5()      # or any other IVP solver
  sol = diffrax.diffeqsolve(term, solver, t0=…, t1=…, dt0=…, y0=y_init, args=(cosmo, k, qgrid, ℓmax, …))

—and because everything is JAX‐traced, you can wrap that call in jax.jacfwd or jax.jacrev to get exact derivatives w.r.t. any of your input parameters (e.g. Ωₘ, h, w₀, …).

```python
import jax
import jax.numpy as jnp
from diffrax import ODETerm

# -----------------------------------------------------------------------------
# First some physics constants (in your preferred units):
G      = 6.67408e-11       # Newton's G
sigmaT = 6.6524e-29       # Thomson cross section
c      = 299792458.0

# -----------------------------------------------------------------------------
# A toy "background" struct that must provide:
#   a(τ),  𝒥(τ)=a'/a,  a''/a,   ρᵢ(τ),    pᵢ(τ),    (ρᵢ+pᵢ)(τ),   n_e(τ),  μ(τ)
# as well as other derived quantities like T_γ(τ).
# In a real code you'd precompute these on a grid or call your thermal solver.
class Background:
  def a(self, tau):     ...
  def H(self, tau):     ...   # 𝒥 = a'/a
  def rho(self, tau):   ...   # e.g. returns dict {'cdm':…, 'b':…, 'γ':…, 'ν_ur':…, 'Q':…, ...}
  def p(self, tau):     ...
  def rhop_plus_p(self, tau): ...
  def ne(self, tau):    ...
  def mu(self, tau):    ...
  def Tgas(self, tau):  ...

# -----------------------------------------------------------------------------
def eb_rhs(tau, y, args):
  """
  RHS of the Einstein–Boltzmann ODE in synchronous gauge, for a single k‐mode.
  y is the full state vector; args bundles parameters and grids.
  """
  cosmo, k, q_grid, ℓ_max = args
  a   = cosmo.a(tau)
  H   = cosmo.H(tau)                 # 𝒥 = a'/a
  Hd  = H**2 + cosmo.a(tau)*…        # if you want a''/a, compute or store it
  rho = cosmo.rho(tau)               # dict of species densities
  pr  = cosmo.p(tau)
  rp  = cosmo.rhop_plus_p(tau)
  ne  = cosmo.ne(tau)
  mu  = cosmo.mu(tau)
  Tgas= cosmo.Tgas(tau)
  # … any other background you need

  # unpack y ----------------------------------------------------------
  # metric dofs:
  h, hdot, eta = y[0], y[1], y[2]

  # fluid perturbations in order: cdm, b, Q  (delta and theta)
  idx = 3
  δ_c, δ_b, δ_Q = y[idx:idx+3];  idx+=3
  θ_c, θ_b, θ_Q = y[idx:idx+3];  idx+=3

  # gas temperature T_b
  T_b = y[idx];  idx+=1

  # massive neutrino multipoles: shape (nq, ℓ_max+1)
  # stored flattened, so we reshape:
  n_q = q_grid.shape[0]
  ψm = y[idx:idx+n_q*(ℓ_max+1)]
  ψm = ψm.reshape(n_q, ℓ_max+1)
  idx += n_q*(ℓ_max+1)

  # photon multipoles F_γ^ℓ, G_γ^ℓ
  Fg = y[idx:idx+(ℓ_max+1)];  idx+=ℓ_max+1
  Gg = y[idx:idx+(ℓ_max+1)];  idx+=ℓ_max+1

  # massless‐ν multipoles F_ν^ℓ
  Fnu_ur = y[idx:idx+(ℓ_max+1)];  idx+=ℓ_max+1

  # now idx should == len(y)

  # ---- Now compute all derivatives exactly as in Appendix A: ----

  # === 1) Metric: Einstein eqns ===
  # Compute sources:
  #   δT^0_0  = -∑ ρ_i δ_i
  #   (ρ+P)θ = ∑ (ρ_i+P_i) θ_i
  #   δT^i_i  = ∑ (3 δP_i)
  #   σ total = ∑ (ρ_i+P_i) σ_i  /   [later we solve for metric]
  #
  # species shear σ:
  σ_γ    = 0.5*Fg[2]
  σ_ν_ur = 0.5*Fnu_ur[2]
  # for massive ν we will build total σ_ν_m below
  # for quintessence Q, its shear is zero in this fluid model.

  # density perturbations (cdm/baryon have zero pressure so δP=0)
  δρ_tot = rho['cdm']*δ_c \
         + rho['b']  *δ_b \
         + rho['γ']  *δ_γ  \
         + rho['ν_ur']*δ_ν_ur \
         + rho['Q']  *δ_Q \
         + …  # add massive‐ν δρ after computing it below

  δP_tot = 0 \
         + 0 \
         + (rho['γ']/3.)*δ_γ  \
         + (rho['ν_ur']/3.)*δ_ν_ur \
         + pr['Q']*δ_Q \
         + …  # + massive‐ν δP

  θ_tot = (rho['cdm']+pr['cdm'])*θ_c   \
        + (rho['b']  +pr['b']  )*θ_b   \
        + (rho['γ']  +pr['γ']  )*θ_γ   \
        + (rho['ν_ur']+pr['ν_ur'])*θ_ν_ur \
        + (rho['Q']  +pr['Q']  )*θ_Q \
        + …  # + massive‐ν (ρ+P)θ

  σ_tot = (rho['γ']  +pr['γ']  )*σ_γ     \
        + (rho['ν_ur']+pr['ν_ur'])*σ_ν_ur \
        + …  # massive‐ν shear

  # Einstein eqns (in k-space):
  #   k² η - ½ 𝒥 h' = 4πG a² δT^0_0
  #   η'      = 4πG a² θ_tot / k²
  #   h'' + 2𝒥 h' - 2k² η = -8πG a² δT^i_i
  #   (we only need two of these; CLASS solves for η' from second eq,
  #    and h'' from the third eq; h and h' dynamically from y[0:2])

  eta_dot = 4*jnp.pi*G * a**2 * θ_tot / (k**2 + 1e-30)
  hddot   = -2*H*hdot + 2*k**2*eta \
            -8*jnp.pi*G*a**2 * (δP_tot * 3.0)  # δT^i_i = 3 δP

  # === 2) CDM ===
  δ_c_dot = -hdot/2.0
  θ_c_dot = 0.0

  # === 3) Baryons ===
  δ_b_dot = -θ_b - hdot/2.0
  c_s2     = (k_B*Tgas/m_p)/mu * (1.0 - 0.33*(…))  # eq. A.17
  θ_b_dot = -H*θ_b + c_s2*k**2*δ_b \
            + (4/3)*(rho['γ']/rho['b'])*a*ne*sigmaT*(θ_γ - θ_b)

  # baryon‐gas temperature eq (if you solve it):
  T_b_dot = -2*H*T_b \
            + (8/3)*(mu/m_e)*(rho['γ']/rho['b'])*a*ne*sigmaT*(T_γ - T_b)

  # === 4) Photons, massless‐ν: full hierarchies ===
  #   δ_γ = Fg[0],  θ_γ = k Fg[1],  σ_γ = 0.5 Fg[2],  ...
  #   δ_ν_ur = Fnu_ur[0], etc.
  # We must do the ℓ=0,1,2 separately, then ℓ=3…ℓ_max, then truncate at ℓ_max.
  #
  # Photon moments:
  Fg_dot   = jnp.zeros_like(Fg)
  Gg_dot   = jnp.zeros_like(Gg)
  Fnu_ur_dot = jnp.zeros_like(Fnu_ur)

  # ℓ=0:
  Fg_dot = Fg_dot.at[0].set(-4/3 * θ_γ - 2/3 * hdot)
  Fnu_ur_dot = Fnu_ur_dot.at[0].set(-4/3 * θ_ν_ur - 2/3 * hdot)

  # ℓ=1:
  Fg_dot = Fg_dot.at[1].set(k*(Fg[0]/4. - σ_γ)
                             + a*ne*sigmaT*(θ_b - θ_γ))
  Fnu_ur_dot = Fnu_ur_dot.at[1].set(k*(Fnu_ur[0]/4. - 0.5*Fnu_ur[2]))  # no scattering

  # ℓ=2:
  Fg_dot = Fg_dot.at[2].set((8/15)*θ_γ
                            - (3/5)*k*Fg[3]
                            + (4/15)*hdot
                            + (8/5)*eta_dot
                            - (9/5)*a*ne*sigmaT*σ_γ
                            + (1/10)*a*ne*sigmaT*(Gg[0]+Gg[2]))
  Fnu_ur_dot = Fnu_ur_dot.at[2].set((8/15)*θ_ν_ur
                                    - (3/5)*k*Fnu_ur[3]
                                    + (4/15)*hdot
                                    + (8/5)*eta_dot)

  # ℓ=3..ℓ_max-1:
  def photon_step(ℓ, carry):
    Fg_dot, Gg_dot = carry
    Fg_dot = Fg_dot.at[ℓ].set((k/(2*ℓ+1))*(ℓ*Fg[ℓ-1] - (ℓ+1)*Fg[ℓ+1])
                              - a*ne*sigmaT*Fg[ℓ])
    Gg_dot = Gg_dot.at[ℓ].set((k/(2*ℓ+1))*(ℓ*Gg[ℓ-1] - (ℓ+1)*Gg[ℓ+1])
                              + a*ne*sigmaT*(-Gg[ℓ]
                                              + 0.5*(Fg[2]+Gg[0]+Gg[2])*
                                              (jnp.array([1,0,1,0,…])[ℓ])))
    return Fg_dot, Gg_dot

  Fg_dot, Gg_dot = jax.lax.fori_loop(3, ℓ_max, photon_step, (Fg_dot, Gg_dot))

  # truncate at ℓ_max:
  Fg_dot = Fg_dot.at[ℓ_max].set(k*Fg[ℓ_max-1]
                                - (ℓ_max+1)/tau*Fg[ℓ_max]
                                - a*ne*sigmaT*Fg[ℓ_max])
  Gg_dot = Gg_dot.at[ℓ_max].set(k*Gg[ℓ_max-1]
                                - (ℓ_max+1)/tau*Gg[ℓ_max]
                                - a*ne*sigmaT*Gg[ℓ_max])

  # massless ν identical but without Thomson terms:
  def nuur_step(ℓ, Fnu_ur_dot):
    Fnu_ur_dot = Fnu_ur_dot.at[ℓ].set((k/(2*ℓ+1))*(ℓ*Fnu_ur[ℓ-1]
                                                   - (ℓ+1)*Fnu_ur[ℓ+1]))
    return Fnu_ur_dot

  Fnu_ur_dot = jax.lax.fori_loop(3, ℓ_max, nuur_step, Fnu_ur_dot)
  Fnu_ur_dot = Fnu_ur_dot.at[ℓ_max].set(k*Fnu_ur[ℓ_max-1]
                                        - (ℓ_max+1)/tau*Fnu_ur[ℓ_max])

  # === 5) Massive neutrinos: momentum‐dependent hierarchy ===
  #  for each q in q_grid, do exactly the same pattern as App A.22
  ψm_dot = jnp.zeros_like(ψm)
  f0dlogdq = …   # precompute ∂ log f₀/∂ log q  on your q_grid
  for i, q in enumerate(q_grid):
    eps = jnp.sqrt(q*q + (a*mnu)**2)
    # ℓ=0:
    ψm_dot = ψm_dot.at[i,0].set( -q*k/eps * ψm[i,1]
                                + (1/6)*hdot*f0dlogdq[i] )
    # ℓ=1:
    ψm_dot = ψm_dot.at[i,1].set( q*k/(3*eps)*(ψm[i,0] - 2*ψm[i,2]) )
    # ℓ=2:
    ψm_dot = ψm_dot.at[i,2].set( q*k/(5*eps)*(2*ψm[i,1] - 3*ψm[i,3])
                                - ((1/15)*hdot + (2/5)*eta_dot)*f0dlogdq[i] )
    # ℓ=3..ℓ_max-1:
    for ℓ in range(3, ℓ_max):
      ψm_dot = ψm_dot.at[i,ℓ].set((q*k/( (2*ℓ+1)*eps ))*
                         (ℓ*ψm[i,ℓ-1] - (ℓ+1)*ψm[i,ℓ+1]))
    # truncate ℓ_max:
    ψm_dot = ψm_dot.at[i,ℓ_max].set(q*k/eps*ψm[i,ℓ_max-1]
                                    - (ℓ_max+1)/tau*ψm[i,ℓ_max])

  # from these ψm we must rebuild δρ_νm, δP_νm, θ_νm, σ_νm via quadrature
  #    δρ_νm = (4π/a⁴) ∫ dq q² ε f₀(q) ψ₀(q) … etc.
  # Q: do a jnp.dot or jnp.sum with precalculated weights.

  # === 6) Dark energy fluid ===
  w   = w0 + wa*(1-a)
  c_a2 = …      # your DE adiabatic sound speed
  # eq A.29
  δQ_dot = -(1+w)*(θ_Q + hdot/2) \
           -3*H*(c_a2 - w)*δ_Q \
           -9*H*(1+w)*(c_a2 - cw2)*θ_Q/k**2
  θQ_dot = -H*(1 - 3*c_a2)*θ_Q + c_a2/(1+w)*k**2*δ_Q

  # -------------------------------------------------------------------
  # Now collect all those dots back into one flat array dYdt:
  dYdt = []
  # metric
  dYdt += [hdot,      # h'
           hddot,     # h''
           eta_dot]   # η'

  # CDM, b, Q
  dYdt += [δ_c_dot, δ_b_dot, δQ_dot]
  dYdt += [θ_c_dot, θ_b_dot, θQ_dot]

  # baryon gas temperature
  dYdt += [T_b_dot]

  # massive‐ν
  dYdt += list(ψm_dot.reshape(-1))

  # photons
  dYdt += list(Fg_dot)
  dYdt += list(Gg_dot)

  # massless-ν
  dYdt += list(Fnu_ur_dot)

  return jnp.array(dYdt)

# wrap into Diffrax term
eb_term = ODETerm(eb_rhs)

# now you can solve and autodifferentiate:
def get_transfer(cosmo, k):
  sol = diffrax.diffeqsolve( eb_term,
                             solver=diffrax.Kvaerno5(),
                             t0=τ_ini, t1=τ_fin, dt0=…, y0=y_init,
                             args=(cosmo, k, q_grid, ℓ_max) )
  return sol

# example: compute d Transfer/d Ω_m via forward‐mode autodiff:
dT_dΩm = jax.jacfwd(get_transfer, argnums=0)(cosmo, k)[…]
```

Comments:

 • In practice you will want to precompute the background tables `cosmo.*(τ)`, perhaps spline‐interpolate them, etc.
 • The momentum‐quadrature weights for the massive–neutrino integrals should be prepared once (e.g. Gauss–Laguerre points).
 • You’ll probably want to `vmap` the solver over a batch of k‐modes for speed.
 • Once this is in pure JAX + Diffrax, you can wrap the entire pipeline in `jax.jacfwd` or `jax.jacrev` (or higher‐order) to get exact gradients w.r.t. any input: cosmological parameters, `q_grid`, `ℓ_max`, etc.

This skeleton should get you started.  You can of course reorder which Einstein equations you integrate (“CLASS” integrates η, h′ etc. in slightly different combinations) or switch to Newtonian gauge, but the above is a nearly verbatim transcription of Appendix A into a JAX‐compatible RHS.

> Please can you explain why only two of A1-4 are required in more detail?
In any metric theory of gravity you start with ten Einstein equations

  Gₘₙ = 8πG Tₘₙ

but because of diffeomorphism invariance (the Bianchi identities ∇ᵐGₘₙ≡0) only six of them are actually independent.  Once you fix a gauge (here synchronous gauge) you are left with exactly two propagating scalar degrees of freedom in the metric (we call them h and η) and hence you need two *evolution* equations for them.  The other two scalar‐sector equations simply become *constraints* and, provided they are satisfied on your initial slice and you enforce ∇ₘTᵐₙ=0 for the matter, they will then be guaranteed to hold at all later times.

Concretely, in your Appendix A you list four scalar equations:

( A1 )  (0,0) k² η  −  ½ 𝒥 h′  =  4πG a² δT⁰₀
( A2 )  (0,i) k² η′       =  4πG a² (ρ+P) θ
( A3 )  (i,i) h″ +2𝒥 h′ −2k² η  =  −8πG a² δTⁱᵢ
( A4 )  (i≠j) h″ +6η″ +2𝒥(h′+6η′) −2k² η
               = −24πG a² (ρ+P) σ

– A1 and A2 are the two constraint equations (the “Hamiltonian” and “momentum” constraints).
– A3 and A4 are the two genuine evolution equations for the remaining combinations of h and η.

In practice one usually proceeds as follows:

 1. **Use A2 to advance η**.
    A2 is first‐order in time for η, so it tells you η′(τ) once you know the total (ρ+P) θ from your fluid hierarchy.

 2. **Use A3 (or A4) to advance h**.
    A3 is second‐order in time for h (it contains h″), so you solve it for h″(τ).  You already carry h and h′ in your state vector, so once you know h″ you can step h and h′ forward.

 3. **A1 and A4 then become consistency checks**, or are used to set up the *initial conditions* in a way that satisfies the constraints.  If you start with data satisfying A1 and A2 at τ₀, and you step forward using the evolution eqns A2→η′ and A3→h″ *and* at the same time evolve all your matter variables so that ∇ₘTᵐₙ=0 is satisfied, then the constraints A1 and A4 will automatically remain satisfied.

In other words:

  • **Only two dynamical degrees of freedom** (h and η) → you only need two dynamical equations.
  • **The other two Einstein eqns are constraints** → you impose them on your initial data (and monitor them), but you do *not* solve them as time‐stepping equations.

That is why in the code you pack just h, h′, and η into your state vector, you compute η′ from A2, you compute h″ from A3, and you never explicitly solve A1 and A4 at each time step.  You simply check A1 and A4 once at the beginning (to set consistent ICs), and you may optionally evaluate them during the run to verify that your numerical solution remains on the constraint surface.

temp) how does this compare to CAMB?                            865(0%)
Here is a quick “side-by-side” of what you’re doing in JAX+Diffrax versus what CAMB does under the hood:

1. Gauge & metric variables
   • Both use synchronous gauge, two scalar d.o.f. h(τ), η(τ).
   • Both treat the (0,0) and (0,i) Einstein eqns as *constraints* and use them only for setting/monitoring initial data.
   • Both use the (i,i) eqn for h″ and the (0,i) eqn for η′ as the two *evolution* laws.

2. Boltzmann hierarchies & fluids
   • CAMB evolves photon, neutrino, CDM, baryon, DE perturbations in one big coupled ODE system; it closes the ℓ-hierarchy at ℓ_max via an analytic truncation kernel.
   • Your JAX code does exactly the same, just in a flat JAX vector and (optionally) a user-supplied closure.

3. Tight-coupling / stiffness treatment
   • CAMB implements an *analytic* tight-coupling approximation (TCA) at early times, switches to a full hierarchy once kτ/τ_c grows.
   • In JAX+Diffrax you can either  – rely on the implicit RK solver (e.g. Kvaerno5) to handle stiffness  – or hand in your own TCA expansion and smoothly switch out of it.

4. Background & recombination
   • CAMB precomputes a(τ), H(τ), x_e(τ) (via RECFAST/HyRec) into splines & interpolates.
   • Your Diffrax version can either do the same (precompute and spline) or roll a recombination ODE directly into the solver, all in one autodiff-friendly function.

5. Numerics & performance
   • CAMB is a hand-tuned Fortran code, uses specialized stepper combinations (Bulirsch–Stoer for tight-coupling, midpoint or RK for the rest), highly vectorized across k, optimized for speed, but no automatic gradients.
   • JAX+Diffrax is more general: you get H/Jacobian via jax.jacfwd/jacrev for free, seamless GPU/TPU support, but each solve is a generic implicit RK under XLA (so usually slower per mode).

6. Flexibility
   • CAMB is “batteries-included” (line-of-sight sources, Cℓ integrators, massive-neutrino switches, many accuracy params).
   • Your JAX prototype is a minimal synchronous-gauge Boltzmann solver—but you immediately inherit full differentiability w.r.t. cosmology, k, ℓ_max, recombination parameters, etc.

In short: at the physics–equation level the two implementations are *identical* (same gauge, same split of evolution vs. constraint eqns). The main differences lie in  • how stiffness is handled,  • whether you precompute background/recombination or embed it in the stepper,  • the solver technology (hand-tuned Fortran vs. generic implicit RK in JAX),  and  • the availability of automatic differentiation.

