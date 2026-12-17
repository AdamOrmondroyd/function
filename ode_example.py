#!/usr/bin/env python3
"""
Minimal Einstein-Boltzmann ODE example showing the structure.
This demonstrates the key pattern from your boltzmann.py but simplified.
"""
import jax
import jax.numpy as jnp
import diffrax
from dataclasses import dataclass

@dataclass 
class SimpleState:
    """Simplified state vector for demonstration"""
    # Metric perturbations
    h: float       # metric perturbation h
    hdot: float    # h'
    eta: float     # metric perturbation η
    
    # Matter perturbations  
    delta_c: float # CDM density perturbation
    delta_b: float # baryon density perturbation
    theta_b: float # baryon velocity
    
    # Photon multipoles (just first few)
    F0: float      # photon monopole
    F1: float      # photon dipole  
    F2: float      # photon quadrupole

def background_quantities(tau):
    """Mock background cosmology at conformal time tau"""
    a = jnp.exp(tau)  # simple expansion for demo
    H = 1.0           # conformal Hubble H = a'/a
    rho_c = 0.3 / a**3     # CDM density ∝ a^-3
    rho_b = 0.05 / a**3    # baryon density ∝ a^-3  
    rho_r = 0.0001 / a**4  # radiation density ∝ a^-4
    return a, H, rho_c, rho_b, rho_r

def eb_rhs(tau, y_flat, args):
    """
    Right-hand side of Einstein-Boltzmann equations.
    This is the function that Diffrax will call to get dy/dtau.
    """
    k, = args  # wave number
    
    # Unpack flat state vector into structured state
    state = SimpleState(*y_flat)
    
    # Get background quantities
    a, H, rho_c, rho_b, rho_r = background_quantities(tau)
    
    # === Einstein equations ===
    # Total energy density perturbation δT^0_0 = -Σ ρ_i δ_i  
    deltaT00 = -(rho_c * state.delta_c + rho_b * state.delta_b + rho_r * state.F0)
    
    # Total pressure perturbation δT^i_i = 3 Σ δP_i
    deltaTii = 3 * (rho_r/3 * state.F0)  # only radiation has pressure
    
    # Total momentum (ρ+P)θ
    momentum = rho_b * state.theta_b + (4*rho_r/3) * k * state.F1/4
    
    # Einstein equations (simplified, G=1)
    eta_dot = 4*jnp.pi * a**2 * momentum / k**2
    h_ddot = -2*H*state.hdot + 2*k**2*state.eta - 8*jnp.pi*a**2*deltaTii
    
    # === Matter evolution ===
    # CDM: δ_c' = -h'/2 (no pressure, no interactions)
    delta_c_dot = -state.hdot/2
    
    # Baryons: simplified (no Thomson scattering for demo)
    delta_b_dot = -state.theta_b - state.hdot/2
    theta_b_dot = -H*state.theta_b  # simplified
    
    # === Photon hierarchy ===
    # F0' = -k F1 + (4/3) h'  
    F0_dot = -k * state.F1 + (4/3) * state.hdot
    
    # F1' = (k/3)(F0 - 2F2) + (4/3)k η'
    F1_dot = (k/3)*(state.F0 - 2*state.F2) + (4/3)*k*eta_dot
    
    # F2' = (k/5)(2F1) + (4/15)h' + (8/5)η' (truncated at ℓ=2)
    F2_dot = (k/5)*(2*state.F1) + (4/15)*state.hdot + (8/5)*eta_dot
    
    # Pack derivatives back into flat array
    y_dot = jnp.array([
        state.hdot,    # h' 
        h_ddot,        # h''
        eta_dot,       # η'
        delta_c_dot,   # δ_c'
        delta_b_dot,   # δ_b'  
        theta_b_dot,   # θ_b'
        F0_dot,        # F0'
        F1_dot,        # F1'
        F2_dot,        # F2'
    ])
    
    return y_dot

def solve_perturbations(k=0.01, tau_ini=-10.0, tau_fin=0.0):
    """Solve the ODE system for a given k mode"""
    
    # Initial conditions (deep radiation domination)
    y0 = jnp.array([
        0.0,    # h
        0.0,    # h'  
        0.0,    # η
        1.0,    # δ_c
        1.0,    # δ_b
        0.0,    # θ_b
        1.0,    # F0
        0.0,    # F1
        0.0,    # F2
    ])
    
    # Create ODE term
    term = diffrax.ODETerm(eb_rhs)
    
    # Solve with adaptive Runge-Kutta
    solver = diffrax.Dopri5()
    solution = diffrax.diffeqsolve(
        term, solver, 
        t0=tau_ini, t1=tau_fin, dt0=0.01,
        y0=y0, args=(k,),
        saveat=diffrax.SaveAt(ts=jnp.linspace(tau_ini, tau_fin, 100))
    )
    
    return solution

if __name__ == "__main__":
    # Example usage
    print("Solving Einstein-Boltzmann equations...")
    sol = solve_perturbations(k=0.01)
    
    print(f"Solution shape: {sol.ys.shape}")
    print(f"Final δ_c: {sol.ys[-1, 3]:.3f}")
    print(f"Final δ_b: {sol.ys[-1, 4]:.3f}")
    print(f"Final F0: {sol.ys[-1, 6]:.3f}")