"""
Binomial Trees and Black-Scholes Option Pricing Models

This module implements:
- Black-Scholes pricing for European options
- Binomial tree pricing for European and American options (calls and puts)
"""

import numpy as np
from scipy.stats import norm


# ============================================================================
# BLACK-SCHOLES PRICING
# ============================================================================

def bs_call(S, K, T, r, sigma):
    """
    Calculate European Call option price using Black-Scholes formula.
    
    Parameters:
    -----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility (annualized)
    
    Returns:
    --------
    float
        European Call option price
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma):
    """
    Calculate European Put option price using Black-Scholes formula.
    
    Parameters:
    -----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility (annualized)
    
    Returns:
    --------
    float
        European Put option price
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


# ============================================================================
# BINOMIAL TREE PRICING
# ============================================================================

def binomial_european_call(S_0, K, T, r, sigma, n_steps=100):
    """
    Calculate European Call option price using binomial tree.
    
    Parameters:
    -----------
    S_0 : float
        Initial stock price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility (annualized)
    n_steps : int
        Number of steps in the binomial tree
    
    Returns:
    --------
    float
        European Call option price
    """
    delta_t = T / n_steps
    up = np.exp(sigma * np.sqrt(delta_t))
    down = 1 / up
    proba_rn = (np.exp(r * delta_t) - down) / (up - down)
    
    # Step 1: Terminal stock prices and payoffs
    k_vals = np.arange(n_steps + 1)
    S_terminal = S_0 * (up ** k_vals) * (down ** (n_steps - k_vals))
    payoff = np.maximum(S_terminal - K, 0)
    
    # Step 2: Backward recursion through the tree
    for _ in range(n_steps):
        payoff = (proba_rn * payoff[1:] + (1 - proba_rn) * payoff[:-1]) * np.exp(-r * delta_t)
    
    return payoff[0]


def binomial_american_call(S_0, K, T, r, sigma, n_steps=100):
    """
    Calculate American Call option price using binomial tree.
    
    Parameters:
    -----------
    S_0 : float
        Initial stock price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility (annualized)
    n_steps : int
        Number of steps in the binomial tree
    
    Returns:
    --------
    float
        American Call option price
    """
    delta_t = T / n_steps
    up = np.exp(sigma * np.sqrt(delta_t))
    down = 1 / up
    proba_rn = (np.exp(r * delta_t) - down) / (up - down)
    discount = np.exp(-r * delta_t)
    
    # Step 1: Terminal stock prices and payoffs
    k_vals = np.arange(n_steps + 1)
    S_terminal = S_0 * (up ** k_vals) * (down ** (n_steps - k_vals))
    payoff = np.maximum(S_terminal - K, 0)
    
    # Step 2: Backward recursion with early exercise consideration
    for i in range(n_steps - 1, -1, -1):
        # Continuation value
        payoff = (proba_rn * payoff[1:] + (1 - proba_rn) * payoff[:-1]) * discount
        
        # Stock prices at step i
        k_vals_i = np.arange(i + 1)
        S_current = S_0 * (up ** k_vals_i) * (down ** (i - k_vals_i))
        
        # Early exercise decision
        payoff = np.maximum(payoff, S_current - K)
    
    return payoff[0]


def binomial_american_put(S_0, K, T, r, sigma, n_steps=500):
    """
    Calculate American Put option price using binomial tree.
    
    Parameters:
    -----------
    S_0 : float
        Initial stock price
    K : float
        Strike price
    T : float
        Time to maturity (in years)
    r : float
        Risk-free rate
    sigma : float
        Volatility (annualized)
    n_steps : int
        Number of steps in the binomial tree
    
    Returns:
    --------
    float
        American Put option price
    """
    delta_t = T / n_steps
    up = np.exp(sigma * np.sqrt(delta_t))
    down = 1 / up
    proba_rn = (np.exp(r * delta_t) - down) / (up - down)
    discount = np.exp(-r * delta_t)
    
    # Step 1: Terminal stock prices and payoffs
    k_vals = np.arange(n_steps + 1)
    S_at_node = S_0 * (up ** k_vals) * (down ** (n_steps - k_vals))
    payoff = np.maximum(K - S_at_node, 0)
    
    # Step 2: Backward recursion with early exercise consideration
    for i in range(n_steps - 1, -1, -1):
        # Continuation value
        payoff = (proba_rn * payoff[1:] + (1 - proba_rn) * payoff[:-1]) * discount
        
        # Stock prices at step i
        k_vals_i = np.arange(i + 1)
        S_at_node = S_0 * (up ** k_vals_i) * (down ** (i - k_vals_i))
        
        # Early exercise decision
        payoff = np.maximum(payoff, K - S_at_node)
    
    return payoff[0]
