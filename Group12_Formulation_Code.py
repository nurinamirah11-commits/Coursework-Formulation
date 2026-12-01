# Formulation Coursework 2026/2027
# Group 12 members:
# Nurin Amirah Binti Azmi (Student ID: 14539377)
# Ali Al Sarhani (Student ID: 14557811)
#
# Main objectives: 
# To mathematically model, simulate, and optimize the batch cooling crystallization process for the Optimus fungicide

# Library required for the codes
import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp

# ==============================================================================================================
# PART 1 : KINETIC PARAMETERS FOR NUCLEATION AND GROWTH RATE

# Experimental kinetics data of supersaturation (S), growth rate (G) and nucleation rate (J)
# Load data directly from the CSV file
data = pd.read_csv('SoF-Coursework-26-27-KineticData.csv')

# Print columns to see their exact names to extract the relevant data
# print(data.columns)

# Extract the relevant columns from the DataFrame
S_data = data['Supersaturation [-]'].to_numpy()              # Supersaturation
G_data = data['Growth rate [μm s^{-1}]'].to_numpy()          # Growth rate
J_data = data['Nucleation rate [s^{-1} kg^{-1}]'].to_numpy() # Nucleation rate

print("Number of data points:", len(S_data))

# Kinetic models for growth and nucleation rates
# Equations for growth rate (G) 
def G_model(S, k1, k2):
    S_safe = np.maximum(S, 1.0)  # Ensure S is at least 1 to avoid negative values because if S < 1, (S - 1) would be negative and raising a negative number to a fractional power can lead to a problem.
    return k1 * (S_safe - 1.0) ** k2

# Equations for nucleation rate (J) 
def J_model(S, A, B):
    S_safe = np.maximum(S, 1.0001)  # Ensure S is at least 1.0001 to avoid negative values, ln(1) = 0 and division by zero causes problems
    return A * np.exp(- B / (np.log(S_safe)) ** 2)

# Parameter estimation using curve_fit
# Initial guess for the parameters k1, k2 and A, B
initial_guess_G = [1.0, 1.0]
initial_guess_J = [1.0, 1.0]

# Fit the growth rate model to the data
popt_G, pcov_G = curve_fit(G_model, S_data, G_data, p0 = initial_guess_G, bounds = (0, np.inf)) # Adding bounds to declare that k1 and k2 are always positive, to avoid overflow errors
k1_est, k2_est = popt_G

# Fit the nucleation rate model to the data
popt_J, pcov_J = curve_fit(J_model, S_data, J_data, p0 = initial_guess_J, bounds = (0, np.inf)) # Adding bounds to declare that A and B are always positive, to avoid overflow errors
A_est, B_est = popt_J

print("\n=== PART 1 : PARAMETERS VALUES ===")
print(f"Estimated parameters for Growth Rate (G): k1 = {k1_est:.2f} μm s^-1, k2 = {k2_est:.2f}")
print(f"Estimated parameters for Nucleation Rate (J): A = {A_est:.2e} s^-1 kg^-1, B = {B_est:.2f}")

# ==================================================================================================================
# PART 2 : DYNAMIC OF REFERENCE PROCESS
# Method of Lines : Ali 

k1 = k1_est
k2 = k2_est
A = A_est
B = B_est

# Solubility parameters:
a = 3.37         
b = 0.0359       

# Particle properties
rho_c = 1.11e-12     
kv = np.pi / 4  

def solubility(T):
    
    return a * np.exp(b * T)

def growth_rate(S):
    if S <= 1:
        return 0.0
    return k1 * (S - 1) ** k2

def nucleation_rate(S):
    
    if S <= 1:
        return 0.0
    return A * np.exp(-B / np.log(S) ** 2)

# Operating conditions: 
c0 = 8.0         
T = 15.0 

# Discrete: 
L_max = 500.0    
dL = 1.0        
N = int(L_max / dL)                  # number of bins = 500
L = np.arange(N) * dL + dL / 2       # bin centres: 0.5, 1.5, ..., 499.5 [um]

# Seed Parameters(normal): 
m_seed = 1.0     
L_mean = 100.0   
sigma = 10.0     

# Probability distribution function: 
pdf = 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-(L - L_mean) ** 2 / (2 * sigma ** 2)) 

mass_per_seed = rho_c * kv * np.sum(L ** 3 * pdf * dL)
C_norm = m_seed / mass_per_seed

f0 = C_norm * pdf # Initial number density [#/(um kg)]: at t=0 

def moment(f, j): # will be used later to check
    
    return np.sum(L ** j * f * dL)

c_star = solubility(T)
S0 = c0 / c_star

# Solving the problem using PBE: 

def pbe(t, y, T):

    # Setting up the variables: 500 bins+ the conc
    f = y[:N]
    c = y[N]

    # driving Force
    S = c / solubility(T)
    G = growth_rate(S)
    J = nucleation_rate(S)

    F = np.zeros(N + 1)
    F[0] = J   # new crystals entering bucket 0
    F[1:] = G * f   # crystals moving from each bucket to the next

    dfdt = -(F[1:] - F[:-1]) / dL  # Solid phase equ

    dm3dt = np.sum(L ** 3 * dfdt * dL)
    dcdt = -rho_c * kv * dm3dt #Liquid Phase equ

    return np.append(dfdt, dcdt)

y0 = np.append(f0, c0)
t_max = 86400.0                          # total time 
t_eval = np.linspace(0, t_max, 289)      # save every 5 min

start = time.time()
sol = solve_ivp(pbe, (0, t_max), y0, method="BDF", t_eval=t_eval, args=(T,), rtol=1e-6, atol=1e-8)

t = sol.t                  # times [s]
f_t = sol.y[:N, :]         # f at every saved time, shape (N, number of times)
c_t = sol.y[N, :]          # c at every saved time

f_start = f_t[:, 0]      # PSD at the start
f_end = f_t[:, -1]       # PSD at the end

# Total solute = solute in liquid + solute in crystals
mass_start = c_t[0] + rho_c * kv * moment(f_start, 3)
mass_end = c_t[-1] + rho_c * kv * moment(f_end, 3)

# ============================================================
# STAGE 4: Dynamics of the reference run (first 2 minutes)
# The batch finishes in under a minute, so the 5-min saves above miss it. This short second run saves every 0.5 s.
t_short = np.linspace(0, 120, 241)
sol_short = solve_ivp(pbe, (0, 120), y0, method="BDF", t_eval=t_short,
                      args=(T,), rtol=1e-6, atol=1e-8)

ts = sol_short.t
fs = sol_short.y[:N, :]
cs = sol_short.y[N, :]

# Quantities at every saved time
S_s = cs / c_star
size_s = []
crystal_mass_s = []
for k in range(len(ts)):
    size_s.append(moment(fs[:, k], 1) / moment(fs[:, k], 0))
    crystal_mass_s.append(rho_c * kv * moment(fs[:, k], 3))
size_s = np.array(size_s)
crystal_mass_s = np.array(crystal_mass_s)
total_mass_s = cs + crystal_mass_s

# ===========================================================================================================
# Method of Moments

def simulation_method_of_moments():
    # Initial seed distribution (same initial seed bed as MoL)
    gauss = (1.0 / (sigma * np.sqrt(2.0 * np.pi))) * np.exp(-((L - L_mean) ** 2) / (2.0 * sigma ** 2))
    f_0 = (m_seed / (rho_c * kv * np.sum(L ** 3 * gauss * dL))) * gauss

    # Initial moments mu_0, mu_1, mu_2, mu_3, mu_4 from initial CSD f_0
    mu_0_init = np.sum(f_0 * dL)
    mu_1_init = np.sum((L ** 1) * f_0 * dL)
    mu_2_init = np.sum((L ** 2) * f_0 * dL)
    mu_3_init = np.sum((L ** 3) * f_0 * dL)
    mu_4_init = np.sum((L ** 4) * f_0 * dL)

    y0_mom = np.array([c0, mu_0_init, mu_1_init, mu_2_init, mu_3_init, mu_4_init])

    def mom_system(t, y):
        c = y[0]
        mu_0, mu_1, mu_2, mu_3, mu_4 = y[1], y[2], y[3], y[4], y[5]

        # Current variables at time t
        c_star = solubility(T)
        S = c / c_star
        G = G_model(S, k1, k2)
        J = J_model(S, A, B)

        # Moment equations (size-independent growth G, nucleation at L = 0)
        dmu_0_dt = J
        dmu_1_dt = G * mu_0
        dmu_2_dt = 2.0 * G * mu_1
        dmu_3_dt = 3.0 * G * mu_2
        dmu_4_dt = 4.0 * G * mu_3

        # Solute mass balance coupled to third moment mu_2
        dc_dt = -3.0 * rho_c * kv * G * mu_2

        return np.array([dc_dt, dmu_0_dt, dmu_1_dt, dmu_2_dt, dmu_3_dt, dmu_4_dt])

    sol = solve_ivp(mom_system, (0, t_max), y0_mom, t_eval=t_eval, method='RK45')
    return sol

# Run Method of Moments
sol_mom = simulation_method_of_moments()
t_mom = sol_mom.t
c_mom = sol_mom.y[0, :]
mu_0_mom = sol_mom.y[1, :]
mu_1_mom = sol_mom.y[2, :]
mu_2_mom = sol_mom.y[3, :]
mu_3_mom = sol_mom.y[4, :]
mu_4_mom = sol_mom.y[5, :]

crystal_mass_mom = rho_c * kv * mu_3_mom

# Number-weighted average length
num_mean_init_mom = mu_1_mom[0] / np.maximum(mu_0_mom[0], 1e-30)
num_mean_final_mom = mu_1_mom[-1] / np.maximum(mu_0_mom[-1], 1e-30)

# Volume-weighted average length
vol_mean_init_mom = mu_4_mom[0] / np.maximum(mu_3_mom[0], 1e-30)
vol_mean_final_mom = mu_4_mom[-1] / np.maximum(mu_3_mom[-1], 1e-30)

# Number of crystals = zeroth moment (mu_0), per kg solvent
N_pbe = np.sum(fs * dL, axis=0)   # MoL: sum of f*dL at every time point
N_mom = mu_0_mom                          # MoM: mu_0 directly

# Conservation of mass
total_mass_pbe_init = cs[0] + crystal_mass_s[0]
total_mass_pbe_final = cs[-1] + crystal_mass_s[-1]
total_mass_mom_init = c_mom[0] + crystal_mass_mom[0]
total_mass_mom_final = c_mom[-1] + crystal_mass_mom[-1]

# Print results and comparison between the 2 methods
print("\n=== PART 2 : REFERENCE RUN RESULTS (MoL vs. MoM) ===")
print(f"{'Variables':<32} | {'MoL':>12} | {'MoM':>12}")
print("-" * 62)
print(f"{'Solubility c* (g/kg)':<32} | {round(c_star, 4):>12.4f} | {c_star:>12.4f}")
print(f"{'Initial Conc. (g/kg)':<32} | {cs[0]:>12.4f} | {c_mom[0]:>12.4f}")
print(f"{'Final Conc. (g/kg)':<32} | {round(c_t[-1], 4):>12.4f} | {c_mom[-1]:>12.4f}")
print(f"{'Solute Consumed (g/kg)':<32} | {cs[0] - round(c_t[-1], 4):>12.4f} | {c_mom[0] - c_mom[-1]:>12.4f}")
print("-" * 62)
print(f"{'Initial Seed Mass (g)':<32} | {crystal_mass_s[0]:>12.4f} | {crystal_mass_mom[0]:>12.4f}")
print(f"{'Final Crystal Mass (g)':<32} | {round(rho_c * kv * moment(f_end, 3), 4):>12.4f} | {crystal_mass_mom[-1]:>12.4f}")
print(f"{'Crystal Mass Gained (g)':<32} | {round(rho_c * kv * moment(f_end, 3), 4) - crystal_mass_s[0]:>12.4f} | {crystal_mass_mom[-1] - crystal_mass_mom[0]:>12.4f}")
print("-" * 62)
print(f"{'Total Mass Initial (g/kg)':<32} | {total_mass_pbe_init:>12.4f} | {total_mass_mom_init:>12.4f}")
print(f"{'Total Mass Final (g/kg)':<32} | {total_mass_pbe_final:>12.4f} | {total_mass_mom_final:>12.4f}")
print(f"{'Number of Crystals Initial':<32} | {N_pbe[0]:>12.4e} | {N_mom[0]:>12.4e}")
print(f"{'Number of Crystals Final':<32} | {N_pbe[-1]:>12.4e} | {N_mom[-1]:>12.4e}")
print("-" * 62)
print(f"{'Number-Weighted Mean Init (um)':<32} | {num_mean_init_mom:>12.4f}")
print(f"{'Number-Weighted Mean Final (um)':<32} | {round(moment(f_end, 1) / moment(f_end, 0), 2):>12.4f}")
print(f"{'Volume-Weighted Mean Init (um)':<32} | {vol_mean_init_mom:>12.4f}")
print(f"{'Volume-Weighted Mean Final (um)':<32} | {vol_mean_final_mom:>12.4f}")

# Number-weighted average length
num_mean_init_mom = mu_1_mom[0] / np.maximum(mu_0_mom[0], 1e-30)
num_mean_final_mom = mu_1_mom[-1] / np.maximum(mu_0_mom[-1], 1e-30)

# Volume-weighted average length
vol_mean_init_mom = mu_4_mom[0] / np.maximum(mu_3_mom[0], 1e-30)
vol_mean_final_mom = mu_4_mom[-1] / np.maximum(mu_3_mom[-1], 1e-30)

# ==================================================================================================================

# Optimisation : Ali
# STAGE 6: Effect of initial concentration and temperature
# Change ONE variable at a time and keep the other at its reference value:
#   Study A: vary c0, keep T = 15 C
#   Study B: vary T,  keep c0 = 8 g/kg

t_study = np.linspace(0, 600, 6001)     # 10 min, saved every 0.1 s


def run_batch(c0_case, T_case):
    """Run one batch. Return batch time, productivity, final size, new crystals."""
    c_star_case = solubility(T_case)

    sol_case = solve_ivp(pbe, (0, 600), np.append(f0, c0_case), method="BDF",
                         t_eval=t_study, args=(T_case,), rtol=1e-6, atol=1e-8)
    c_case = sol_case.y[N, :]
    f_final = sol_case.y[:N, -1]

    # Batch time = first saved time where 95% of the max yield is reached
    fraction = (c0_case - c_case) / (c0_case - c_star_case)
    t_95 = t_study[np.argmax(fraction >= 0.95)]

    productivity = 0.95 * (c0_case - c_star_case) / t_95 * 3600   # [g/(kg h)]
    mean_size = moment(f_final, 1) / moment(f_final, 0)            # [um]
    new_crystals = max(moment(f_final, 0) - moment(f0, 0), 0)      # [#/kg], max() removes round-off negatives

    return t_95, productivity, mean_size, new_crystals


# Stop each study at the first case where nuclei start to form
nuclei_limit = 1.0      # [#/kg] "first few nuclei"

# --- Study A: raise c0 at T = 15 C until nuclei appear ---
c0_values = []
prod_A = []
c0_case = 7.0
print()
print("=== PART 3 : OPTIMISATION STUDY RESULTS ===")
print("Study A: T = 15 C")
print(f"{'c0':<5} {'S0':<6} {'t95[s]':<8} {'Prod[g/kg/h]':<14} {'Size[um]':<10} {'New crystals':>12}")
while True:
    t_95, prod, size, new = run_batch(c0_case, 15)
    c0_values.append(c0_case)
    prod_A.append(prod)
    print(f"{c0_case:<5.1f} {c0_case / solubility(15):<6.2f} {t_95:<8.1f} "
          f"{prod:<14.0f} {size:<10.1f} {new:>12.2f}")
    if new >= nuclei_limit:
        print(f"First nuclei at c0 = {c0_case:.1f} g/kg")
        break
    c0_case = c0_case + 0.5

# --- Study B: lower T at c0 = 8 g/kg until nuclei appear ---
T_values = []
prod_B = []
T_case = 20.0
print()
print("Study B: c0 = 8 g/kg")
print(f"{'T':<5} {'S0':<6} {'t95[s]':<8} {'Prod[g/kg/h]':<14} {'Size[um]':<10} {'New crystals':>12}")
while True:
    t_95, prod, size, new = run_batch(8, T_case)
    T_values.append(T_case)
    prod_B.append(prod)
    print(f"{T_case:<5.1f} {8 / solubility(T_case):<6.2f} {t_95:<8.1f} "
          f"{prod:<14.0f} {size:<10.1f} {new:>12.2f}")
    if new >= nuclei_limit:
        print(f"First nuclei at T = {T_case:.1f} C")
        break
    T_case = T_case - 1.0

# --- Optimal conditions ---
# The optimum is the last case BEFORE nuclei appeared (second-to-last in each list)
c0_opt = c0_values[-2]
T_opt = T_values[-2]

t_95_A, prod_A_opt, size_A, new_A = run_batch(c0_opt, 15)
t_95_B, prod_B_opt, size_B, new_B = run_batch(8, T_opt)

print()
print("\nOptimal conditions (no significant nucleation)")
print(f"Study A: c0 = {c0_opt} g/kg at T = 15 C")
print(f"   S0 = {c0_opt / solubility(15):<6.2f}"
      f"  t95 = {t_95_A:<6.1f} s"
      f"  Productivity = {prod_A_opt:<6.0f} g/(kg h)"
      f"  Size = {size_A:<6.1f} um"
      f"  New crystals = {new_A:<6.2f} per kg")

print(f"Study B: T = {T_opt} C at c0 = 8 g/kg")
print(f"   S0 = {8 / solubility(T_opt):<6.2f}"
      f"  t95 = {t_95_B:<6.1f} s"
      f"  Productivity = {prod_B_opt:<6.0f} g/(kg h)"
      f"  Size = {size_B:<6.1f} um"
      f"  New crystals = {new_B:<6.2f} per kg")

# ============================================================
# PSD comparison: seeds, reference run, optimal run
# Optimum: keep T at the reference 15 C and raise c0 up to the metastable limit
T_best = 15.0
S_lim = 2.135      # S0 where nucleation starts (1 new crystal per kg)
c0_best = round(S_lim * solubility(T_best), 1)      # = 12.3 g/kg

sol_best = solve_ivp(pbe, (0, 600), np.append(f0, c0_best), method="BDF",
                     args=(T_best,), rtol=1e-6, atol=1e-8)
f_best = sol_best.y[:N, -1]

labels = ["Seeds",
          "Reference: c0 = 8 g/kg, T = 15 C",
          f"Optimal: c0 = {c0_best} g/kg, T = {T_best:.0f} C"]


# --- Results at the optimal conditions ---
c_best = sol_best.y[N, :]
crystal_mass_best = rho_c * kv * moment(f_best, 3)
solute_start = c_best[0] + rho_c * kv * moment(f0, 3)
solute_end = c_best[-1] + crystal_mass_best
t_95_best, prod_best, size_best, new_best = run_batch(c0_best, T_best)

print()
print("Results at the optimal conditions")
print("Optimal c0                      [g/kg]   =", c0_best)
print("Optimal T                       [C]      =", T_best)
print("Total solute start / end        [g/kg]   =", round(solute_start, 4), "/", round(solute_end, 4))
print("Mean size m1/m0                 [um]     =", round(moment(f_best, 1) / moment(f_best, 0), 1))
print("Productivity                    [g/(kg h)] =", round(prod_best))
print("Final crystal mass              [g/kg]   =", round(crystal_mass_best, 2))

# ==================================================================================================================
# Plot 1 graph of combined figures (7 x 5 inches)
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
ax_a, ax_b = axes[0, 0], axes[0, 1]
ax_c, ax_d = axes[1, 0], axes[1, 1]

# (a) Kinetics: Growth Rate (G) and Nucleation Rate (J) vs. S
S_smooth = np.linspace(min(S_data), max(S_data), 200)
G_fit = G_model(S_smooth, *popt_G)
J_fit = J_model(S_smooth, *popt_J)

color_G = 'tab:blue'
l1_a, = ax_a.plot(S_smooth, G_fit, color=color_G, lw=1.6, label='G fit')
s1_a = ax_a.scatter(S_data, G_data, color=color_G, marker='o', s=18, zorder=5, label='G exp')
ax_a.set_xlabel('Supersaturation S [-]', fontsize=5)
ax_a.set_ylabel('G [μm s⁻¹]', color=color_G, fontsize=5)
ax_a.tick_params(axis='y', labelcolor=color_G, labelsize=7)
ax_a.tick_params(axis='x', labelsize=7)
ax_a.grid(True, linestyle='--', alpha=0.4)

ax_a2 = ax_a.twinx()
color_J = 'tab:red'
l2_a, = ax_a2.plot(S_smooth, J_fit, '--', color=color_J, lw=1.6, label='J fit')
s2_a = ax_a2.scatter(S_data, J_data, color=color_J, marker='s', s=18, zorder=5, label='J exp')
ax_a2.set_ylabel('J [s⁻¹ kg⁻¹]', color=color_J, fontsize=5)
ax_a2.tick_params(axis='y', labelcolor=color_J, labelsize=7)

handles_a = [s1_a, l1_a, s2_a, l2_a]
ax_a.legend(handles_a, [h.get_label() for h in handles_a], loc='upper left',
            fontsize=6.2, framealpha=0.85, ncol=2)
ax_a.set_title('(a) Kinetic Fits vs. S', fontsize=8.5, fontweight='bold', pad=4)

# # (b) Reference Dynamics: Crystal Mass & Solute Concentration 
t_plot_max = 130.0
color_mass = 'tab:blue'
l1_b, = ax_b.plot(ts, crystal_mass_s, color=color_mass, lw=1.6, label='Mass (MoL)')
ax_b.set_xlim(0, t_plot_max)
ax_b.set_xlabel('Time t [s]', fontsize=5)
ax_b.set_ylabel('Crystal mass [g]', color=color_mass, fontsize=5)
ax_b.tick_params(axis='y', labelcolor=color_mass, labelsize=7)
ax_b.tick_params(axis='x', labelsize=7)
ax_b.grid(True, linestyle='--', alpha=0.4)

ax_b2 = ax_b.twinx()
color_conc = 'tab:orange'
l3_b, = ax_b2.plot(ts, cs, color=color_conc, lw=1.6, label='c (MoL)')
ax_b2.set_ylabel('Conc. c [g kg⁻¹]', color=color_conc, fontsize=5)
ax_b2.tick_params(axis='y', labelcolor=color_conc, labelsize=7)

handles_b = [l1_b, l3_b]
ax_b.legend(handles_b, [h.get_label() for h in handles_b], loc='center right',
            fontsize=6.2, framealpha=0.85)
ax_b.set_title('(b) Reference Mass & Solute Dynamics', fontsize=8.5, fontweight='bold', pad=4)

# (c) Operating Studies: c0 and T vs. Productivity 
prod_ref = prod_A[c0_values.index(8)]
color_c0 = 'tab:blue'
p1_c, = ax_c.plot(prod_A, c0_values, 'o-', color=color_c0, ms=3.5, lw=1.4, label='c₀ (T=15 °C)')
r1_c, = ax_c.plot(prod_ref, 8, 'r*', ms=7, label='Ref (8 g/kg, 15 °C)')
ax_c.set_xlabel('Productivity [g kg⁻¹ h⁻¹]', fontsize=5)
ax_c.set_ylabel('Initial c₀ [g kg⁻¹]', color=color_c0, fontsize=5)
ax_c.tick_params(axis='y', labelcolor=color_c0, labelsize=7)
ax_c.tick_params(axis='x', labelsize=7)
ax_c.grid(True, linestyle='--', alpha=0.4)

ax_c2 = ax_c.twinx()
color_T = 'tab:orange'
p2_c, = ax_c2.plot(prod_B, T_values, 's-', color=color_T, ms=3.5, lw=1.4, label='T (c₀=8 g/kg)')
ax_c2.plot(prod_ref, 15, 'r*', ms=7)
ax_c2.set_ylabel('Temperature T [°C]', color=color_T, fontsize=5)
ax_c2.tick_params(axis='y', labelcolor=color_T, labelsize=7)

handles_c = [p1_c, p2_c, r1_c]
ax_c.legend(
    handles_c,
    [h.get_label() for h in handles_c],
    loc='upper center',
    fontsize=4.5,
    framealpha=0.85,
    handlelength=1.0,
    handletextpad=0.3,
    labelspacing=0.2,
    borderpad=0.25
)

ax_c.set_title('(c) Effect of c₀ and T on Productivity', fontsize=8.5, fontweight='bold', pad=4)

# (d) Crystal Size Distribution (CSD)
for f, label in zip([f0, f_end, f_best], labels):
    mean_size = moment(f, 1) / moment(f, 0)
    ax_d.plot(L, f, lw=1.5, label=f'{label} (L̄={mean_size:.0f} μm)')

ax_d.set_xlabel('Crystal size L [μm]', fontsize=5)
ax_d.set_ylabel('Number density [# μm⁻¹ kg⁻¹]', fontsize=5)
ax_d.set_xlim(0, 300)
ax_d.set_ylim(0, max(f0) * 1.18)  # adds headroom so the peak stays completely clear
ax_d.tick_params(labelsize=7)
ax_d.grid(True, linestyle='--', alpha=0.4)

# Ultra-compact legend box
ax_d.legend(
    fontsize=3.5,
    loc='upper right',
    framealpha=0.85,
    handlelength=0.9,
    handletextpad=0.3,
    labelspacing=0.2,
    borderpad=0.2
)
ax_d.set_title('(d) CSD Evolution', fontsize=8.5, fontweight='bold', pad=4)

fig.subplots_adjust(wspace=0.48, hspace=0.45)
plt.savefig('Figure1_Combined.pdf', dpi=300, bbox_inches='tight')
plt.show()