# Formulation Coursework 2026/2027
# Group 12 members:
# Nurin Amirah Binti Azmi (Student ID: 14539377)
# Ali Al Sarhani (Student ID: 14557811)
#
# Main objectives: 
# To mathematically model, simulate, and optimize the batch cooling crystallization process for the Optimus fungicide

# Library required for the codes
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from scipy.optimize import solve_ivp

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

print("\n=== PARAMETERS VALUES ===")
print(f"Estimated parameters for Growth Rate (G): k1 = {k1_est:.2f} μm s^-1, k2 = {k2_est:.2f}")
print(f"Estimated parameters for Nucleation Rate (J): A = {A_est:.2e} s^-1 kg^-1, B = {B_est:.2f}")

# ==================================================================================================================

# PART 2 : DYNAMIC OF REFERENCE PROCESS
# Method of Lines : Ali 

# ===========================================================================================================

# Method of Moments
# REMINDER : DEFINE ALL THE NAME OF THE VARIABLES (make sure coherent with Ali's names of variables too)
# sigma_1, L_centers, L_bar, m_0, rho_c, k_v, delta_L, c_0, temperature, solubility, k1, k2, A, B, t_max, t_eval

def simulation_method_of_moments():
    # Initial seed distribution (same initial seed bed as MoL)
    gauss = (1.0 / (sigma_1 * np.sqrt(2.0 * np.pi))) * np.exp(-((L_centers - L_bar) ** 2) / (2.0 * sigma_1 ** 2))
    f_0 = (m_0 / (rho_c * k_v * np.sum(L_centers ** 3 * gauss * delta_L))) * gauss

    # Initial moments mu_0, mu_1, mu_2, mu_3, mu_4 from initial CSD f_0
    mu_0_init = np.sum(f_0 * delta_L)
    mu_1_init = np.sum((L_centers ** 1) * f_0 * delta_L)
    mu_2_init = np.sum((L_centers ** 2) * f_0 * delta_L)
    mu_3_init = np.sum((L_centers ** 3) * f_0 * delta_L)
    mu_4_init = np.sum((L_centers ** 4) * f_0 * delta_L)

    y0_mom = np.array([c_0, mu_0_init, mu_1_init, mu_2_init, mu_3_init, mu_4_init])

    def mom_system(t, y):
        c = y[0]
        mu_0, mu_1, mu_2, mu_3, mu_4 = y[1], y[2], y[3], y[4], y[5]

        # Current variables at time t
        T = temperature(t)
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
        dc_dt = -3.0 * rho_c * k_v * G * mu_2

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

crystal_mass_mom = rho_c * k_v * mu_3_mom

# Number-weighted average length
num_mean_init_mom = mu_1_mom[0] / np.maximum(mu_0_mom[0], 1e-30)
num_mean_final_mom = mu_1_mom[-1] / np.maximum(mu_0_mom[-1], 1e-30)

# Volume-weighted average length
vol_mean_init_mom = mu_4_mom[0] / np.maximum(mu_3_mom[0], 1e-30)
vol_mean_final_mom = mu_4_mom[-1] / np.maximum(mu_3_mom[-1], 1e-30)

# ==================================================================================================================

# Optimisation : Ali

# ==================================================================================================================

# will combine all 4 sub-plot in 1 plot at the end of the coding
# Plot 1 : Nucleation and growth rate vs. supersaturation
# Single combined plot with dual y-axes (Growth Rate on left, Nucleation Rate on right)
fig, ax1 = plt.subplots(figsize=(8.5, 5.2))

S_smooth = np.linspace(min(S_data), max(S_data), 200)
G_fit = G_model(S_smooth, *popt_G)
J_fit = J_model(S_smooth, *popt_J)

# Left y-axis: Growth Rate (G)
color_G = 'tab:blue'
l1, = ax1.plot(S_smooth, G_fit, color=color_G, linewidth=2.2, label='Fitted Model G(S)')
s1 = ax1.scatter(S_data, G_data, color=color_G, marker='o', s=45, zorder=5, label='Experimental Data G')
ax1.set_xlabel('Supersaturation S [-]', fontsize=11)
ax1.set_ylabel('Growth Rate G [μm s⁻¹]', color=color_G, fontsize=11)
ax1.tick_params(axis='y', labelcolor=color_G)
ax1.grid(True, linestyle='--', alpha=0.5)

# Right y-axis: Nucleation Rate (J)
ax2 = ax1.twinx()
color_J = 'tab:red'
l2, = ax2.plot(S_smooth, J_fit, '--', color=color_J, linewidth=2.2, label='Fitted Model J(S)')
s2 = ax2.scatter(S_data, J_data, color=color_J, marker='s', s=45, zorder=5, label='Experimental Data J')
ax2.set_ylabel('Nucleation Rate J [s⁻¹ kg⁻¹]', color=color_J, fontsize=11)
ax2.tick_params(axis='y', labelcolor=color_J)

# Combined legend for all 4 series
handles = [s1, l1, s2, l2]
labels = [h.get_label() for h in handles]
ax1.legend(handles, labels, loc='upper left', fontsize=9.5, framealpha=0.9)

plt.title('Growth Rate (G) and Nucleation Rate (J) vs. Supersaturation (S)', fontsize=12)
plt.tight_layout()
plt.savefig('Kinetic_Parameter_Fit.pdf', bbox_inches='tight')
plt.show()

# Plot 2 : Evolution of crystal mass and solute with time
# Plot 3 : Study case of concentration and temperature with productivity
# Plot 4 : CSD of initial case, reference and optimised