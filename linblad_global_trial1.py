#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm
#%%
def sigma_x():
    return np.array([[0,1],[1,0]])
def sigma_y():
    #return np.array([[0,-1j],[1j,0]])On the paper they use another convention for the signs
    return -1j*np.outer([0,1],[[1],[0]]) + 1j*np.outer([1,0],[[0],[1]]) 
def sigma_z():
    #return np.array([[1,0],[0,-1]]) On the paper they use another convention for the signs
    return np.outer([0,1],[[0],[1]]) - np.outer([1,0],[[1],[0]]) 

def sigma_minus():
    return np.outer([1,0],[[0], [1]])
def sigma_plus():
    return np.outer([0,1],[[1], [0]])

def I():
    return np.eye(2, dtype=complex)

def conmuntator(A,B):
    return A@B - B@A
def anti_conmuntator(A,B):
    return A@B + B@A

def expected_sigma_z(rho00,rho01,rho10,rho11):
    rho = np.array([[rho00,rho01],[rho10,rho11]])
    return np.trace(rho@sigma_z())
def expected_sigma_y(rho00,rho01,rho10,rho11):
    rho = np.array([[rho00,rho01],[rho10,rho11]])
    return np.trace(rho@sigma_y())
def expected_sigma_x(rho00,rho01,rho10,rho11):
    rho = np.array([[rho00,rho01],[rho10,rho11]])
    return np.trace(rho@sigma_x())

def RZ(alpha):
    Z = -sigma_z()
    return(expm(-1j * alpha / 2 *Z))

def RY(alpha):
    Y = -sigma_y()
    return(expm(-1j * alpha / 2 *Y))

def partial_trace(rho, dims, subsystem):
    dA, dB = dims
    rho = rho.reshape(dA, dB, dA, dB)

    if subsystem == 0:  # trazar A
        return np.trace(rho, axis1=0, axis2=2)
    elif subsystem == 1:  # trazar B
        return np.trace(rho, axis1=1, axis2=3)



def Linblad(t, rho, H,Gamma,omega, T):
    rho = rho.reshape((3, 3))
    s = np.array([[1,0,0],[0,1,0],[0,0,1]])
    linblad = -1j*conmuntator(H,rho)
    for i in range (3):
        if T == 0:
            n_B = 0
        else:
            n_B = 1/(np.exp(omega[i]/T)-1)
        if (i<2):
            V1 = np.outer(s[i+1], s[i]) * np.sqrt(n_B)
            V2 = np.outer(s[i], s[i+1]) * np.sqrt(n_B + 1)
        else:
            V1 = np.outer(s[i],s[0].T)*np.sqrt(n_B)
            V2 = np.outer(s[0],s[i].T)*np.sqrt(n_B+1)
        linblad += Gamma[i]*(V1@rho@(V1.conj().T) - 1/2*anti_conmuntator((V1.conj().T)@V1,rho)) +  Gamma[i]*(V2@rho@(V2.conj().T) - 1/2*anti_conmuntator((V2.conj().T)@V2,rho))
    return linblad.flatten()

#%%
class Exact_solution_global_trial1:
    '''
    Class to obtain the exact solution of linblad equation given a single oscillator with H = omega/2 sigma_z and L = sigma^-.
    The expected values of sigma_x, sigma_y, sigma_z are obtained from t = 0 to t= t_max.

    Parameters
    ----------
    omega: list(float)
        Frequencies of the system [w0,w1,w0+w1]
    Gamma: list (float)
        3 Parameters of Linblad equation (strength of the coupling with the system) for the three transitions of the three level system
    t_max: float, optional
        The solution will be given from t= 0 to t= tmax. Default value 30.
    n_points: int, optional
        Number of points that will be extracted from the solution. Default value 1000.

    '''
    def __init__(self, omega, Gamma, T, delta_t = 0.25,t_max =30,n_points = 1000, trott = True):
        self.omega = omega
        self.Gamma = Gamma
        self.t_max = t_max
        self.n_points = n_points
        self.T = T
        self.delta_t = delta_t
        self.trott = trott
   


    def solve(self):
        print(self.omega)
        H = np.eye(3)
        E = [0,self.omega[0],self.omega[2]]
        for i in range(3):
            H[i,i] =E[i]
        state_0 = np.array([1, 0,0], dtype=complex)
        rho_0 = np.outer(state_0, state_0.conj().T)
        solutions = solve_ivp(Linblad,[0,self.t_max], rho_0.flatten(), args=(H, self.Gamma,self.omega,self.T), t_eval=np.linspace(0,self.t_max,self.n_points))
        return solutions
    
    def expected_values(self):
        solutions = self.solve()
        rho_00 = solutions.y[0]
        rho_11 = solutions.y[4]
        rho_22 = solutions.y[8]
        time = solutions.t

        rho_final = solutions.y[:, -1].reshape(3, 3)


        print("Ultimate density matrix:")
        print(rho_final)
        return [time,rho_00,rho_11,rho_22]

    def save_file(self):
        time_cont, rho_00,rho_11,rho_22 = self.expected_values()

        data = np.column_stack((np.real(time_cont), np.real(rho_00), np.real(rho_11),np.real(rho_22)))

        np.savetxt(
        f"linblad_global_trial1_omega0_{self.omega[0]:.2f}_omega1_{self.omega[1]:.2f}_Gamma0_{self.Gamma[0]:.2f}_Gamma1_{self.Gamma[1]:.2f}_Gamma2_{self.Gamma[2]:.2f}_T_{self.T:.2f}.txt",
        data,
        header="t rho_00 rho_11 rho_22",
        fmt="%.10f"
            )
    
    def plot_expectedval(self):
        time,  rho_00,rho_11,rho_22 = self.expected_values()
        plt.title(rf'Linblad Equation for a single oscillator. T = {self.T}')
        plt.plot(time, rho_00, label=rf'$ \rho_{{00}}$')
        plt.plot(time, rho_11, label=rf'$\rho_{{11}}$')
        plt.plot(time, rho_22, label=rf'$\rho_{{22}}$')
        plt.xlabel('Time')
        plt.ylabel('Expected Value')
        plt.legend()
        plt.show()

    def plot_expectedval_temperature(self):

        temperatures = [0, 0.25, 0.5, 1]

        colors = ['tab:blue', 'tab:orange', 'tab:green']

        fig, ax = plt.subplots(figsize=(9, 6))

        for j, T in enumerate(temperatures):

            self.T = T
            time, rho_00, rho_11, rho_22 = self.expected_values()

            T_scale = np.log1p(T)
            alpha = 0.3 + 0.7 * T_scale / np.log1p(max(temperatures))

            ax.plot(time, rho_00, color=colors[0], alpha=alpha)
            ax.plot(time, rho_11, color=colors[1], alpha=alpha)
            ax.plot(time, rho_22, color=colors[2], alpha=alpha)

        ax.set_xlabel('Time', fontsize = 14)
        ax.set_ylabel('Population', fontsize = 14)
        ax.set_title('Lindblad - Populations for three level system with bosonic bath', fontsize = 16)

        # Legend for populations (colors)
        population_handles = [
            plt.Line2D([0], [0], color=colors[0], lw=2, label=r'$\rho_{00}$'),
            plt.Line2D([0], [0], color=colors[1], lw=2, label=r'$\rho_{11}$'),
            plt.Line2D([0], [0], color=colors[2], lw=2, label=r'$\rho_{22}$')
        ]

        legend1 = ax.legend(
            handles=population_handles,
            title='Populations',
            loc='upper left',
            bbox_to_anchor=(1.02, 1)
        )

        ax.add_artist(legend1)

        # Legend for temperatures (transparency)
        temp_handles = []

        for j, T in enumerate(temperatures):

            alpha = 0.3 + 0.7 * j / (len(temperatures) - 1)

            temp_handles.append(
                plt.Line2D(
                    [0], [0],
                    color='black',
                    lw=2,
                    alpha=alpha,
                    label=f'T = {T}'
                )
            )

        ax.legend(
            handles=temp_handles,
            title='Temperature',
            loc='upper left',
            bbox_to_anchor=(1.02, 0.45)
        )

        plt.tight_layout()
        plt.show()


    def plot_expectedval_temperature_2(self):

        temperatures = [0, 0.25, 0.5, 1]

        colors = ['tab:blue', 'tab:orange', 'tab:green']
        linestyles = ['-', '--', ':', '-.']

        fig, ax = plt.subplots(figsize=(9, 6))

        for j, T in enumerate(temperatures):

            self.T = T
            time, rho_00, rho_11, rho_22 = self.expected_values()

            ax.plot(time, rho_00, color=colors[0], linestyle=linestyles[j])
            ax.plot(time, rho_11, color=colors[1], linestyle=linestyles[j])
            ax.plot(time, rho_22, color=colors[2], linestyle=linestyles[j])

        ax.set_xlabel('Time', fontsize = 14)
        ax.set_ylabel('Population', fontsize = 14)
        ax.set_title('Lindblad - Populations for three level system with bosonic bath', fontsize = 16)

        # Legend for populations (colors)
        population_handles = [
            plt.Line2D([0], [0], color=colors[0], lw=2, label=r'$\rho_{00}$'),
            plt.Line2D([0], [0], color=colors[1], lw=2, label=r'$\rho_{11}$'),
            plt.Line2D([0], [0], color=colors[2], lw=2, label=r'$\rho_{22}$')
        ]

        legend1 = ax.legend(
            handles=population_handles,
            title='Populations',
            loc='upper left',
            bbox_to_anchor=(1.02, 1)
        )

        ax.add_artist(legend1)

        # Legend for temperatures (line styles)
        temp_handles = [
            plt.Line2D([0], [0], color='black', lw=2,
                    linestyle=linestyles[j], label=f'T = {T}')
            for j, T in enumerate(temperatures)
        ]

        ax.legend(
            handles=temp_handles,
            title='Temperature',
            loc='upper left',
            bbox_to_anchor=(1.02, 0.45)
        )

        plt.tight_layout()
        plt.show()

    def V(self):
        s = np.array([[1,0,0],[0,1,0],[0,0,1]])
        sol = []
        for i in range (3):
            if self.T == 0:
                n_B = 0
            else:
                n_B = 1/(np.exp(self.omega[i]/self.T)-1)
            if (i<2):
                V1 = np.outer(s[i+1], s[i])
                V2 = np.outer(s[i], s[i+1]) 
            else:
                V1 = np.outer(s[i],s[0].T)
                V2 = np.outer(s[0],s[i].T)
            gi = np.sqrt(self.Gamma[i]*(2*n_B + 1)/self.delta_t)
            if(i==0):
                splus = np.kron(sigma_plus(),np.kron(I(),I()))
                sminus = np.kron(sigma_minus(),np.kron(I(),I()))
            if (i==1):
                splus = np.kron(I(),np.kron(sigma_plus(),I()))
                sminus = np.kron(I(),np.kron(sigma_minus(),I()))
            if (i==2):
                splus = np.kron(I(),np.kron(I(),sigma_plus()))
                sminus = np.kron(I(),np.kron(I(),sigma_minus()))

            sol.append(gi*(np.kron(V2,splus) + np.kron(V1,sminus)))
        return sol
        
    def U(self,Hstate):
        H = np.kron(Hstate,np.kron(I(),np.kron(I(),I())))
        if self.trott==True:
            V0 = self.V()[0]
            V1 = self.V()[1]
            V2 = self.V()[2]
            sol =(expm(-1j *H  *self.delta_t))@(expm(-1j * V0 *self.delta_t))@(expm(-1j * V1 *self.delta_t))@(expm(-1j * V2 *self.delta_t))
        else:
            V_total = self.V()[0] + self.V()[1] + self.V()[2]
            sol =(expm(-1j *H  *self.delta_t))@(expm(-1j * V_total *self.delta_t))

        return sol

    def collision_map(self,H,rho):
        pA0= 1/(1+np.exp(-self.omega[0]/self.T))
        pA1= 1/(1+np.exp(-self.omega[1]/self.T))
        pA2= 1/(1+np.exp(-self.omega[2]/self.T))
        rho_ancilla1 = np.array([[pA0,0],[0,1-pA0]])
        rho_ancilla2 = np.array([[pA1,0],[0,1-pA1]])
        rho_ancilla3 = np.array([[pA2,0],[0,1-pA2]])
        rho_ancilla = np.kron(rho_ancilla1,np.kron(rho_ancilla2, rho_ancilla3))
        state = np.kron(rho,rho_ancilla)
        final_state =  self.U(H)@state@(self.U(H).conj().T)
        return partial_trace(final_state, (3, 8), 1)

    def solve_RI(self):
        H = np.eye(3)
        E = [0,self.omega[0],self.omega[2]]
        for i in range(3):
            H[i,i] =E[i]
        state_0 = np.array([1, 0,0], dtype=complex)
        rho_0 = np.outer(state_0, state_0.conj().T)
        niter = int(self.t_max/self.delta_t)+1
        rho = [rho_0]
        for i in range(1,niter):
            rho.append(self.collision_map(H,rho[i-1]))
        time = np.arange(len(rho)) * self.delta_t

        rho_00 = [r[0,0].real for r in rho]
        rho_11 = [r[1,1].real for r in rho]
        rho_22 = [r[2,2].real for r in rho]


        return time, rho_00, rho_11, rho_22
    def plot_expectedval_collision(self):
        time,  rho_00,rho_11,rho_22 = self.solve_RI()
        plt.title(rf'Collision model. T = {self.T}')
        plt.plot(time, rho_00, label=rf'$ \rho_{{00}}$')
        plt.plot(time, rho_11, label=rf'$\rho_{{11}}$')
        plt.plot(time, rho_22, label=rf'$\rho_{{22}}$')
        plt.xlabel('Time')
        plt.ylabel('Expected Value')
        plt.legend()
        plt.show()

    def plot_expectedval_collision_lindblad(self):
        time_RI, rho_00_RI, rho_11_RI, rho_22_RI = self.solve_RI()
        time, rho_00, rho_11, rho_22 = self.expected_values()

        plt.title(rf'Collision model. T = {self.T}')

        # rho_00: azul
        plt.plot(time, rho_00, color='tab:blue',
                label=r'$\rho_{00}$')
        plt.scatter(time_RI, rho_00_RI, color='tab:blue',
                    marker='o', label=r'$\rho_{00}$ (RI)')

        # rho_11: naranja
        plt.plot(time, rho_11, color='tab:orange',
                label=r'$\rho_{11}$')
        plt.scatter(time_RI, rho_11_RI, color='tab:orange',
                    marker='o', label=r'$\rho_{11}$ (RI)')

        # rho_22: verde
        plt.plot(time, rho_22, color='tab:green',
                label=r'$\rho_{22}$')
        plt.scatter(time_RI, rho_22_RI, color='tab:green',
                    marker='o', label=r'$\rho_{22}$ (RI)')

        plt.xlabel('Time')
        plt.ylabel('Expected Value')

        plt.legend()
        plt.tight_layout()
        plt.show()

    def V_2(self):
        s = np.array([[1,0,0],[0,1,0],[0,0,1]])
        sol = []
        for i in range (3):
            if self.T == 0:
                n_B = 0
            else:
                n_B = 1/(np.exp(self.omega[i]/self.T)-1)
            if (i<2):
                V1 = np.outer(s[i+1], s[i])
                V2 = np.outer(s[i], s[i+1]) 
            else:
                V1 = np.outer(s[i],s[0].T)
                V2 = np.outer(s[0],s[i].T)
            gi = np.sqrt(self.Gamma[i]*(2*n_B + 1)/self.delta_t)
            splus = sigma_plus()
            sminus = sigma_minus()
            sol.append(gi*(np.kron(V2,splus) + np.kron(V1,sminus)))
        return sol

    
    def collision_map_2(self,H,rho):
        pA0= 1/(1+np.exp(-self.omega[0]/self.T))
        pA1= 1/(1+np.exp(-self.omega[1]/self.T))
        pA2= 1/(1+np.exp(-self.omega[2]/self.T))
        rho_ancilla1 = np.array([[pA0,0],[0,1-pA0]])
        rho_ancilla2 = np.array([[pA1,0],[0,1-pA1]])
        rho_ancilla3 = np.array([[pA2,0],[0,1-pA2]])
        state1 = np.kron(rho,rho_ancilla1)
        H =  np.kron(H,I())
        V0 = self.V_2()[0]
        V1 = self.V_2()[1]
        V2 = self.V_2()[2]
        UH =(expm(-1j *H  *self.delta_t))
        U0=(expm(-1j * V0 *self.delta_t))
        U1=(expm(-1j * V1 *self.delta_t))
        U2 = (expm(-1j * V2 *self.delta_t))
        final_state1 =  ((U0)@state1@((U0).conj().T))
        state2 = np.kron(partial_trace(final_state1, (3, 2), 1),rho_ancilla2)
        final_state2 =  (U1@state2@(U1.conj().T))
        state3 = np.kron(partial_trace(final_state2, (3, 2), 1),rho_ancilla3)
        final_state3 =  ((UH@U2)@state3@((UH@U2).conj().T))
        return partial_trace(final_state3, (3, 2), 1)

    
    def solve_RI_2(self):
        H = np.eye(3)
        E = [0,self.omega[0],self.omega[2]]
        for i in range(3):
            H[i,i] =E[i]
        state_0 = np.array([1, 0,0], dtype=complex)
        rho_0 = np.outer(state_0, state_0.conj().T)
        niter = int(self.t_max/self.delta_t)+1
        rho = [rho_0]
        for i in range(1,niter):
            rho.append(self.collision_map_2(H,rho[i-1]))
        time = np.arange(len(rho)) * self.delta_t

        rho_00 = [r[0,0].real for r in rho]
        rho_11 = [r[1,1].real for r in rho]
        rho_22 = [r[2,2].real for r in rho]
    
        return time, rho_00, rho_11, rho_22
    def plot_expectedval_collision2(self):
        time,  rho_00,rho_11,rho_22 = self.solve_RI_2()
        plt.title(rf'Collision model. T = {self.T}')
        plt.plot(time, rho_00, label=rf'$ \rho_{{00}}$')
        plt.plot(time, rho_11, label=rf'$\rho_{{11}}$')
        plt.plot(time, rho_22, label=rf'$\rho_{{22}}$')
        plt.xlabel('Time')
        plt.ylabel('Expected Value')
        plt.legend()
        plt.show()
    
    def plot_expectedval_collision2_lindblad(self):
            time_RI, rho_00_RI, rho_11_RI, rho_22_RI = self.solve_RI_2()
            time, rho_00, rho_11, rho_22 = self.expected_values()
    
            plt.title(rf'Collision model. T = {self.T}')
    
            # rho_00: azul
            plt.plot(time, rho_00, color='tab:blue',
                    label=r'$\rho_{00}$')
            plt.scatter(time_RI, rho_00_RI, color='tab:blue',
                        marker='o', label=r'$\rho_{00}$ (RI)')
    
            # rho_11: naranja
            plt.plot(time, rho_11, color='tab:orange',
                    label=r'$\rho_{11}$')
            plt.scatter(time_RI, rho_11_RI, color='tab:orange',
                        marker='o', label=r'$\rho_{11}$ (RI)')
    
            # rho_22: verde
            plt.plot(time, rho_22, color='tab:green',
                    label=r'$\rho_{22}$')
            plt.scatter(time_RI, rho_22_RI, color='tab:green',
                        marker='o', label=r'$\rho_{22}$ (RI)')
    
            plt.xlabel('Time')
            plt.ylabel('Expected Value')
    
            plt.legend()
            plt.tight_layout()
            plt.show()
    
# %%
for T in [0.01,0.25,0.5,1]:
    Exact_solution_global_trial1(omega = [0.5,0.5,1], Gamma = [0.1,0.1,0.1],T = T ).save_file()

# %%
for T in [0.01,0.25,0.5,1]:
    #Exact_solution_global_trial1(omega = [0.5,0.5,1], Gamma = [0.25,0.25,0.1],delta_t=0.25,t_max=15,T = T ).plot_expectedval()

    #Exact_solution_global_trial1(omega = [0.5,0.5,1], Gamma = [0.25,0.25,0.1],delta_t=0.25,t_max=15,T = T ).plot_expectedval_collision2()
    Exact_solution_global_trial1(omega = [0.5,0.5,1], Gamma = [0.25,0.25,0.1],delta_t=0.5,t_max=15,T = T, trott=True ).plot_expectedval_collision2_lindblad()


# %%
