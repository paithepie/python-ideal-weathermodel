#=================================================================
#               I M P O R T   O F   L I B R A R I E S            #
#=================================================================

import numpy as np
from numpy import pi
from scipy.special import gamma as GammaF
import metpy.calc as mpcalc

threshold = 1e-20
#--------- Extra assumptsions------------
# saturation vapor pressure based on magnus
# both gives value in Pa
plv_F = lambda T: 610.94*np.exp(17.625*(T-273.15)/(T-30.11))    # T in Kelvin: vapor saturation, e, is given by dew point temperature
piv_F = lambda T: 611.21*np.exp(22.587*(T-273.15)/(T+0.71))


# ---------------------------------Supersaturation from S08---------------------------------
S_F = lambda T, Td: plv_F(Td)/plv_F(T) - 1     # Supersaturation = RH - 1 =  e/e_s -1
Si_F = lambda T, Td: plv_F(Td)/piv_F(T) - 1      # as approximated by NOAA
# Si_F = lambda T, S: S * plv_F(T)/piv_F(T)        # 
# see: http://www.atmo.arizona.edu/students/courselinks/spring08/atmo336s1/courses/fall13/atmo551a/Site/ATMO_451a_551a_files/ColdClouds.pdf

#=================================================================
#                              CLASSES                           #
#=================================================================
# ---------------------------------precipitation class---------------------------------
class PrecipitationType:
    def __init__(self, a, b, c, alpha, beta, gamma, nu, mu, xmin, xmax, av=None, bv=None, sigma=0.0):
        self.a = a
        self.b = b
        self.c = c
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.nu = nu
        self.mu = mu
        self.xmin = xmin
        self.xmax = xmax
        self.av = av  # Ventilation coefficient (optional)
        self.bv = bv  # Ventilation coefficient (optional)
        self.sigma = sigma   # Variance of fallspeed (optional)

class Cloud(PrecipitationType):
    def __init__(self):
        super().__init__(
            a=0.124, b=1/3, c=2.0,
            alpha=3.75e5, beta=2/3, gamma=1,
            nu=1.0, mu=1.0,
            xmin=4.20e-15, xmax=1.00e-11,
            av=0.78, bv=0.308
        )

class Rain(PrecipitationType):
    def __init__(self):
        super().__init__(
            a=0.124, b=1/3, c=2.0,
            alpha=159.0, beta=0.266, gamma=1/2,
            nu=-2/3, mu=1/3,
            xmin=2.60e-10, xmax=5.00e-6,
            av=0.78, bv=0.308
        )

class Ice(PrecipitationType):
    def __init__(self):
        super().__init__(
            a=0.217, b=0.302, c=pi,
            alpha=317.0, beta=0.363, gamma=1/2,
            nu=1.0, mu=1/3,
            xmin=1.00e-12, xmax=1.00e-7,
            av=0.86, bv=0.280,
            sigma = 0.2
        )

class Snow(PrecipitationType):
    def __init__(self):
        super().__init__(
            a=8.156, b=0.526, c=2,
            alpha=27.7, beta=0.216, gamma=1/2,
            nu=1.0, mu=1/2,
            xmin=1.73e-9, xmax=1.00e-7,
            av=0.78, bv=0.308,
            sigma = 0.2
        )

class Graupel(PrecipitationType):
    def __init__(self):
        super().__init__(
            a=0.190, b=0.323, c=2,
            alpha=40.0, beta=0.230, gamma=1/2,
            nu=1.0, mu=1/3,
            xmin=2.60e-10, xmax=1.00e-4,
            av=0.78, bv=0.308
        )

#=================================================================
#                        MODEL CONSTANTS                         # 
#=================================================================
gravity = - 9.82             # gravity
x_star = 2.6 * 1e-10 # kg
r_star = 40e-6      # m minimum radius of rain drop
kc = 9.44 * 1e9 * 1e-6 # (c) m3/g2/s
kr = 5.78 * 1e3 *1e-6 # (c) m3/g/s
DT = 7.45e-2          # cm
# nu = 0.71
eps = 0.622
# ------*NEW*-------
rho0 = 1.225                 #[kg/m3] density of air
rho_w = 1000                 #[kg/m3] density of water
kcc = 4.44 * 1e9             #m3/(kg2*s)
kcr = 5.25                   #m3/(kg*s)  used in acretion SB06(7)
krr = 7.12                   #m3/(kg*s)
kappa_rr = 60.7              #kg^(-1/3) used for self collection
Dv = 3e-5                    #m2 s-1 diffusivity of water
Rv = 461.51                  #J kg-1 K-1 specific gas constant for water vapor
Ra = 287.05                  #J kg-1 K-1 specific gas constant for dry air
#----Break up
kbr = 1000                   #m^(-1) 
kappa_br = 2.3e3             #m^(-1)
Deq = 0.9e-3                 # equilibrium diameter

#----evaporation and melt
KT = 2.5e-2         # conductivity of heat [J m s-1 K-1]
Llv = 2.501e6       # latent heat of evaporation
Liv = 2.834e6       # latent heat of sublimation
Lil = 0.333e6       # latent heat of melting
T3 = 273.15         # temperature of freezing point
cp = 1005.70        # specific heat capacity for constant pressure
DTp = KT/(cp*rho0) 
#----ventilation
N_Sc = 0.71
nu_air = 1.4086 * 1e-5              # m2s-1 kinematic viscosity of air

#----sendimentation

aR = 9.65       # m s-1
bR = 10.3       # m s-1
cR = 600        # m-1

#----SB06 Appendix D
N0_min = 2.5e5
N0_max = 2e7
lambda_min = 1e3
lambda_max = 8e3       #1e4

N0_F = lambda Nr, x_tilde: np.max(N0_min, np.min(N0_max, Nr*(pi*rho_w/x_tilde)**(1/3)))
lambda_r_F = lambda N0, Lr: np.max(lambda_min, np.min(lambda_max, (pi*rho_w*N0/Lr)**(1/4)))



#=================================================================
#                           FUNCTIONS                            #
#=================================================================
# SB06A Appendix D
def lambda_r_and_xr_F(Lr, Nr, xr_min = x_star, xr_max=Rain().xmax):
    # Vectorized operations for arrays
    safe_Nr = np.where(Nr < 1e-10, 1e-10, Nr)
    safe_Lr = np.where(Lr < 1e-10, 1e-10, Lr)
    x_tilde = np.maximum(xr_min, np.minimum(xr_max, Lr / safe_Nr))
    N0 = np.maximum(N0_min, np.minimum(N0_max, Nr * (pi * rho_w / x_tilde)**(1/3)))
    lambda_r = np.maximum(lambda_min, np.minimum(lambda_max, (pi * rho_w * N0 / safe_Lr)**(1/4)))
    xr = np.maximum(xr_min, np.minimum(xr_max, Lr * lambda_r / N0))

    return lambda_r, xr

#-------------------------------density of air-------------------------------
def density_F(temperature, pressure, mixing_ratio):
    density = (
        eps * pressure * (1 + mixing_ratio) / (Ra*temperature*(mixing_ratio + eps))
    )
    return density

# -----------------------------------------------warm phase schemes-----------------------------------------------
# -----------------------------------------------warm phase schemes-----------------------------------------------
# -----------------------------------------------warm phase schemes-----------------------------------------------
# -----------------------------------------------warm phase schemes-----------------------------------------------

Phi_au_F = lambda tau: 400*tau**0.7 * (1 - tau**0.7)**3
Phi_ac_F = lambda tau: ( tau /(tau+5e-5))**4    # updated

def Phi_br_F(Dr):
    Phi_br_val = np.zeros_like(Dr)
    Phi_br_val[Dr < 0.35e-3] = -1.0
    br_mask = (0.35e-3 <= Dr) & (Dr <= Deq)
    Phi_br_val[br_mask] = kbr * (Dr[br_mask] - Deq)
    Dr[Dr > 100*Deq] = 100*Deq
    Phi_br_val[Deq<Dr] = 2 * (np.exp(kappa_br * (Dr[Deq<Dr] - Deq)) - 1)
    return Phi_br_val

#---------------------------------checked: Autoconversion---------------------------------
def dLrdt_au_F(Lc, xc, tau, rho = rho0):
    tau[tau == 1] = 0
    dLrdt_au_v = kcc/(20*x_star) * (Cloud().nu+2)*(Cloud().nu+4)/(Cloud().nu+1)**2 * (Lc*xc)**2 * (1 + Phi_au_F(tau)/(1-tau)**2) *  (rho0/rho)
    dLrdt_au_v[dLrdt_au_v < threshold] = 0.0
    return dLrdt_au_v

#---------------------------------checked: Accretion---------------------------------
def dLrdt_ac_F(Lc, Lr, tau, rho = rho0): 
    dLrdt_ac_v = kcr*Lc*Lr*Phi_ac_F(tau) * (rho0/rho)**(1/2)
    dLrdt_ac_v[dLrdt_ac_v<threshold] = 0.0
    return dLrdt_ac_v
#---------------------from Mass conservation------------------------
def dLcdt_au_F(Lc, xc, tau):
    return - dLrdt_au_F(Lc, xc, tau)

def dLcdt_ac_F(Lc, Lr, tau):
    return - dLrdt_ac_F(Lc, Lr, tau)

#---------------------------these are replaced by standard collection functions I think: NOTE they aren't----
def dNcdt_au_F(Lc, xc, tau):      #*
    return 2/x_star * dLcdt_au_F(Lc, xc, tau)

def dNcdt_ac_F(xc, Lc, Lr, tau):      #*
    return 1/xc * dLcdt_ac(Lc, Lr, tau)

def dNrdt_au_F(Lc, xc, tau):      #*
    return -0.5*dNcdt_au(Lc, xc, tau)

#---------------------------------checked: Selfcollection---------------------------------
def dNrdt_sc_F(Nr, Lr, lambda_r, rho = rho0):    #see SB06(11)
    if type(rho) == float:
        rho = np.ones_like(Nr)*rho
    sc_rate = np.zeros_like(Nr)
    mask = (lambda_r > 0.0)
    sc_rate[mask] = -krr*Nr [mask]*Lr[mask] *(1 + kappa_rr/lambda_r[mask])**(-5)*(rho0/rho[mask])**(1/2)
    sc_rate[-sc_rate< threshold] = 0.0
    return sc_rate

def dNcdt_sc_F(nu, Lc, xc, tau, rho=rho0): 
    dNcdt_sc_v = - kcc * (nu+2)/(nu+1) * (rho0/rho) * Lc**2 - dNcdt_au_F(Lc, xc, tau)
    return dNcdt_sc_v

#-------------------------NEW: breakup---------------------------
def dNrdt_br_F(Dr, dNrdt_sc):
    dNrdt_br_v = -(Phi_br_F(Dr) + 1) * dNrdt_sc
    return dNrdt_br_v

#-------------------------NEW: nucleation and condensation---------------------------
xc_nuc = 1e-12       # kg arbitrary smallest drop size
S_max = 0.5        # 1.1% for maritime case for continental case arbitrary 50% SB06II

C_ccn = {"Mar": 1e8, "Con": 1.26e9}         #m^-3
kappa_ccn = {"Mar": 0.462, "Con": 0.308}
N_ccnmax = {"Mar": 150e6, "Con": 1500e6} # maximum activated particles

N_ccn_F = lambda S, condition: C_ccn[condition]*S**kappa_ccn[condition]         # S is super saturation

def dNcdt_nucII_F(S, Ncs, condition, dt=1):
    N_ccn = np.zeros_like(Ncs)
    N_ccn[S>0] = N_ccn_F(S[S>0], condition)
    mask = (S > 0) & (Ncs < N_ccn)
    nuc = np.zeros_like(Ncs)
    nuc[mask] = (N_ccn[mask]-Ncs[mask])/dt  
    nuc[nuc > N_ccnmax[condition]] =  N_ccnmax[condition]
    return nuc

def dNcdt_nuc_F(S, condition, w, dSdz = 1.0):    # only apply to lowest bnd        ########dSdz needs to be defined########
    wdSdz = w*dSdz
    kappa = kappa_ccn[condition]
    mask = (S > 0) & (wdSdz > 0) & (S<S_max)
    nuc = np.zeros_like(S)
    nuc[mask] = C_ccn[condition]*kappa * wdSdz[mask] * (S[mask])**(kappa-1)
    nuc[nuc > N_ccnmax[condition]] = N_ccnmax[condition]     # limiting factor
    return nuc

# condensation is included/argument in part 2 pp 67-82


#-------------------------NEW: evaporation---------------------------
# ----------ventilation coefficients

a_vent_F = lambda prcpb, n: (prcpb.av* GammaF(np.abs(prcpb.nu+n+prcpb.b)/prcpb.mu)/GammaF((prcpb.nu+1)/prcpb.mu)
                          * (GammaF((prcpb.nu+1)/prcpb.mu)/GammaF((prcpb.nu+2)/prcpb.mu))**(prcpb.b+n-1))

b_vent_F = lambda prcpb, n: (prcpb.bv*GammaF((prcpb.nu+n+3/2*prcpb.b+1/2*prcpb.beta)/prcpb.mu)/GammaF((prcpb.nu+1)/prcpb.mu)
                             * (GammaF((prcpb.nu+1)/prcpb.mu)/GammaF((prcpb.nu+2)/prcpb.mu))**(3/2*prcpb.b+1/2*prcpb.beta+n-1))

N_Re_F = lambda vr, Dr: vr*Dr/nu_air

def Fv_F(prcpb, n, vr, Dr):
    return a_vent_F(prcpb, n) + b_vent_F(prcpb, n)*N_Sc**(1/3)*N_Re_F(vr, Dr)**(1/2)

#-------------------------evaporation---------------------------

def Glv_F(T):
    return (Rv*T/(plv_F(T)*Dv) + Llv/(KT*T)*(Llv/(Rv*T)-1))**(-1)

def dNLrdt_eva_F(T, Nr, S, prcpb, n, vr, Dr):
    eva_v = 2*pi*Glv_F(T)*S*Nr*Dr*Fv_F(prcpb, n, vr, Dr)
    eva_v[eva_v > 0.0] = 0.0
    return eva_v

#-------------------------sedimentation---------------------------

def vr_k_F(k, rho, lambda_r):
    mask = (lambda_r > 0)
    sed_r = np.zeros_like(lambda_r)
    sed_r[mask] = (aR - bR*(1 + cR/lambda_r[mask])**(-(3*k+1)) ) *(rho0/rho[mask])**(1/2)
    return sed_r

def vt_SB01_F(Diameter):       #gives value in m/s
    D = Diameter*1e2
    vt = np.zeros_like(D)
    vt[D >= DT] = 965 - 1030*np.exp(-6*D[D >= DT])
    vt[D < DT] = 4000 * D[D < DT]*(1 - np.exp(-120*D[D < DT]))
    return vt*1e-2


# -----------------------------------------------cold phase schemes-----------------------------------------------
# -----------------------------------------------cold phase schemes-----------------------------------------------
# -----------------------------------------------cold phase schemes-----------------------------------------------
# -----------------------------------------------cold phase schemes-----------------------------------------------
# -----------------------------------------------cold phase schemes-----------------------------------------------
# -----------------------------------------------cold phase schemes-----------------------------------------------
# -----------------------------------------------cold phase schemes-----------------------------------------------

def vt_F(x, prcp, rho):
    return prcp.alpha*x**prcp.beta * (rho0/rho)**prcp.gamma

def Diameter_F(x, prcp):
    return prcp.a*x**prcp.b

# ------Ice phase constant-------
xi_nuc = 1e-12     # minimum mass of ice particle [kg]
N_M92 = 1e3         # m^-3    from Meyers et al 1992
a_M92 = -0.639      # unitless
b_M92 = 12.96       # unitless

# conversion rate coefficients
alpha_0 = 0.68          # space filling coefficient
alpha_0_s = 0.01        # for snow 
rho_eps = 900           #kg m-3

# -----------------ice schemes-----------------
# -------------------------NEW: Nucleation of ice---------------------------

def N_IN_F(Si):                      # deposition condensation nucleation by Meyers et al 1992
    #  Si supersaturation of ice
    return N_M92 * np.exp(a_M92 + b_M92*Si)  #

def dNidt_nuc_F(dt, Si, Ni):
    N_IN_res = N_IN_F(Si)
    res = np.zeros_like(Si)
    mask = (Si > 0.0) & (Ni < N_IN_res)
    res[mask] = (N_IN_res[mask] - Ni[mask])/dt
    res[res<threshold] = 0.0
    return res

def dLidt_nuc_F(dt, Si, Ni):
    return xi_nuc * dNidt_nuc(dt, Si, Ni)

# growth of ice particles by deposition. a "third" moment

def Giv_F(T):
    return ( Rv*T/(piv_F(T)*Dv) + Liv/(KT*T)*(Liv/(Rv*T) - 1) )**(-1)

def dLidt_dep_F(xi, T, rho, Si):          # assuming Gamma-distribution for ice
    Diameter = Diameter_F(xi, Ice())
    vi = vt_F(xi, Ice(), rho)
    result = np.zeros_like(xi)
    mask = (Si >= 0)
    result[mask] = 4*pi/Ice().c * Giv_F(T[mask])* Diameter[mask] * Fv_F(Ice(), 1, vi, Diameter)[mask] * Si[mask]
    return result

#--------------freezing of water drops--------------
#------------Heterogeneuous freezing of cloud and rain------------

Ahet = 0.2              # kg-1 s-1
Bhet = 0.65             # 0.65 K-1
Jhet_F = lambda T: Ahet*np.exp(Bhet*(T3-T)-1)

def dNrdt_het_F(Nr, xr, T):
    return -Nr*xr*Jhet_F(T)

def dLrdt_het_F(Lr, xr, T):
    return -20*Lr*xr*Jhet_F(T)

def dNcdt_het_F(Nc, xc, T):
    return -Nc*xc*Jhet_F(T)

def dLcdt_het_F(Lc, xc, T):
    return -3/2*Lc*xc*Jhet_F(T)

#------------Homogeneous freezing of cloud------------

def Jhom_F(Tc):
    Jhom_array = np.zeros_like(Tc)
    Jhom_array[Tc<-65.0] = np.exp(25.63)
    mask2 = (-65.0<=Tc) & (Tc <=-30.0)
    Jhom_array[mask2] = np.exp(-243.4 - 14.75*Tc[mask2] - 0.307*Tc[mask2]**2
                               -0.00287*Tc[mask2]**3 - 0.0000102*Tc[mask2]**4)
    Jhom_array[-30.0<Tc] = np.exp(-7.63 - 2.996*(Tc[-30.0<Tc] + 30.0))
    return Jhom_array

def dNcdt_hom_F(Nc, xc, Tc):
    dNc_dt__hom_v = -Nc*xc*Jhom_F(Tc)
    return dNc_dt__hom_v

def dLcdt_hom_F(Lc, xc, Tc):
    dLc_dt__hom_v = -3/2*Lc*xc*Jhom_F(Tc)
    return dLc_dt__hom_v

#--------------generalized interaction rates/ secondary processes--------------

deltakb_F = lambda prcpb, k: (GammaF((prcpb.b+prcpb.nu+1+k)/prcpb.mu)/GammaF(((prcpb.nu+1)/prcpb.mu)) *
                             (GammaF((prcpb.nu+1)/prcpb.mu)/GammaF((prcpb.nu+2)/prcpb.mu))**(2*prcpb.b+k)
                             ) 
deltakba_F = lambda prcpb, prcpa, k: (GammaF((prcpa.b + prcpa.nu+1+k)/prcpa.mu)/GammaF(((prcpa.nu+1)/prcpa.mu)) *
                                      GammaF((prcpb.b+prcpb.nu+1)/prcpb.mu)/GammaF(((prcpb.nu+1)/prcpb.mu)) * 
                                     (GammaF((prcpa.nu+1)/prcpa.mu)/GammaF(((prcpa.nu+2)/prcpa.mu)))**(prcpa.b+k) * 
                                     (GammaF((prcpb.nu+1)/prcpb.mu)/GammaF(((prcpb.nu+2)/prcpb.mu)))**(prcpb.b)
                                     )
varthetakb_F = lambda prcpb, k: (GammaF((2*prcpb.beta+2*prcpb.b+prcpb.nu+1+k)/prcpb.mu)/GammaF((2*prcpb.b+prcpb.nu+1+k)/prcpb.mu) *
                                (GammaF((prcpb.nu+1)/prcpb.mu)/GammaF((prcpb.nu+2)/prcpb.mu))**(2*prcpb.beta)
                                )
varthetakba_F = lambda prcpb, prcpa, k: (2* GammaF((prcpa.beta+prcpa.b+prcpa.nu+1+k)/prcpa.mu)/GammaF((prcpa.b+prcpa.nu+1+k)/prcpa.mu) *
                                        GammaF((prcpb.beta+prcpb.b+prcpb.nu+1)/prcpb.mu)/GammaF((prcpb.b+prcpb.nu+1)/prcpb.mu) *
                                        (GammaF((prcpa.nu+1)/prcpa.mu)/GammaF(((prcpa.nu+2)/prcpa.mu)))**(prcpa.beta) *
                                        (GammaF((prcpb.nu+1)/prcpb.mu)/GammaF(((prcpb.nu+2)/prcpb.mu)))**(prcpb.beta)
                                        )

# sticking efficiency
# Phi_br = np.vectorize(lambda Dr: -1 if Dr < 0.35e-3 else (kbr*(Dr-Deq) if 0.35e-3 < Dr < Deq else 2*np.exp(kappa_br*(Dr-Deq)) - 1))
Dc0, Dc1 = 15e-6, 40e-6     #[m]
De0 = 150e-6
Ei_max, Es_max, Eg_max = 0.8, 0.8, 1.0

Ec_F = lambda Dc: np.where(
    Dc < Dc0, 
    0.0, 
    np.where(
        (Dc0 <= Dc) & (Dc <= Dc1), 
        (Dc - Dc0) / (Dc1 - Dc0), 
        1.0
    )
)

Ee_F = lambda De, Ee_max: np.where(De <= De0, 0.0, Ee_max)

Ecoll_ec_F = lambda Dc, De, Ee_max: Ec_F(Dc)*Ee_F(De, Ee_max)

Estick_F = lambda T: np.exp(0.09*(T-T3))
# ------------collecting processes-----------

def dLadt_collab_F(Eab, Na, Lb, prcp_a, prcp_b, Da, Db, va, vb):
    dLa = (pi/4 * Eab*Na*Lb*(deltakb_F(prcp_a, 0)*Da**2 + 
            deltakba_F(prcp_a, prcp_b, 1)*Db*Da + deltakb_F(prcp_b, 1)*Db**2) *
            (varthetakb_F(prcp_a, 0)*va**2 - varthetakba_F(prcp_a, prcp_b, 1)*vb*va +
            varthetakb_F(prcp_b, 1)*vb**2 + prcp_a.sigma + prcp_b.sigma)**(1/2)
            )
    dLa[dLa > Lb] = Lb[dLa > Lb]
    return dLa

def dNbdt_collab_F(Eab, Na, Nb, prcp_a, prcp_b, Da, Db, va, vb):
    dNb = (-pi/4 * Eab*Na*Nb*(deltakb_F(prcp_a, 0)*Da**2 + 
            deltakba_F(prcp_a, prcp_b, 0)*Db*Da + deltakb_F(prcp_b, 0)*Db**2) *
            (varthetakb_F(prcp_a, 0)*va**2 - varthetakba_F(prcp_a, prcp_b, 0)*vb*va +
            varthetakb_F(prcp_b, 0)*vb**2 + prcp_a.sigma + prcp_b.sigma)**(1/2)
           )
    dNb[np.abs(dNb)> Nb] = -Nb[np.abs(dNb)> Nb]
    return dNb

def dLbdt_collab_F(Eab, Na, Lb, prcp_a, prcp_b, Da, Db, va, vb):
    return -dLadt_collab_F(Eab, Na, Lb, prcp_a, prcp_b, Da, Db, va, vb)

# ------------conversion rate of ice and snow to graupel-----------

def dLgdt_iconv_F(Di, xi, dLidt_rime):
    Di_mask = Di > 500e-6
    res = np.zeros_like(Di)
    res[Di_mask] = 1/(alpha_0 * rho_w/rho_eps*(pi/6 * rho_eps * Di[Di_mask]**3/xi[Di_mask] - 1)) * dLidt_rime[Di_mask]
    res[res<0.0] = 0.0
    return res

def dNgdt_iconv_F(xi, dLgdt_iconv):
    return dLgdt_iconv*np.divide(1, xi, out=np.zeros_like(xi), where=xi > 0)


def dLgdt_sconv_F(Ds, xs, dLsdt_rime):
    # Create a mask for xs > 0
    mask = Ds > 500e-6
    result = np.zeros_like(xs)
    result[mask] = (1 / (alpha_0_s * rho_w / rho_eps * (pi * rho_eps * Ds[mask]**3 / (6*xs[mask]) - 1))) * dLsdt_rime[mask]
    result[result<0.0] = 0.0
    return result

def dNgdt_sconv_F(xs, dLgdt_sconv):
    return dLgdt_sconv*np.divide(1, xs, out=np.zeros_like(xs), where=xs > 0)

# ------------melting rate-----------

def dNLgisdt_melt_F(T, Td, Ng, Dg, xg, Fv, n, Tmelt=T3):
    melt_v = np.zeros_like(Ng)
    mask = (xg > 0) & (Td >= T3)
    melt_v[mask] = (- 2*pi/Lil * (KT*DTp/Dv * (T[mask] - Tmelt) 
                    + Dv*Liv/Rv * (plv_F(Td[mask])/T[mask] - plv_F(Tmelt)/Tmelt))
                    * Ng[mask]*Dg[mask]*xg[mask]**(n-1) * Fv[mask]
    )
    return melt_v


# ------------sedimentation of {gis}-----------
def vgis_k_F(prcp, k, x_gis):
    return (prcp.alpha * GammaF((k+prcp.nu+prcp.beta+1)/prcp.mu)/GammaF((k+prcp.nu+1)/prcp.mu) *
           (GammaF((prcp.nu+1)/prcp.mu)/GammaF((prcp.nu+2)/prcp.mu))**(prcp.beta) * x_gis**(prcp.beta))


# -----------------------------------------------Homemade function-----------------------------------------------
# -----------------------------------------------Homemade function-----------------------------------------------
# -----------------------------------------------Homemade function-----------------------------------------------
# -----------------------------------------------Homemade function-----------------------------------------------
def temp_vals_F(Ls, Ns, prcptype, rho = rho0):
    xs_temp = np.divide(Ls, Ns, out=np.zeros_like(Ls), where=Ns > 0)
    Ds_temp = Diameter_F(xs_temp, prcptype)
    vs_temp = vt_F(xs_temp, prcptype, rho)
    return xs_temp, Ds_temp, vs_temp


def sedimentation_F(Nvs, Lvs, Ns, Ls, dz, dt):
    N_v_change, L_v_change = np.abs(Nvs*Ns/dz * dt), np.abs(Lvs*Ls/dz * dt)
    #subtract drops from the current cell
    Ncell_change, Lcell_change = np.zeros_like(Ns), np.zeros_like(Ls)
    Ncell_change -= N_v_change 
    Lcell_change -= L_v_change
    # add to gridcell below 
    Ncell_change[:-1] += N_v_change[1:]
    Lcell_change[:-1] += L_v_change[1:]

    # edges transport.
    # bot rain
    sed_bot = {"L": 0.0, "N": 0.0}
    sed_bot = {"L": L_v_change[0], "N": N_v_change[0]}

    return Ncell_change, Lcell_change, sed_bot

def sedimentation2D_F(Nvs, Lvs, Ns, Ls, dz, dt):
    N_v_change, L_v_change = np.abs(Nvs*Ns/dz * dt), np.abs(Lvs*Ls/dz * dt)
    N_v_change[N_v_change>Ns] = Ns[N_v_change>Ns]
    L_v_change[L_v_change>Ls] = Ls[L_v_change>Ls]
    #subtract drops from the current cell
    Ncell_change, Lcell_change = np.zeros_like(Ns), np.zeros_like(Ls)
    
    Ncell_change -= N_v_change 
    Lcell_change -= L_v_change
    # add to gridcell below 
    Ncell_change[:, :-1] += N_v_change[:, 1:]
    Lcell_change[:, :-1] += L_v_change[:, 1:]

    # edges transport.
    # bot rain
    sed_bot = {"L": L_v_change[0], "N": N_v_change[0]}

    return Ncell_change, Lcell_change, sed_bot

def sedimentation3D_F(Nvs, Lvs, Ns, Ls, dz, dt):
    N_v_change, L_v_change = np.abs(Nvs*Ns/dz * dt), np.abs(Lvs*Ls/dz * dt)
    N_v_change[N_v_change>Ns] = Ns[N_v_change>Ns]
    L_v_change[L_v_change>Ls] = Ls[L_v_change>Ls]
    #subtract drops from the current cell
    Ncell_change, Lcell_change = np.zeros_like(Ns), np.zeros_like(Ls)
    
    Ncell_change -= N_v_change 
    Lcell_change -= L_v_change
    # add to gridcell below 
    Ncell_change[:, :, :-1] += N_v_change[:, :, 1:]
    Lcell_change[:, :, :-1] += L_v_change[:, :, 1:]

    # edges transport.
    # bot rain
    sed_bot = {"L": L_v_change[:,:,1], "N": N_v_change[:,:,1]}

    return Ncell_change, Lcell_change, sed_bot
    
# -----------------------------------------------temperature change with evaporation/condensation and melting/freezing-----------------------------------------------
def dTdt_dqvdt_F(dLlvdt_v = 0.0,   # vaporize
                 dLildt_v = 0.0,   # melting
                 dLivdt_v = 0.0,   # sublimation
                 dry_air_density = rho0
                ):     # assumed constant pressure
    return - Llv/(cp*dry_air_density) * dLlvdt_v - Lil/(cp*dry_air_density) * dLildt_v - Liv/(cp*dry_air_density) * dLivdt_v 

def temperature_correction_pressure_F(T_prof, p_prof, p_env, mixing_ratio, density = rho0):
    dp = p_env - p_prof
    dT = dp / (rho0 * Ra * (1 + 0.61*mixing_ratio))
    temperature_corrected = T_prof + dT
    return temperature_corrected

# -----------------------------------------------Vertical acceleration with temperature-----------------------------------------------
def vertical_acceleration_F(pot_temperature, pot_temperature_env):
    acceleration_profile = (
        gravity
        *
        (pot_temperature - pot_temperature_env)
        /
        pot_temperature_env
    )
    return -acceleration_profile

# -----------------------------------------------WIND-----------------------------------------------

def central_difference_z(f, element_length):
    diff = np.zeros_like(f)
    diff[1:-1, 1:-1, 1:-1] = (
        f[1:-1, 1:-1, 2:]
        -
        f[1:-1, 1:-1, 0:-2]
    ) / (
        2 * element_length
    )
    return diff

def vertical_wind_shear_F(z, zc, u_max):
    return u_max * np.tanh(z/zc)
    