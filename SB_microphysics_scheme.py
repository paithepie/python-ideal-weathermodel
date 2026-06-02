""""
Title: Microphysical Process for one timestep
Author: Praifar Intawong

- This performs vector calculation of the given quantities
- This script is depended on External_Ratefunctions.py script
- The microphysical processes are carried by a time splitting method, where densities is recalculated after each process
"""

#=================================================================
#               I M P O R T   O F   L I B R A R I E S            #
#=================================================================

import numpy as np
from scipy.special import gamma as GammaF
import External_Ratefunctions as er
import metpy.calc as mpcalc
from metpy.units import units

""""
# VERSION 2:
- change dewpoint temperature to mixing ratio DONE

- change definition of density DONE
- added threshold limiting early formation of very small droplet
"""


def microphysics(
    z_element_length, p_prof, T_prof, mixing_ratio,
    vertical_wind_prof, number_densities, mass_densities,
    dt = 1.0, condition = "Con", Include_Coldphase = True
):

    Tc_prof = T_prof - er.T3
    T_prof_new = T_prof.copy()
    Td_prof = mpcalc.dewpoint(mpcalc.vapor_pressure(p_prof * units.Pa, mixing_ratio)).to("K").magnitude
    # ----- initial conditions -----
    vapor_pressure = p_prof * mixing_ratio / (mixing_ratio + er.eps)
    supersaturation_liquid = vapor_pressure/er.plv_F(T_prof_new) - 1      # supersaturation
    supersaturation_ice = vapor_pressure/er.piv_F(T_prof_new) - 1 
    relative_humidity = (supersaturation_liquid + 1.0)
    saturated_vapor_pressure = er.plv_F(T_prof)
    saturated_mixing_ratio = (
        er.eps * saturated_vapor_pressure/(p_prof - saturated_vapor_pressure)
    )
    
    moist_air_density_prof = (
        er.eps * p_prof * (1.0 + mixing_ratio)
        /
        (er.Ra * T_prof * (mixing_ratio + er.eps))
    )

    dry_air_density_prof = (
        er.eps * p_prof 
        /
        (er.Ra * T_prof *  er.eps)
    )
    
    # ----- 5 hydrometeor -----
    Ncs = number_densities["Cloud"]
    Nrs = number_densities["Rain"]
    Nis = number_densities["Ice"]
    Nss = number_densities["Snow"]
    Ngs = number_densities["Graupel"]
    
    Lcs = mass_densities["Cloud"]
    Lrs = mass_densities["Rain"]
    Lis = mass_densities["Ice"]
    Lss = mass_densities["Snow"]
    Lgs = mass_densities["Graupel"]
    # + vapor
    Lvs = dry_air_density_prof * mixing_ratio

    #sticking efficiency
    Eee_stick = er.Estick_F(T_prof)
    
    # masks
    tau_mask = Lcs > 0
    cold_mask = (T_prof <= er.T3)
    
    # characteristic time scale
    taus = np.zeros_like(Lcs)
    taus[tau_mask] = (
        1 - Lcs[tau_mask] / (Lcs[tau_mask] + Lrs[tau_mask])
    )
    #--------------------------------  microphysics happen here  --------------------------------

    #-------- nucleation if cloud --------
    dSdz = er.central_difference_z(
        supersaturation_liquid, z_element_length
    )
    dNcdt_nuc_v = er.dNcdt_nuc_F(
        supersaturation_liquid, condition, vertical_wind_prof, dSdz = dSdz
    )*dt

    nuc_mask = (er.xc_nuc*dNcdt_nuc_v > Lvs)
    dNcdt_nuc_v[nuc_mask] = Lvs[nuc_mask]/er.xc_nuc       # safety measure
    Ncs += dNcdt_nuc_v
    Lcs += er.xc_nuc*dNcdt_nuc_v
    Lvs -= er.xc_nuc*dNcdt_nuc_v      # when Lvs decreases -> condensation -> T increases -> T -= dTdt
    Lvs[Lvs<-0.0] =0.0
    
    T_prof_new -= er.dTdt_dqvdt_F(dLlvdt_v = er.xc_nuc*dNcdt_nuc_v, dry_air_density = dry_air_density_prof)
    
    if np.min(Lcs) < 0.0 or np.min(Lvs) < 0.0:
        raise RuntimeError("NUC", np.min(Lcs), np.min(Lvs) )
    
    #-------------------------------- Coldphase --------------------------------
    if Include_Coldphase == True:
        # -------- Ice nucleation --------
        dNidt_nuc_v = er.dNidt_nuc_F(dt, supersaturation_ice, Nis)
        mask = (dNidt_nuc_v > Lvs/er.xi_nuc)
        dNidt_nuc_v[mask] = Lvs[mask]/er.xi_nuc       # safety measure        
        Nis += dNidt_nuc_v*dt
        Lis += er.xi_nuc*dNidt_nuc_v*dt
        Lvs -= er.xi_nuc*dNidt_nuc_v*dt
        Lvs[Lvs<0.0] = 0.0
        
        T_prof_new -= er.dTdt_dqvdt_F(dLivdt_v = er.xi_nuc*dNidt_nuc_v, dry_air_density = dry_air_density_prof)

        if np.min(Lis) < 0.0 or np.min(Lvs) < 0.0:
            raise RuntimeError("ICE_NUC", np.min(Lis), np.min(Lvs) )        

        # -------- Freezing of cloud drops --------
        # Homogeneous freezing of cloud
        xcs_temp = np.divide(Lcs, Ncs, out=np.zeros_like(Lcs), where=Ncs > 0)
        dNcdt_hom_v = er.dNcdt_hom_F(Ncs, xcs_temp, Tc_prof)*dt
        dNcdt_hom_v[-dNcdt_hom_v > Ncs] = -Ncs[-dNcdt_hom_v > Ncs]    # rates exceeding the value
        dLcdt_hom_v = er.dLcdt_hom_F(Lcs, xcs_temp, Tc_prof)*dt
        dLcdt_hom_v[-dLcdt_hom_v > Lcs] = -Lcs[-dLcdt_hom_v > Lcs]    # rates exceeding the value

        Ncs[cold_mask] += dNcdt_hom_v[cold_mask]
        Nis[cold_mask] -= dNcdt_hom_v[cold_mask]
        Lcs[cold_mask] += dLcdt_hom_v[cold_mask]
        Lis[cold_mask] -= dLcdt_hom_v[cold_mask]
        if np.min(Lcs) < 0.0 or np.min(Lis) < 0.0:
            raise RuntimeError("HOMFR", np.min(Lcs), np.min(Lis))
            
        T_prof_new[cold_mask] -= er.dTdt_dqvdt_F(dLildt_v = dLcdt_hom_v[cold_mask], dry_air_density = dry_air_density_prof[cold_mask])
        
        # Heterogeneous freezing of cloud: > 0°C
        xcs_temp = np.divide(Lcs, Ncs, out=np.zeros_like(Lcs), where = Ncs > 0)
        dNcdt_het_v = er.dNcdt_het_F(Ncs, xcs_temp, T_prof)*dt
        dNcdt_het_v[-dNcdt_het_v > Ncs] = -Ncs[-dNcdt_het_v > Ncs]    # rates exceeding the value
        dLcdt_het_v = er.dLcdt_het_F(Lcs, xcs_temp, T_prof)*dt
        dLcdt_het_v[-dLcdt_het_v > Lcs] = -Lcs[-dLcdt_het_v > Lcs]    # rates exceeding the value

        Ncs[cold_mask] += dNcdt_het_v[cold_mask]
        Nis[cold_mask] -= dNcdt_het_v[cold_mask]
        Lcs[cold_mask] += dLcdt_het_v[cold_mask]
        Lis[cold_mask] -= dLcdt_het_v[cold_mask]

        T_prof_new[cold_mask] -= er.dTdt_dqvdt_F(dLildt_v = dLcdt_het_v[cold_mask], dry_air_density = dry_air_density_prof[cold_mask])
        if np.min(Lcs) < 0.0 or np.min(Lis) < 0.0:
            raise RuntimeError("HETFR", np.min(Lcs), np.min(Lis))  
        
        # -------- Vapor deposition --------
        xis_temp = np.divide(Lis, Nis, out=np.zeros_like(Lis), where=Nis > 0)
        dLidt_dep_v = er.dLidt_dep_F(xis_temp, T_prof, moist_air_density_prof, supersaturation_ice)*dt
        dLidt_dep_v[dLidt_dep_v>Lvs] = Lvs[dLidt_dep_v>Lvs]
        Lis += dLidt_dep_v
        Lvs -= dLidt_dep_v
        T_prof_new -= er.dTdt_dqvdt_F(dLivdt_v = dLidt_dep_v, dry_air_density = dry_air_density_prof)
        
        if np.min(Lis) < 0.0 or np.min(Lvs) < 0.0:
            raise RuntimeError("I_vapor_deposition")
            
        #-------- Ice selfcollection --------
        xis_temp, Dis_temp, vis_temp = er.temp_vals_F(Lis, Nis, er.Ice(), moist_air_density_prof)

        dNidt_collii_v = er.dNbdt_collab_F(Eee_stick, Nis, Nis, er.Ice(), er.Ice(), Dis_temp, Dis_temp, vis_temp, vis_temp)
        dLidt_collii_v = er.dLadt_collab_F(Eee_stick, Nis, Lis, er.Ice(), er.Ice(), Dis_temp, Dis_temp, vis_temp, vis_temp)

        Nis += dNidt_collii_v *dt
        Nss -= 1/2*dNidt_collii_v *dt
        Lis -= dLidt_collii_v*dt
        Lss += dLidt_collii_v*dt             # turns into snow

        if np.min(Lis) < 0.0:
            raise RuntimeError("I_SC")

        #-------- Snow selfcollection --------
        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)

        dNsdt_collss_v = er.dNbdt_collab_F(Eee_stick, Nss, Nss, er.Snow(), er.Snow(), Dss_temp, Dss_temp, vss_temp, vss_temp)
        Nss += dNsdt_collss_v *dt
        
        if np.min(Nss) < 0.0:
            raise RuntimeError("SNWSC")

        #-------- Snow-ice collection --------
        xis_temp, Dis_temp, vis_temp = er.temp_vals_F(Lis, Nis, er.Ice(), moist_air_density_prof)
        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)

        dNidt_collsi_v = er.dNbdt_collab_F(Eee_stick, Nss, Nis, er.Snow(), er.Ice(), Dss_temp, Dis_temp, vss_temp, vis_temp)
        dLsdt_collsi_v = er.dLadt_collab_F(Eee_stick, Nss, Lis, er.Snow(), er.Ice(), Dss_temp, Dis_temp, vss_temp, vis_temp)

        Nis += dNidt_collsi_v
        Lis -= dLsdt_collsi_v
        Lss += dLsdt_collsi_v
        if np.min(Lis) < 0.0:
            raise RuntimeError("SIRIM")
        if np.min(Lss) < 0.0:
            raise RuntimeError("Lss_SIRIM")
        
        #-------- Graupel-snow collection --------
        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)
        xgs_temp, Dgs_temp, vgs_temp = er.temp_vals_F(Lgs, Ngs, er.Graupel(), moist_air_density_prof)

        dNsdt_collgs_v = er.dNbdt_collab_F(Eee_stick, Ngs, Nss, er.Graupel(), er.Snow(), Dgs_temp, Dss_temp, vgs_temp, vss_temp)
        dLgdt_collgs_v = er.dLadt_collab_F(Eee_stick, Ngs, Lss, er.Graupel(), er.Snow(), Dgs_temp, Dss_temp, vgs_temp, vss_temp)

        Nss += dNsdt_collgs_v
        Lss -= dLgdt_collgs_v
        Lgs += dLgdt_collgs_v   
        if np.min(Lss) < 0.0 or np.min(Lgs) < 0.0:
            raise RuntimeError("GSRIM")        
        #-------- Ice-cloud riming --------
        xcs_temp, Dcs_temp, vcs_temp = er.temp_vals_F(Lcs, Ncs, er.Cloud(), moist_air_density_prof)       
        xis_temp, Dis_temp, vis_temp = er.temp_vals_F(Lis, Nis, er.Ice(), moist_air_density_prof)
        Ecoll_ic_v = er.Ecoll_ec_F(Dcs_temp, Dis_temp, er.Ei_max) * Eee_stick
        
        dNcdt_collic_v = er.dNbdt_collab_F(Ecoll_ic_v, Nis, Ncs, er.Ice(), er.Cloud(), Dis_temp, Dcs_temp, vis_temp, vcs_temp)
        dLidt_collic_v = er.dLadt_collab_F(Ecoll_ic_v, Nis, Lcs, er.Ice(), er.Cloud(), Dis_temp, Dcs_temp, vis_temp, vcs_temp)

        Ncs += dNcdt_collic_v
        Lcs -= dLidt_collic_v
        Lis += dLidt_collic_v
        
        if np.min(Lcs) < 0.0:
            raise RuntimeError("ICRIM")  
        #Ice-to-graupel partial conversion --------
        xis_temp, Dis_temp, vis_temp = er.temp_vals_F(Lis, Nis, er.Ice(), moist_air_density_prof)

        dLidt_iconv_v = er.dLgdt_iconv_F(Dis_temp, xis_temp, dLidt_collic_v)
        dLidt_iconv_v[Lis < dLidt_iconv_v] = Lis[Lis < dLidt_iconv_v]
        dNidt_iconv_v = er.dNgdt_iconv_F(xis_temp, dLidt_iconv_v)
        dNidt_iconv_v[Nis < dNidt_iconv_v] = Nis[Nis < dNidt_iconv_v]
        
        Lis -= dLidt_iconv_v
        Lgs += dLidt_iconv_v
        Nis -= dNidt_iconv_v
        Ngs += dNidt_iconv_v

        if np.min(Lis) < 0.0 or np.min(Lgs) < 0.0:
            print(np.min(Lis), "  ", np.min(Lgs))
            raise RuntimeError("IG_conv: ", np.min(dLidt_iconv_v), np.max(dLidt_iconv_v))  
        #-------- Snow-cloud riming --------
        xcs_temp, Dcs_temp, vcs_temp = er.temp_vals_F(Lcs, Ncs, er.Cloud(), moist_air_density_prof)      
        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)
        Ecoll_sc_v = er.Ecoll_ec_F(Dcs_temp, Dss_temp, er.Es_max) * Eee_stick
        
        dNcdt_collsc_v = er.dNbdt_collab_F(Ecoll_sc_v, Nss, Ncs, er.Snow(), er.Cloud(), Dss_temp, Dcs_temp, vss_temp, vcs_temp)
        dLsdt_collsc_v = er.dLadt_collab_F(Ecoll_sc_v, Nss, Lcs, er.Snow(), er.Cloud(), Dss_temp, Dcs_temp, vss_temp, vcs_temp)

        Ncs += dNcdt_collsc_v
        Lcs -= dLsdt_collsc_v
        Lss += dLsdt_collsc_v
        if np.min(Lcs) < 0.0:
            raise RuntimeError("SCRIM")          
        #Snow-to-graupel partial conversion --------
        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)
        
        dLsdt_sconv_v = er.dLgdt_sconv_F(Dss_temp, xss_temp, dLsdt_collsc_v)
        dLsdt_sconv_v[Lss < dLsdt_sconv_v] = Lss[Lss < dLsdt_sconv_v]
        dNsdt_sconv_v = er.dNgdt_sconv_F(xss_temp, dLsdt_sconv_v)
        dNsdt_sconv_v[Nss < dNsdt_sconv_v] = Nss[Nss < dNsdt_sconv_v]
        
        Lss -= dLsdt_sconv_v
        Lgs += dLsdt_sconv_v
        
        Nss -= dNsdt_sconv_v
        Ngs += dNsdt_sconv_v
        if np.min(Lss) < 0.0 or np.min(Lgs) < 0.0:
            raise RuntimeError("SG_conv")      
        #-------- Graupel-cloud riming --------
        xcs_temp, Dcs_temp, vcs_temp = er.temp_vals_F(Lcs, Ncs, er.Cloud(), moist_air_density_prof)
        xgs_temp, Dgs_temp, vgs_temp = er.temp_vals_F(Lgs, Ngs, er.Graupel(), moist_air_density_prof)
        
        Ecoll_gc_v = er.Ecoll_ec_F(Dcs_temp, Dgs_temp, er.Eg_max) * Eee_stick
        
        dNcdt_collgc_v = er.dNbdt_collab_F(Ecoll_gc_v, Ngs, Ncs, er.Graupel(), er.Cloud(), Dgs_temp, Dcs_temp, vgs_temp, vcs_temp)
        dLgdt_collgc_v = er.dLadt_collab_F(Ecoll_gc_v, Ngs, Lcs, er.Graupel(), er.Cloud(), Dgs_temp, Dcs_temp, vgs_temp, vcs_temp)

        Ncs += dNcdt_collgc_v
        Lcs -= dLgdt_collgc_v
        Lgs += dLgdt_collgc_v   
        if np.min(Lcs) < 0.0 or np.min(Lgs) < 0.0:
            raise RuntimeError("GCRIM")  
        # -------- Ice-rain riming --------
        xrs_temp, Drs_temp, vrs_temp = er.temp_vals_F(Lrs, Nrs, er.Rain(), moist_air_density_prof)
        xis_temp, Dis_temp, vis_temp = er.temp_vals_F(Lis, Nis, er.Ice(), moist_air_density_prof)
        
        dNirdt_collir_v = er.dNbdt_collab_F(Eee_stick, Nis, Nrs, er.Ice(), er.Rain(), Dis_temp, Drs_temp, vis_temp, vrs_temp)
        dLidt_collir_v = -er.dLadt_collab_F(Eee_stick, Nrs, Lis, er.Rain(), er.Ice(), Drs_temp, Dis_temp, vrs_temp, vis_temp)
        dLrdt_collir_v = -er.dLadt_collab_F(Eee_stick, Nis, Lrs, er.Ice(), er.Rain(), Dis_temp, Drs_temp, vis_temp, vrs_temp)
        
        Nrs += dNirdt_collir_v
        Nis += dNirdt_collir_v
        Ngs -= 1/2 * (dNirdt_collir_v + dNirdt_collir_v)
        Lrs += dLrdt_collir_v
        Lis += dLidt_collir_v
        Lgs -= (dLidt_collir_v + dLrdt_collir_v)

        if np.min(Lis) < 0.0 or np.min(Lrs) < 0.0 or np.min(Lgs) < 0.0:
            raise RuntimeError("IR_RIM")          
        #-------- Snow-rain riming --------
        xrs_temp, Drs_temp, vrs_temp = er.temp_vals_F(Lrs, Nrs, er.Rain(), moist_air_density_prof)       
        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)
        
        dNsrdt_collsr_v = er.dNbdt_collab_F(Eee_stick, Nss, Nrs, er.Snow(), er.Rain(), Dss_temp, Drs_temp, vss_temp, vrs_temp)
        dLsdt_collsr_v = -er.dLadt_collab_F(Eee_stick, Nrs, Lss, er.Rain(), er.Snow(), Drs_temp, Dss_temp, vrs_temp, vss_temp)
        dLrdt_collsr_v = -er.dLadt_collab_F(Eee_stick, Nss, Lrs, er.Snow(), er.Rain(), Dss_temp, Drs_temp, vss_temp, vrs_temp)
        
        Nrs += dNsrdt_collsr_v
        Nss += dNsrdt_collsr_v
        Ngs -= 1/2 * (dNsrdt_collsr_v + dNsrdt_collsr_v)
        Lrs += dLrdt_collsr_v
        Lss += dLsdt_collsr_v
        Lgs -= (dLsdt_collsr_v + dLrdt_collsr_v)
        
        if np.min(Lss) < 0.0 or np.min(Lrs) < 0.0 or np.min(Lgs) < 0.0:
            raise RuntimeError("SR->GRIM")
        #-------- Graupel-rain riming --------
        xrs_temp, Drs_temp, vrs_temp = er.temp_vals_F(Lrs, Nrs, er.Rain(), moist_air_density_prof)      
        xgs_temp, Dgs_temp, vgs_temp = er.temp_vals_F(Lgs, Ngs, er.Graupel(), moist_air_density_prof)
        
        dNrdt_collgr_v = er.dNbdt_collab_F(Eee_stick, Ngs, Nrs, er.Graupel(), er.Rain(), Dgs_temp, Drs_temp, vgs_temp, vrs_temp)
        dLgdt_collgr_v = er.dLadt_collab_F(Eee_stick, Ngs, Lrs, er.Graupel(), er.Rain(), Dgs_temp, Drs_temp, vgs_temp, vrs_temp)

        Nrs += dNrdt_collgr_v
        Lrs -= dLgdt_collgr_v
        Lgs += dLgdt_collgr_v
        
        if np.min(Lrs) < 0.0 or np.min(Lgs) < 0.0:
            raise RuntimeError("GR__RIM")

        #-------------------------------- Melting --------------------------------
        #-------- ice melting ->>> cloud --------
        xis_temp, Dis_temp, vis_temp = er.temp_vals_F(Lis, Nis, er.Ice(), moist_air_density_prof)
        
        dNidt_melt_v = er.dNLgisdt_melt_F(T_prof, Td_prof, Nis, Dis_temp, xis_temp,
                                          er.Fv_F(er.Ice(), 0, vis_temp, Dis_temp), 0)
        dLidt_melt_v = er.dNLgisdt_melt_F(T_prof, Td_prof, Nis, Dis_temp, xis_temp,
                                          er.Fv_F(er.Ice(), 1, vis_temp, Dis_temp), 1)
        Ni_mask, Ni_neg_mask = (np.abs(dNidt_melt_v) < Nis), (np.abs(dNidt_melt_v) > Nis)
        Li_mask, Li_neg_mask = (np.abs(dLidt_melt_v) < Lis), (np.abs(dLidt_melt_v) > Lis)
        
        Nis[Ni_mask] += dNidt_melt_v[Ni_mask]
        Ncs[Ni_mask] -= dNidt_melt_v[Ni_mask]
        Lis[Li_mask] += dLidt_melt_v[Li_mask]
        Lcs[Li_mask] -= dLidt_melt_v[Li_mask]
        T_prof_new[Li_mask] += er.dTdt_dqvdt_F(dLildt_v = dLidt_melt_v[Li_mask], dry_air_density = dry_air_density_prof[Li_mask])
        
        Ncs[Ni_neg_mask] += Nis[Ni_neg_mask] 
        Nis[Ni_neg_mask] = 0.0
        Lcs[Li_neg_mask] += Lis[Li_neg_mask]
        T_prof_new[Li_neg_mask] += er.dTdt_dqvdt_F(dLildt_v = -Lis[Li_neg_mask], dry_air_density = dry_air_density_prof[Li_neg_mask])
        Lis[Li_neg_mask] = 0.0
        

        if np.min(Lis) < 0.0 or np.min(Lcs) < 0.0:
            raise RuntimeError("ICMELT")  
        #-------- snow melting ->>> rain --------

        xss_temp, Dss_temp, vss_temp = er.temp_vals_F(Lss, Nss, er.Snow(), moist_air_density_prof)
        
        dNsdt_melt_v = er.dNLgisdt_melt_F(T_prof, Td_prof, Nss, Dss_temp, xss_temp,
                                          er.Fv_F(er.Snow(), 0, vss_temp, Dss_temp), 0)
        dLsdt_melt_v = er.dNLgisdt_melt_F(T_prof, Td_prof, Nss, Dss_temp, xss_temp,
                                          er.Fv_F(er.Snow(), 1, vss_temp, Dss_temp), 1)
        Ns_mask, Ns_neg_mask = (np.abs(dNsdt_melt_v) <= Nss), (np.abs(dNsdt_melt_v) > Nss)
        Ls_mask, Ls_neg_mask = (np.abs(dLsdt_melt_v) <= Lss), (np.abs(dLsdt_melt_v) > Lss)
        
        Nss[Ns_mask] += dNsdt_melt_v[Ns_mask]
        Nrs[Ns_mask] -= dNsdt_melt_v[Ns_mask]
        Lss[Ls_mask] += dLsdt_melt_v[Ls_mask]
        Lrs[Ls_mask] -= dLsdt_melt_v[Ls_mask]
        T_prof_new[Ls_mask] += er.dTdt_dqvdt_F(dLildt_v = dLsdt_melt_v[Ls_mask], dry_air_density = dry_air_density_prof[Ls_mask])

        Nrs[Ns_neg_mask] += Nss[Ns_neg_mask] 
        Nss[Ns_neg_mask] = 0.0
        Lrs[Ls_neg_mask] += Lss[Ls_neg_mask] 
        T_prof_new[Ls_neg_mask] += er.dTdt_dqvdt_F(dLildt_v = -Lss[Ls_neg_mask], dry_air_density = dry_air_density_prof[Ls_neg_mask])
        Lss[Ls_neg_mask] = 0.0 
        if np.min(Lss) < 0.0 or np.min(Lrs) < 0.0:
            raise RuntimeError("SR__MELT")          
        #-------- graupel melting ->>> rain --------  
        xgs_temp, Dgs_temp, vgs_temp = er.temp_vals_F(Lgs, Ngs, er.Graupel(), moist_air_density_prof)
        dNgdt_melt_v = er.dNLgisdt_melt_F(T_prof, Td_prof, Ngs, Dgs_temp, xgs_temp,
                                          er.Fv_F(er.Graupel(), 0, vgs_temp, Dgs_temp), 0)
        dLgdt_melt_v = er.dNLgisdt_melt_F(T_prof, Td_prof, Ngs, Dgs_temp, xgs_temp,
                                          er.Fv_F(er.Graupel(), 1, vgs_temp, Dgs_temp), 1)
        
        Ng_mask, Ng_neg_mask = (np.abs(dNgdt_melt_v) <= Ngs), (np.abs(dNgdt_melt_v) > Ngs)
        Lg_mask, Lg_neg_mask = (np.abs(dLgdt_melt_v) <= Lgs), (np.abs(dLgdt_melt_v) > Lgs)
        
        Ngs[Ng_mask] += dNgdt_melt_v[Ng_mask]
        Nrs[Ng_mask] -= dNgdt_melt_v[Ng_mask]
        Lgs[Lg_mask] += dLgdt_melt_v[Lg_mask]
        Lrs[Lg_mask] -= dLgdt_melt_v[Lg_mask]
        T_prof_new[Lg_mask] += er.dTdt_dqvdt_F(dLildt_v = dLgdt_melt_v[Lg_mask], dry_air_density = dry_air_density_prof[Lg_mask])
    
        Nrs[Ng_neg_mask] += Ngs[Ng_neg_mask] 
        Ngs[Ng_neg_mask] = 0.0
        Lrs[Lg_neg_mask] += Lgs[Lg_neg_mask]
        T_prof_new[Lg_neg_mask] += er.dTdt_dqvdt_F(dLildt_v = -Lgs[Lg_neg_mask], dry_air_density = dry_air_density_prof[Lg_neg_mask])
        Lgs[Lg_neg_mask] = 0.0   
        if np.min(Lgs) < 0.0 or np.min(Lrs) < 0.0:
            raise RuntimeError("GR__MELT")          
        #-------- Freezing of raindrop --------
        # Heterogeneous freezing: > 0°C
      
        xrs_temp = np.divide(Lrs, Nrs, out=np.zeros_like(Lrs), where=Nrs > 0)
        dNrdt_het_v = er.dNrdt_het_F(Nrs, xrs_temp, T_prof)*dt
        dLrdt_het_v = er.dLrdt_het_F(Lrs, xrs_temp, T_prof)*dt

        Lrhet_mask = (cold_mask) & (np.abs(dLrdt_het_v) < Lrs)
        Lrhet_neg_mask = (cold_mask) & (np.abs(dLrdt_het_v) > Lrs)  
        Nrhet_mask = (cold_mask) & (np.abs(dNrdt_het_v) < Nrs)
        Nrhet_neg_mask = (cold_mask) & (np.abs(dNrdt_het_v) > Nrs) 

        Nrs[Nrhet_mask] += dNrdt_het_v[Nrhet_mask]
        Nis[Nrhet_mask] -= dNrdt_het_v[Nrhet_mask]
        Lrs[Lrhet_mask] += dLrdt_het_v[Lrhet_mask]
        Lis[Lrhet_mask] -= dLrdt_het_v[Lrhet_mask]
        T_prof_new[Lrhet_mask] += er.dTdt_dqvdt_F(dLildt_v = dLrdt_het_v[Lrhet_mask], dry_air_density = dry_air_density_prof[Lrhet_mask])
        
        Nis[Nrhet_neg_mask] += Nrs[Nrhet_neg_mask]
        Nrs[Nrhet_neg_mask] = 0.0
        Lis[Lrhet_neg_mask] += Lrs[Lrhet_neg_mask]
        T_prof_new[Lrhet_neg_mask] -= er.dTdt_dqvdt_F(dLildt_v = Lrs[Lrhet_neg_mask], dry_air_density = dry_air_density_prof[Lrhet_neg_mask])
        Lrs[Lrhet_neg_mask] = 0.0
       
    #-------- Autoconversion --------
    xcs_temp = np.divide(Lcs, Ncs, out=np.zeros_like(Lcs), where=Ncs > 0)
    dLrdt_au_v = er.dLrdt_au_F(Lcs, xcs_temp, taus, rho = moist_air_density_prof)    
    
    Lr_mask =  (np.abs(dLrdt_au_v) <= Lcs)
    Lr_neg_mask =  (np.abs(dLrdt_au_v) > Lcs)  
    
    Lrs[Lr_mask] += dLrdt_au_v[Lr_mask]
    Lcs[Lr_mask] -= dLrdt_au_v[Lr_mask]
    Nrs[Lr_mask] += 1/er.x_star * dLrdt_au_v[Lr_mask]
    Ncs[Lr_mask] -= 2/er.x_star * dLrdt_au_v[Lr_mask] 
    
    Ncs[Lr_neg_mask] += Nrs[Lr_neg_mask]
    Nrs[Lr_neg_mask] = 0.0
    Lcs[Lr_neg_mask] += Lrs[Lr_neg_mask]
    Lrs[Lr_neg_mask] = 0.0    
    if np.min(Lcs) < 0.0:
        raise RuntimeError("AU")
    #-------- Accretion --------
    xcs_temp = np.divide(Lcs, Ncs, out=np.zeros_like(Lcs), where=Ncs > 0)
    xrs_temp = np.divide(Lrs, Nrs, out=np.zeros_like(Lrs), where=Nrs > 0)
    dLrdt_ac_v = er.dLrdt_ac_F(Lcs, Lrs, taus, rho = moist_air_density_prof)

    Lrs += dLrdt_ac_v
    Lcs -= dLrdt_ac_v
    Ncs[xcs_temp>0] -= 1/xcs_temp[xcs_temp>0] * dLrdt_ac_v[xcs_temp>0]
    if np.min(Lcs) < 0.0:
        raise RuntimeError("AC")
    #-------- Cloud selfcollection --------
    xcs_temp = np.divide(Lcs, Ncs, out=np.zeros_like(Lcs), where=Ncs > 0)
    dNcdt_sc_v = er.dNcdt_sc_F(er.Cloud().nu, Lcs, xcs_temp, taus, rho=moist_air_density_prof)

    Ncs += dNcdt_sc_v
    Ncs[Ncs<0.0] = 0.0
    

    #-------- Rain selfcollection --------
    xr_mask = (Nrs > 0.0) & (Lrs > 0.0) 
    lambda_r, xrs_temp = np.zeros_like(Nrs), np.zeros_like(Nrs) 
    lambda_r[xr_mask], xrs_temp[xr_mask] = er.lambda_r_and_xr_F(Lrs[xr_mask], Nrs[xr_mask])

    dNrdt_sc_v = er.dNrdt_sc_F(
        Nrs, Lrs, lambda_r, rho = moist_air_density_prof
    )

    Nrs += dNrdt_sc_v
    Nrs[Nrs<0.0] = 0.0
    
    #-------- Rain breakup --------
    xrs_temp = np.divide(Lrs, Nrs, out=np.zeros_like(Lrs), where=Nrs > 0)
    Drs_temp = er.Diameter_F(xrs_temp, er.Rain())

    if np.min(Drs_temp) < 0.0:
        raise RuntimeError("Break up")

    dNrdt_br_v = er.dNrdt_br_F(Drs_temp, dNrdt_sc_v)
    Nrs += dNrdt_br_v

    # -------- Rain Evaporation --------
    xr_mask = (Nrs > 0.0) & (Lrs > 0.0) 
    lambda_r, xrs_temp = np.zeros_like(Nrs), np.zeros_like(Nrs) 
    lambda_r[xr_mask], xrs_temp[xr_mask] = er.lambda_r_and_xr_F(Lrs[xr_mask], Nrs[xr_mask])    

    Drs_temp = er.Diameter_F(xrs_temp, er.Rain())
    vrs_temp = er.vt_F(xrs_temp, er.Rain(), moist_air_density_prof)
    
    dLrdt_eva_v = er.dNLrdt_eva_F(
        T_prof, Nrs, supersaturation_liquid, er.Rain(), 1, vrs_temp, Drs_temp
    ) * dt
    
    r_eva_mask = (np.abs(dLrdt_eva_v)>Lrs)
    dLrdt_eva_v[r_eva_mask] = -Lrs[r_eva_mask] 
    Lrs += dLrdt_eva_v
    Lvs -= dLrdt_eva_v
    T_prof_new -= er.dTdt_dqvdt_F(dLlvdt_v = dLrdt_eva_v, dry_air_density = dry_air_density_prof)

    # Small raindrop returning to cloud drops
    xrs_temp = np.divide(Lrs, Nrs, out=np.zeros_like(Lrs), where=Nrs > 0)
    cloud_mask = (xrs_temp <= 0.8*er.x_star)
    Ncs[cloud_mask] += Nrs[cloud_mask]
    Nrs[cloud_mask] = 0.0
    Lcs[cloud_mask] += Lrs[cloud_mask]
    Lrs[cloud_mask] = 0.0
    if np.min(Lrs) < 0.0 or np.min(Lcs) < 0.0 or np.min(Lvs) < 0.0:
        raise RuntimeError("R_EVA", np.min(Lrs), np.min(Lcs), np.min(Lvs)) 

    # -------- Cloud Evaporation ---------
    xcs_temp, Dcs_temp, vcs_temp = er.temp_vals_F(Lcs, Ncs, er.Cloud(), moist_air_density_prof)   

    dLcdt_eva_v = er.dNLrdt_eva_F(
        T_prof, Ncs, supersaturation_liquid, er.Cloud(), 1, vcs_temp, Dcs_temp
    )
    c_eva_mask = (np.abs(dLcdt_eva_v)<Lcs)
    Lcs[c_eva_mask] += dLcdt_eva_v[c_eva_mask]
    Lvs[c_eva_mask] -= dLcdt_eva_v[c_eva_mask]
    T_prof_new[c_eva_mask] -= er.dTdt_dqvdt_F(dLlvdt_v = dLcdt_eva_v[c_eva_mask], dry_air_density = dry_air_density_prof[c_eva_mask])
    
    # Small cloud droplets evaporating
    xcs_temp = np.divide(Lcs, Ncs, out=np.zeros_like(Lcs), where=Ncs > 0)
    cloud_mask = (xcs_temp <= 0.9*er.xc_nuc)
    Ncs[cloud_mask] = 0.0
    Lvs[cloud_mask] += Lcs[cloud_mask]
    T_prof_new[cloud_mask] += er.dTdt_dqvdt_F(dLlvdt_v = Lcs[cloud_mask], dry_air_density = dry_air_density_prof[cloud_mask])
    Lcs[cloud_mask] = 0.0
    if np.min(Lcs) < 0.0 or np.min(Lvs) < 0.0:
        raise RuntimeError("C_EVA", np.min(Lcs), np.min(Lvs))

    # ------- Saturation adjustment with Lvs happens outside of this function --------

    mixing_ratio_new = Lvs / dry_air_density_prof
    moist_air_density_next = (
        er.eps * p_prof * (1.0 + mixing_ratio_new)
        /
        (er.Ra * T_prof_new * (mixing_ratio_new + er.eps))
    )

    
    return {"Ncs": Ncs,        # cloud
            "Lcs": Lcs,        # cloud
            "Nrs": Nrs,        # rain
            "Lrs": Lrs,        # rain
            "Nis": Nis,        # ice
            "Lis": Lis,        # ice
            "Nss": Nss,        # snow
            "Lss": Lss,        # snow
            "Ngs": Ngs,        # graupel
            "Lgs": Lgs,        # graupel
            "Temperature":T_prof_new,
            "mixing_ratio":mixing_ratio_new,
            "air_densities": moist_air_density_prof
           }