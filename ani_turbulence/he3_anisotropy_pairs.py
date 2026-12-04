#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 12 15:52:38 2025

@author: shart
"""

#--------imports--------#
import os
import sys
import glob
import time
import sunpy.map
import numpy as np
import pandas as pd
import matplotlib.colors
import astropy.units as u
from datetime import datetime
import spacepy.pycdf as pycdf
from datetime import timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from astropy.coordinates import SkyCoord
from matplotlib.patches import FancyArrowPatch

plt.rcParams["font.family"] = "Helvetica"
np.seterr(divide='ignore', invalid='ignore')

#required line to import shared solopy package
if os.path.dirname(os.getcwd()) not in sys.path: sys.path.insert(0,os.path.dirname(os.getcwd())) 
from solopy import read_solo
from solopy import spectral_analysis as SA
from solopy import general_funcs as gf
from solopy import ephemeris as ephem

#------------All Programs------------#
def load_event(event_num):
    csv_path = '/Users/shart/Nextcloud/Shared/NC_Hart/solo/Anisotropy/AnisotropyPairs/AnisotropyPairs.csv'
    events = pd.read_csv(csv_path,skiprows=2)
    ev = events.iloc[event_num-1]
    times = {'start_lo':ev['start_lo'],'peak_lo':ev['peak_lo'],'stop_lo':ev['stop_lo'],
                'start_hi':ev['start_hi'],'peak_hi':ev['peak_hi'],'stop_hi':ev['stop_hi']}
    times = str2dt(times)
    start = pd.to_datetime(ev['start_pd'])
    stop = pd.to_datetime(ev['stop_pd'])
    so_dist = ev['solo_dist (AU)']
    event_no = ev['number']
    return start, stop, so_dist, event_no, times

def str2dt(times):
    for i, t in enumerate(times.keys()):
        times[t] = pd.to_datetime(times[t])
    return times

def get_species_props(species,color):
    if color == 1:
        if species == 'H': color = 'black'
        if species == 'He3': color = 'red'
        if species == 'He4': color = 'blue'
        if species == 'O': color = 'orange'
        if species == 'Fe': color = 'green'
        return color

def get_event_zoom(event_num):
    if event_num == 1:
        x1, y1, x2, y2 = 200, -400, 700, 100
    if event_num == 3:
        x1, y1, x2, y2 = 0, -150, 500, 350   
    if event_num == 4:
        x1, y1, x2, y2 = 300, 0, 800, 500
    return x1, y1, x2, y2

def get_event_params(event_num):
    if event_num == 1:
        species = ['He3','He4']
        energies = [0.2,0.2] 
        factors = [3, 1]
    if event_num == 2:
        species = ['He3','He4']
        energies = [0.2,0.2] 
        factors = [1, 1]
    if event_num == 3:
        species = ['He3','He4']
        energies = [0.2,0.2] 
        factors = [3, 1]   
    if event_num == 4:
        species = ['He3','He4']
        energies = [0.2,0.2] 
        factors = [6, 1]   
    if event_num == 5:
        species = ['He3','He4']
        energies = [0.4,0.4] 
        factors = [3,1]   
    if event_num == 6:
        species = ['He3','He4']
        energies = [0.2,0.2] 
        factors = [2, 1]
    if event_num == 7:
        species = ['He3','He4']
        energies = [0.2, 0.2] 
        factors = [2, 1]   
    return energies, species, factors

def get_cadence(cadence):
    #Input cadence in milliseconds or seconds
    index = cadence.find('ms')
    if index == -1:
        index = cadence.find('s')
    dt = np.timedelta64(int(cadence[0:index]),'ms')
    return dt

def get_gyrofreq(bmag, fracs):
    frac = np.atleast_1d(np.array(fracs))
    p_gyro = 1.602e-19*bmag*1e-9/(2*np.pi*1.67e-27)
    gyros = frac[:, None] * p_gyro
    gyros = gyros[0:frac.size]
    return gyros[0] if np.isscalar(fracs) else gyros

def mag_resample(data, uni_t, resample):
    n = data.size//resample
    time_avg = uni_t[:n*resample:resample]
    data_avg = data[:n*resample].reshape(n, resample).mean(axis=1)
    return data_avg, time_avg

def load_wavelet(mag, cadence):
    Nwave = 40
    dt = get_cadence(cadence)
    mag['T_UNI'] = pd.date_range(start=mag['EPOCH'][0],end=mag['EPOCH'][-1],freq=cadence)
    
    epoch64 = (mag['EPOCH'] - np.datetime64('2020-01-01T00:00:00'))/dt
    uni64 = (mag['T_UNI'] - np.datetime64('2020-01-01T00:00:00'))/dt
    mag['B_RTN_INTERP'] = np.array([np.interp(uni64, epoch64, mag['B_RTN'][:,i]) for i in np.arange(4)])
    mag['B_RTN_INTERP'][np.isnan(mag['B_RTN_INTERP'])] = 0
    start_time = time.time()
    wfreq, waveBr, powerBr, _, Br_cwt, _ = SA.Wavelet(mag['B_RTN_INTERP'][0,:], dt/np.timedelta64(1,'s'), Nwave)
    wfreq, waveBt, powerBt, _, Bt_cwt, _ = SA.Wavelet(mag['B_RTN_INTERP'][1,:], dt/np.timedelta64(1,'s'), Nwave)
    wfreq, waveBn, powerBn, _, Bn_cwt, _ = SA.Wavelet(mag['B_RTN_INTERP'][2,:], dt/np.timedelta64(1,'s'), Nwave)
    print ('Wavelet Transform: %.2f sec'%(time.time()-start_time))
    
    mag['TRACE_B_CWT'] = np.abs(Br_cwt)**2 + np.abs(Bt_cwt)**2 + np.abs(Bn_cwt)**2
    mag['FREQ'] = wfreq
    return mag



def event_avg_wavepower(time, power, start, stop, single_val=0, ari_geo='geo'):
    idx = np.where((time >= start) & (time < stop))
    if ari_geo == 'ari':
        avg_power = np.nanmean(power[idx])
    if ari_geo == 'geo':
        avg_power = 10**(np.nanmean(np.log10(power[idx])))
    if single_val == 1:
        return avg_power
    if single_val == 0:
        time_span = time[idx]
        return time_span, np.ones(time_span.size)*avg_power

def plot_AB_mag(event_num,start,stop,dist,cadence='500ms',resolution='4sec',\
                tof=3,freq='10T',ybins=160,m_range=[10,80],savfig=False):
    oos_spec_A, oos_dt_A, oos_A = read_solo.load_oos_spec(start,stop,scope='A',tof=tof,freq=freq,ybins=ybins,m_range=m_range)
    oos_spec_B, oos_dt_B, oos_B = read_solo.load_oos_spec(start,stop,scope='B',tof=tof,freq=freq,ybins=ybins,m_range=m_range)
    mag = read_solo.load_mag(start,stop,resolution=resolution)
    mag = load_wavelet(mag,cadence=cadence)
    pas = read_solo.load_pas(start,stop)
    
    gyros = get_gyrofreq(mag['B_RTN_INTERP'][-1,:-1],[1,8/16,13/56])
    f_cp, f_che, f_cfe = gyros[0], gyros[1], gyros[2]
    P_he = SA.wavepower_at_freq(mag['FREQ'], mag['TRACE_B_CWT'], f_che)
    P_fe = SA.wavepower_at_freq(mag['FREQ'], mag['TRACE_B_CWT'], f_cfe)

    speed = np.linalg.norm(pas['V_RTN'],axis=1)
    dens = pas['N']
    
    norm = matplotlib.colors.Normalize(vmin=1,vmax=np.max([np.max(oos_spec_A),20]))
    cmap = plt.cm.jet
    cmap.set_under((1,1,1))
    colors = ['r','g','b','k']
    date_form = mdates.DateFormatter('%b. %d')
    
    fig = plt.figure(figsize=(9,7.5))
    gs = fig.add_gridspec(9,1)
    ax0 = fig.add_subplot(gs[0:2,0])
    ax1 = fig.add_subplot(gs[2:4,0],sharex=ax0)
    ax2 = fig.add_subplot(gs[4,0],sharex=ax0)
    ax3 = fig.add_subplot(gs[5,0],sharex=ax0)
    ax4 = fig.add_subplot(gs[6:8,0],sharex=ax0)
    ax5 = fig.add_subplot(gs[8,0],sharex=ax0)
    axs = [ax0,ax1,ax2,ax3,ax4,ax5]
    for ax in axs:
        gf.multiple_locator(ax,major=1/2)
        gf.tick_parameters(ax)
        if ax == ax5:
            gf.tick_parameters(ax,labelbottom=True)
    ax01 = [ax0,ax1]
    scope = ['A','B']
    
    for i in np.arange(0,2):
        if i == 0: oos_dt, oos, oos_spec = oos_dt_A,oos_A,oos_spec_A
        if i == 1: oos_dt, oos, oos_spec = oos_dt_B,oos_B,oos_spec_B
        e2d = ax01[i].pcolormesh(oos_dt[0:-1],oos[0:-1],oos_spec,cmap=cmap,rasterized=True,norm=norm)
        ax01[i].set_ylabel('1/v (hr/AU)',fontsize=9)
        ax01[i].set_ylim(0.1,20)
        ax01[i].set_xlim(oos_dt[0]-timedelta(minutes=10),oos_dt[-1]+timedelta(minutes=10))
        ax01[i].annotate('SIS-%s'%scope[i],xy=(0.01,0.85),xycoords='axes fraction',fontsize=16)
        for j in np.arange(0,4):
            delta_t = ephem.travel_time(ephem.arc_length(dist))
            t_start = oos_dt[0]+timedelta(days=int(j))
            times = [t_start,t_start+timedelta(hours=delta_t)]
            ax01[i].plot(times,[0,20],color='black',lw=0.5)
            if i == 0: ax0.annotate('%0.2f AU'%dist,xy=(times[1],20.25),ha='center',\
                                    annotation_clip=False,xycoords='data',fontsize=8)
        cbar = fig.colorbar(e2d,cax=ax01[i].inset_axes([1.1,0.05,0.015,0.9]))
        cbar.set_label('Counts',fontsize=8), 
        cbar.set_ticks([1,np.max([np.max(oos_spec),20])])
        cbar.ax.tick_params(labelsize=8)
        secax = ax01[i].secondary_yaxis("right", functions=(gf.oos_to_epn, gf.epn_to_oos))
        secax.set_ylim(0.02,10)
        secax.set_ticks([0.023,0.05,0.1,0.5,1,10],['0.023','0.05','0.1','0.5','1','10'],fontsize=6,color='red')
        secax.set_ylabel('Energy [MeV/nuc.]',fontsize=6,color='red')
    

    ax2.plot(pas['Epoch'],speed,color='red',lw=0.5,ls='-')
    ax2.set_ylim(275,600)
    ax2.set_ylabel('V$_p$ (km/s)',fontsize=9)
    ax6 = ax2.twinx()
    ax6.plot(pas['Epoch'],dens,color='green',lw=0.5,ls='-')
    ax6.set_yscale('log')
    ax6.set_ylim(0.25*np.median(pas['N']),0.25*np.median(pas['N'])*10)
    ax6.set_ylabel('N$_p$ (cm$^{-3}$)',fontsize=9)
    
    for i in np.arange(0,4):
        ax3.plot(mag['EPOCH'],mag['B_RTN'][:,i],color=colors[i],lw=0.5)
        ax3.annotate(mag['LBL1_B_RTN'][i],xy=(1.01,0.7-0.2*i),xycoords='axes fraction',ha='left',color=colors[i])
    ax3.set_ylabel('IMF (nT)',fontsize=9)

    cwt_map = plt.cm.inferno
    minl, maxl = -1.5,4.5
    lvls = np.linspace(minl,maxl,int(2*(maxl-minl)+1))
    cwt = ax4.contourf(mag['T_UNI'][:-1], mag['FREQ'], np.log10(mag['TRACE_B_CWT']), levels=lvls,cmap=cwt_map,vmin=minl,vmax=maxl,extend='both')
    for col in cwt.collections:
        col.set_rasterized(True)
        
    ax4.plot(mag['T_UNI'][:-1],f_cp,color='white',lw=0.25) 
    ax4.plot(mag['T_UNI'][:-1],f_che,color='cyan',lw=0.25)
    ax4.plot(mag['T_UNI'][:-1],f_cfe,color='palegreen',lw=0.25) 
    ax4.set_yscale('log')
    ax4.set_ylim([5e-3,5e-1])
    ax4.set_ylabel('Frequency (Hz)',fontsize=9)
    cbar = fig.colorbar(cwt,cax=ax4.inset_axes([1.02,0.05,0.015,0.9]))
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(r'Power [$(nT)^{2}/Hz$]',fontsize=8)
    
    res = 360
    P_fe_r, t_fe_r = mag_resample(P_fe,mag['T_UNI'],res)
    t_lo, P_lo = event_avg_wavepower(t_fe_r, P_fe_r, start_lo, stop_lo)
    t_hi, P_hi = event_avg_wavepower(t_fe_r, P_fe_r, start_hi, stop_hi)
    
    ax5.plot(t_fe_r,np.log10(P_fe_r),color='black',lw=0.5)
    ax5.plot(t_lo,np.log10(P_lo),color='blue',lw=3)
    ax5.annotate('log[P$_{LO}$]: %.1f'%np.log10(P_lo[0]),xy=(1.01,0.6),xycoords='axes fraction',ha='left',color='blue',fontsize=12)
    ax5.plot(t_hi,np.log10(P_hi),color='red',lw=3)
    ax5.annotate('log[P$_{HI}$]: %.1f'%np.log10(P_hi[0]),xy=(1.01,0.3),xycoords='axes fraction',ha='left',color='red',fontsize=12)
    ax5.set_ylim(-1,2)
    ax5.set_ylabel('Wavepower\n(nT$^2$/Hz)',fontsize=9)
    ax5.set_yticks([-1,0,1])
    date_form = mdates.DateFormatter('%H:%M\n%b. %-d')
    ax5.xaxis.set_major_formatter(date_form)
    ax5.set_xlabel('Date (%d)'%oos_dt[0].year)
    
    fig.tight_layout()
    fig.subplots_adjust(hspace=0)
    if savfig == True:
        fig.savefig('/Users/shart/Nextcloud/Shared/NC_Hart/solo/Anisotropy/AnisotropyPairs/Events/Event%d/overview.png'%event_num,dpi=600)
    return 

def plot_euv_jet(event_num,solo_dist,savfig=False):
    path = '/Users/shart/Nextcloud/Shared/NC_Hart/solo/Anisotropy/AnisotropyPairs/Events/Event%d/'%event_num
    f = np.sort(glob.glob(path+'*.fits'))
    x1, y1, x2, y2 = get_event_zoom(event_num)
    fig = plt.figure(figsize=(10,5))  
    gs = fig.add_gridspec(1,2)
    for i in range(0,2):
        before, after = f[2*i], f[2*i+1]
        #before, after = f[i], f[i+1]

        bef = sunpy.map.Map(before).rotate(missing=0)
        aft = sunpy.map.Map(after).rotate(missing=0)
        aft = aft.resample(bef.dimensions * u.pix)
        if event_num == 1 or event_num == 3 or event_num == 4 or event_num == 7:
            dnorm = matplotlib.colors.Normalize(vmin=-250, vmax=250)
            dist = 1
        else:
            dnorm = matplotlib.colors.Normalize(vmin=-1000, vmax=1000)
            dist = solo_dist
        dimg = aft-bef.quantity
        m = sunpy.map.Map(before)
        dimg = sunpy.map.Map(np.nan_to_num(dimg.data, nan=0.0), dimg.meta)
        bot_left = SkyCoord(x1*u.arcsec,y1*u.arcsec,frame=dimg.coordinate_frame)
        top_right = SkyCoord(x2*u.arcsec,y2*u.arcsec,frame=dimg.coordinate_frame)
        dimg = dimg.submap(bot_left,top_right=top_right)
    
        ax = fig.add_subplot(gs[0,i],projection=dimg)
        p = dimg.plot(axes=ax,norm=dnorm,cmap='gray',rasterized=True)
        
        ax.grid(False)
        limb = dimg.draw_limb()
        ax.set_xlabel(' ')
        ax.set_ylabel(' ')
        for i in ['x','y']:
            ax.tick_params(axis=i,labelleft=False,labelright=False)
    fig.tight_layout()
    if savfig == True:
        fig.savefig('/Users/shart/Nextcloud/Shared/NC_Hart/solo/Anisotropy/AnisotropyPairs/Events/Event%d/solar_diffs.png'%event_num,dpi=600)

def anisotropy_tseries(event_num,times,species='He4',wavelet=0,elec=0,savfig=False):
    start, stop, dist, event_no, times = load_event(event_num)
    sis_a, sis_b = read_solo.load_sis_rebinned(start, stop, rate='30sec',factor=10)#,factor=30)
    pas = read_solo.load_pas(start, stop)
    energies, species, factors = get_event_params(event_num)
    if wavelet == 0:
        mag = read_solo.load_mag(start,stop,resolution='1min')
    if wavelet == 1:
        mag = read_solo.load_mag(start,stop,resolution='4sec')
        mag = load_wavelet(mag,cadence='500ms')
    if isinstance(species, str):
        species = [species]
    
    fig = plt.figure(figsize=(8,5))
    gs = fig.add_gridspec(5,1)
    ax0 = fig.add_subplot(gs[0:2,0])
    ax1 = fig.add_subplot(gs[2,0],sharex=ax0)
    ax2 = fig.add_subplot(gs[3,0],sharex=ax0)
    ax3 = fig.add_subplot(gs[4,0],sharex=ax0)

    energy = {}
    idx = {}
    color = {}
    sisa_flux = {}
    sisb_flux = {}
    for i, sp in enumerate(species):
        color[sp] = get_species_props(sp,color=1)
        energy[sp] = sis_a['%s_Bins_Low_Energy'%sp]+sis_a['%s_Bins_Width'%sp]/2
        e_plot = energies[i]
        idx[sp] = np.abs(energy[sp] - e_plot).argmin()
        a_flux = np.sum(sis_a['%s_Flux'%sp][:,idx[sp]:idx[sp]+3],axis=1)*factors[i]
        #a_flux = sis_a['%s_Flux'%sp][:,idx[sp]]*factors[i]
        a_flux[a_flux <= 0] = np.nan
        b_flux = np.sum(sis_b['%s_Flux'%sp][:,idx[sp]:idx[sp]+3],axis=1)*factors[i]
        #b_flux = sis_b['%s_Flux'%sp][:,idx[sp]]*factors[i]
        b_flux[b_flux <= 0] = np.nan
        print ('Nearest Energy: %.2f MeV/nuc'%energy[sp][idx[sp]])
        
        ax0.plot(sis_a['EPOCH'],a_flux,color=color[sp],lw=1.25,marker='o',ms=3)
        ax0.plot(sis_b['EPOCH'],b_flux,color=color[sp],ls='--',lw=1.25,marker='D',ms=3)
        ax0.annotate('%s %.2f MeV/n'%(sp,energy[sp][idx[sp]]),xy=(0.02,0.87-0.1*i),xycoords='axes fraction',color=color[sp],fontsize=12)
        
        ma_window=1
        fo_ani = gf.ma_front((a_flux-b_flux)/(a_flux+b_flux),window=ma_window,axis=0,ignore_nan=True)#**2
        ev_idx = np.where((sis_a['EPOCH'] > times['start_lo']) & (sis_a['EPOCH'] < times['stop_hi']))[0]
        ax1.plot(sis_a['EPOCH'][ev_idx]+timedelta(minutes=ma_window/4),fo_ani[ev_idx],ls='-',marker='x',lw=1.25,color=color[sp])
    print ('')
    if event_num == 1:
        ax0.set_xlim(sis_a['EPOCH'][0]+timedelta(days=1),sis_a['EPOCH'][-1])
    elif event_num == 4:
        ax0.set_xlim(sis_a['EPOCH'][0],sis_a['EPOCH'][-1]-timedelta(days=1))
        ax0.set_ylim(1e-1,5e1)
    elif event_num == 6:
        ax0.set_xlim(sis_a['EPOCH'][0],sis_a['EPOCH'][-1]-timedelta(hours=12))
    elif event_num == 7:
        ax0.set_xlim(sis_a['EPOCH'][0]+timedelta(hours=12),sis_a['EPOCH'][-1])
    else:
        ax0.set_xlim(sis_a['EPOCH'][0],sis_a['EPOCH'][-1])
    
    l1, = ax0.plot([0],[0],ls='-',color='k',lw=1.25)
    l2, = ax0.plot([0],[0],ls='--',color='k',lw=1.25)
    ax0.legend([l1,l2],['SIS-A','SIS-B'],loc='upper right')
    ax0.set_ylabel('Differential Flux\n[(cm$^{-2}$ s$^{-1}$ sr$^{-1}$ (MeV/nuc)$^{-1}$]',fontsize=9)
    ax0.set_yscale('log')
    ax0.tick_params(labelsize=9)
    
    # iso_corr_ratio, iso_corr_ani = read_solo.cg_ratio(sis_a['EPOCH'], pas['Epoch'], 
    #                                                   pas['V_SRF'], energy[sp][idx[sp]], 
    #                                                   gamma=2, energy_corr=1)
    # cg, = ax1.plot(sis_a['EPOCH'],iso_corr_ani,color='gray',lw=1.5)
    # ax1.legend([cg],['CG ($\gamma$ = 2)'],loc='upper left')
    ax1.set_ylim(0,1)
    ax1.set_yticks([0,0.25,0.5,0.75,1],['','0.25','0.5','0.75',''])
    ax1.tick_params(labelsize=9)
    ax1.set_ylabel('First-Order\nAnisotropy',fontsize=9)
    
    colors = ['r','g','b','k']
    for i in np.arange(0,4):
        ax2.plot(mag['EPOCH'],mag['B_RTN'][:,i],color=colors[i],lw=0.5,zorder=4-i)
        ax2.annotate(mag['LBL1_B_RTN'][i],xy=(1.005,0.7-0.2*i),xycoords='axes fraction',ha='left',color=colors[i])
    ax2.set_yticks([-10,0,10])
    ax2.set_ylim(-20,20)
    ax2.set_ylabel('IMF (nT)',fontsize=9)
    
    if elec == 1:
        eas = read_solo.load_eas_rebinned(start,stop,t_factor=4,pa_factor=2,ignore_nan=True)
        energy = 150 #eV
        idx = np.abs(eas['SWA_EAS_ENERGY']-energy).argmin()
        unnormed_pad = eas['SWA_EAS_NMPAD_PSD_DATA'][:-1,:-1,idx].T
        unnormed_pad[unnormed_pad < 0] = 0
        pad = unnormed_pad#/np.max(unnormed_pad,axis=0)
        pad = np.array(pad)
        vmin, vmax = np.nanmedian(pad)*0.1, np.nanmedian(pad)+2*np.nanstd(pad)

        gap = np.where(np.diff(eas['EPOCH']) > timedelta(hours=1))
        pad[:,gap] = 0.99*vmin
        cmap = plt.cm.plasma
        cmap.set_bad((0,0,0))
        cmap.set_under((0,0,0))
        norm=matplotlib.colors.LogNorm(vmin=vmin,vmax=vmax)
        eas2d = ax3.pcolormesh(eas['EPOCH'],eas['SWA_EAS_PA'],pad,cmap=cmap,norm=norm,rasterized=True)
        ax3.set_ylabel('Elec. PAD ($\degree$)\n%.1f eV'%eas['SWA_EAS_ENERGY'][idx])
        ax3.set_yticks([1,45,90,135,179],['0','45','90','135','180'])
        ax3.set_ylim(1,179)
        cbar = fig.colorbar(eas2d,cax=ax3.inset_axes([1.01,0.05,0.015,0.9]))
        cbar.set_label('Phase Sp.\nDens.',fontsize=9)
        #cbar.set_ticks([1e2, 1e3])
        cbar.ax.tick_params(labelsize=9)
        
    axs = [ax0,ax1,ax2,ax3]
    for ax in axs:
        gf.multiple_locator(ax,major=1/2)
        gf.tick_parameters(ax)
        if ax == axs[-1]:
            date_form = mdates.DateFormatter('%H:%M\n%b. %-d')
            ax.xaxis.set_major_formatter(date_form)
            gf.tick_parameters(ax,labelbottom=True)
            ax.set_xlabel('Date (%d in UTC)'%sis_a['EPOCH'][-1].year)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0,bottom=0.125)
    if savfig == True:
        fig.savefig('/Users/shart/Nextcloud/Shared/NC_Hart/solo/Anisotropy/AnisotropyPairs/Events/Event%d/ani_tseries.png'%event_num,dpi=600)
    return

def strahl_pad(event_num):
    if event_num == 1 or event_num == 2 or event_num == 3 or event_num == 7: strahl_pa = np.pi
    if event_num == 4 or event_num == 5 or event_num == 6: strahl_pa = 0
    return strahl_pa

def angle_between(v1, v2):
    dot = np.dot(v1, v2)
    norm = np.linalg.norm(v1,axis=1) * np.linalg.norm(v2)
    cosang = dot / norm
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.arccos(cosang)

def pa_ani_subdivide(dat_t, dat, times):
    prefix = ['start','peak','stop']
    suffix = ['lo','hi']
    sub = {}
    for s, suf in enumerate(suffix):
        for p in range(2):
            a = prefix[p]+'_'+suf
            b = prefix[p+1]+'_'+suf
            c = prefix[p]+'_'+prefix[p+1]+'_'+suf
            idx = np.where((dat_t >= times[a]) & (dat_t < times[b]))[0]
            sub[c] = dat[idx]
    return sub

def gaussian_with_noise(x, amp=1.0, mu=0.0, sigma=1.0, noise_std=0.1):
    y = amp * np.exp(-(x - mu)**2 / (2 * sigma**2))
    noise = np.random.normal(0, noise_std, size=x.shape)
    return y + noise

def sis_pitch_angle(event_num, factor=10, binned=0, projection=None):
    start, stop, dist, event_no, times = load_event(event_num)
    sis_a, sis_b, pas = read_solo.load_sis_cg_corrected(start, stop, rate='30sec',factor=factor,gamma=2)
    mag = read_solo.load_mag(start,stop,resolution='1min')
    B = mag['B_RTN']
    B_ds = B[:(B.shape[0]//int(factor/2))*int(factor/2)].reshape(-1, int(factor/2), 4).mean(axis=1)
    B_t = mag['EPOCH'][:(B.shape[0]//int(factor/2))*int(factor/2):int(factor/2)]
    B_2D = B_ds[:,:2]
    
    pa = angle_between(B_2D,np.array([1,0]))#*180/np.pi
    pa_full = -1*pa*np.sign(B_2D[:,1])
    pa_strahl = pa_full + strahl_pad(event_num)
    pa_strahl[pa_strahl > np.pi] -= 2*np.pi
    pa_strahl[pa_strahl < -np.pi] += 2*np.pi
    
    energy, species, _ = get_event_params(event_num)
    sp, energy = species[-1], energy[-1]
    energies = sis_a['%s_Bins_Low_Energy'%sp]+sis_a['%s_Bins_Width'%sp]/2
    idx = np.abs(energies - energy).argmin()
    print ('Nearest %s Energy: %.2f MeV/nuc'%(sp,energies[idx]))  
    
    #a_flux = sis_a['%s_Flux'%sp][:,idx]
    a_flux = np.sum(sis_a['%s_Flux_CG'%sp][:,idx:idx+3],axis=1)
    a_flux[a_flux <= 0] = np.nan
    #b_flux = sis_b['%s_Flux'%sp][:,idx]
    b_flux = np.sum(sis_b['%s_Flux_CG'%sp][:,idx:idx+3],axis=1)
    b_flux[b_flux <= 0] = np.nan
    fo_ani = (a_flux-b_flux)/(a_flux+b_flux)
    
    pa_sub = pa_ani_subdivide(B_t, pa_strahl, times)
    ani_sub = pa_ani_subdivide(B_t, fo_ani, times)
    colors = ['blue','red']
    
    fig = plt.figure(figsize=(5.5,5.5))
    ax = fig.add_subplot(projection='polar')
    ax.set_ylim(-1,1)
    ax.set_yticks([-1,-0.5,0,0.5,1],['-1','-0.5','0','0.5','1'])
    if projection == 'polar':
        ax.set_theta_zero_location("W")   # W = west (left)
        ax.set_theta_direction(-1)
        read_solo.draw_sis_fov(ax,projection='polar')
        ax.set_rlabel_position(-45)
    else:
        ax.set_xlabel('IMF Clock Angle',fontsize=14)
        ax.set_ylabel('First-Order Anisotropy',fontsize=14)
        ax.set_xlim(-np.pi,np.pi)
        ax.set_xticks([-np.pi,-3*np.pi/4,-np.pi/2,-np.pi/4,0,np.pi/4,np.pi/2,3*np.pi/4,np.pi],
                      ['-180','-135','-90','-45','0','45','90','135','180'])
        
    if binned == 1:
        pa_bins = np.linspace(-np.pi,np.pi,36)
        ani_bins = np.zeros(pa_bins.size)
        ani_bins_err = np.zeros(pa_bins.size)
        for k, key in enumerate(pa_sub.keys()):
            if 'stop' in key:
                for b in np.arange(0,pa_bins.size)-1:
                    idx = np.where((pa_sub[key] > pa_bins[b]) & (pa_sub[key] <= pa_bins[b+1]))[0]
                    if idx.size > 2:
                        vals = np.array(ani_sub[key][idx])
                        ani_bins[b] = np.nanmedian(vals)
                        ani_bins_err[b] = np.nanstd(vals)
                    else:
                        ani_bins[b] = np.nan
                ax.errorbar(pa_bins,ani_bins,ani_bins_err,marker='o',ms=5,color=colors[k//2],elinewidth=0.7)
    else:
        for k, key in enumerate(pa_sub.keys()):
            syms = ['white',colors[k//2]]
            # if 'start' in key:
            #     ax.plot(pa_sub[key],ani_sub[key],marker='o',mfc=syms[0],ls='',ms=4,color=colors[k//2])
            if 'stop' in key:
                ax.plot(pa_sub[key],ani_sub[key],marker='o',mfc=syms[1],ls='',ms=4,color=colors[k//2])
    fig.tight_layout()
    fig.savefig('/Users/shart/Nextcloud/Shared/NC_Hart/solo/Anisotropy/AnisotropyPairs/Events/Event%d/pad_binned%d.png'%(event_num,binned),dpi=600)
    return

def sis_pitch_angle_example(projection): 
    fig = plt.figure(figsize=(5.5,5.5))
    ax = fig.add_subplot(projection=projection)
    ax.set_ylim(-1.01,1.01)
    ax.set_yticks([-1,-0.5,0,0.5,1],['-1','-0.5','0','0.5','1'])
    ax.tick_params(labelsize=12)
    read_solo.draw_sis_fov(ax,projection=projection)
    if projection=='polar':
        ax.set_theta_zero_location("W")   # W = west (left)
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(-45)
    else:
        ax.set_xlabel('IMF Clock Angle',fontsize=14)
        ax.set_ylabel('First-Order Anisotropy',fontsize=14)
        ax.set_xlim(-np.pi,np.pi)
        ax.set_xticks([-np.pi,-3*np.pi/4,-np.pi/2,-np.pi/4,0,np.pi/4,np.pi/2,3*np.pi/4,np.pi],
                      ['-180','-135','-90','-45','0','45','90','135','180'])
    
    xplot = np.linspace(-35,95,200)*np.pi/180
    yplot = gaussian_with_noise(xplot, amp=0.5, mu=np.pi/6, sigma=np.pi/6, noise_std=0.05)
    
    xplot2 = np.linspace(19,41,50)*np.pi/180
    yplot2 = gaussian_with_noise(xplot2, amp=0.5, mu=np.pi/6, sigma=np.pi/9, noise_std=0.05)
    
    xplot3 = np.linspace(-35,95,200)*np.pi/180
    yplot3 = gaussian_with_noise(xplot3, amp=0.7, mu=np.pi/6, sigma=np.pi/4, noise_std=0.05)
    
    ax.plot(xplot,yplot,ls='',marker='o',ms=4,color='blue')
    ax.plot(xplot,np.ones(yplot.size)*np.mean(yplot),ls='-',lw=2,color='blue')
    ax.plot(xplot2,yplot2,ls='',marker='o',ms=4,color='red')
    ax.plot(xplot,np.ones(yplot.size)*np.mean(yplot2),ls='-',lw=2,color='red')
    # ax.plot(xplot,yplot3,ls='',marker='o',ms=4,color='red')
    # ax.plot(xplot,np.ones(yplot.size)*np.mean(yplot3),ls='-',lw=2,color='red')
    fig.tight_layout()
    return

if __name__ == '__main__':
    #for i in np.arange(1,9):
    event_num = 5
    start, stop, dist, event_no, times = load_event(event_num)
    print ('Running from %s to %s'%(start,stop))
    sis_pitch_angle(event_num,binned=1,projection='polar')
    #anisotropy_tseries(event_num, start, stop, elec=1)#,'He4'])    
    #plot_euv_jet(event_num, dist,savfig=True)
    #plot_AB_mag(event_num,start,stop,dist,savfig=True,m_range=[10,80])
    #ept = plot_ept_protons(event_num,start,stop)




























def plot_ept_protons(event_num,start,stop):
    ept = read_solo.load_ept(start,stop)
    ept = read_solo.rebin_ept(ept,tfactor=2)
    ept = read_solo.rebin_ept(ept,efactor=2)
    dt = np.array(ept['EPOCH'])
    energy = np.array(ept['Ion_Energy'])
    flux_sw, flux_asw = ept['Ion_Flux_S'], ept['Ion_Flux_A']
    flux_nth, flux_sth = ept['Ion_Flux_N'], ept['Ion_Flux_D']
    
    cmap = plt.cm.jet
    cmap.set_bad((0,0,0))
    norm = mcolors.LogNorm(vmin=3e-2,vmax=3e3)
    fig = plt.figure(figsize=(9,5))
    gs = fig.add_gridspec(4,1)
    ax0 = fig.add_subplot(gs[0,0])
    ax1 = fig.add_subplot(gs[1,0],sharex=ax0)
    ax2 = fig.add_subplot(gs[2,0],sharex=ax0)
    ax3 = fig.add_subplot(gs[3,0],sharex=ax0)
    axs = [ax0,ax1,ax2,ax3]
    names = ['Sun','A-Sun','North','South']
    for i, ax in enumerate(axs):
        ax.set_yscale('log')
        ax.set_ylabel('Energy [MeV]',fontsize=8)
        ax.annotate(names[i],xy=(0.01,0.8),xycoords='axes fraction',ha='left',fontsize=14,color='white')
        gf.multiple_locator(ax,major=1/2)
        gf.tick_parameters(ax,color='white')
        if ax == axs[-1]:
            gf.tick_parameters(ax,color='white',labelbottom=True)
            
    m2d = ax0.pcolormesh(dt,energy,(energy**2*flux_sw).T,cmap=cmap,norm=norm)
    m2d = ax1.pcolormesh(dt,energy,(energy**2*flux_asw).T,cmap=cmap,norm=norm)
    m2d = ax2.pcolormesh(dt,energy,(energy**2*flux_nth).T,cmap=cmap,norm=norm)
    m2d = ax3.pcolormesh(dt,energy,(energy**2*flux_sth).T,cmap=cmap,norm=norm)
    date_form = mdates.DateFormatter('%H:%M\n%b. %-d')
    ax3.xaxis.set_major_formatter(date_form)
    ax3.set_xlabel('Date (%d)'%dt[0].year)
    
    cbar = fig.colorbar(m2d,cax=ax3.inset_axes([1.02,0.05,0.015,3.9]),extend='both')
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(r'Differential Flux * E$^2$ [(]cm$^{-2}$ sr$^{-1}$ s$^{-1}$ MeV]',fontsize=9)
    
    fig.tight_layout()
    fig.subplots_adjust(hspace=0)
    return ept




















    





