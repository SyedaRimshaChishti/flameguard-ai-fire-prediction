import math

def calculate_ffmc(temp, rh, wind, rain, ffmc_prev=85.0):
    """Calculate Fine Fuel Moisture Code (FFMC)"""
    # Bound inputs to reasonable ranges
    temp = max(-50, min(temp, 60))
    rh = max(0, min(rh, 100))
    wind = max(0, min(wind, 100))
    rain = max(0, rain)
    
    if rain > 0.5:
        rf = rain - 0.5
        if ffmc_prev <= 65.0:
            mr = ffmc_prev + 42.5 * rf * math.exp(-100.0 / (251.0 - ffmc_prev)) * (1.0 - math.exp(-6.93 / rf))
        else:
            mr = ffmc_prev + 42.5 * rf * math.exp(-100.0 / (251.0 - ffmc_prev)) * (1.0 - math.exp(-6.93 / rf)) + 0.0015 * (ffmc_prev - 65.0) ** 2 * math.sqrt(rf)
        mr = min(mr, 101.0)
        ffmc_prev = 101.0 - mr
    
    ed = 0.942 * (rh ** 0.679) + 11.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - 1.0 / math.exp(rh * 0.115))
    
    if ffmc_prev > ed:
        ko = 0.424 * (1.0 - (rh / 100.0) ** 1.7) + 0.0694 * math.sqrt(wind) * (1.0 - (rh / 100.0) ** 8)
        kd = ko * 0.581 * math.exp(0.0365 * temp)
        m = ed + (ffmc_prev - ed) / 10.0 ** kd
    else:
        ew = 0.618 * (rh ** 0.753) + 10.0 * math.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1.0 - 1.0 / math.exp(rh * 0.115))
        if ffmc_prev < ew:
            k1 = 0.424 * (1.0 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * math.sqrt(wind) * (1.0 - ((100.0 - rh) / 100.0) ** 8)
            kw = k1 * 0.581 * math.exp(0.0365 * temp)
            m = ew - (ew - ffmc_prev) / 10.0 ** kw
        else:
            m = ffmc_prev
    
    return 101.0 - m

def calculate_dmc(temp, rh, rain, month, dmc_prev=6.0):
    """Calculate Duff Moisture Code (DMC)"""
    # Bound inputs to reasonable ranges
    temp = max(-50, min(temp, 60))
    rh = max(0, min(rh, 100))
    rain = max(0, rain)
    month = max(1, min(month, 12))
    
    if rain > 1.5:
        re = 0.92 * rain - 1.27
        mo = 20.0 + 280.0 / math.exp(0.023 * dmc_prev)
        if dmc_prev <= 33.0:
            b = 100.0 / (0.5 + 0.3 * dmc_prev)
        elif dmc_prev <= 65.0:
            b = 14.0 - 1.3 * math.log(dmc_prev)
        else:
            b = 6.2 * math.log(dmc_prev) - 17.2
        mr = mo + 1000.0 * re / (48.77 + b * re)
        pr = 244.72 - 43.43 * math.log(mr - 20.0)
        dmc_prev = max(pr, 0.0)
    
    if temp > -1.1:
        day_length = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0]
        le = day_length[month - 1]
        k = 1.894 * (temp + 1.1) * (100.0 - rh) * le * 0.000001
    else:
        k = 0.0
    
    return dmc_prev + 100.0 * k

def calculate_dc(temp, rain, month, dc_prev=15.0):
    """Calculate Drought Code (DC)"""
    # Bound inputs to reasonable ranges
    temp = max(-50, min(temp, 60))
    rain = max(0, rain)
    month = max(1, min(month, 12))
    
    if rain > 2.8:
        rd = 0.83 * rain - 1.27
        qo = 800.0 * math.exp(-dc_prev / 400.0)
        qr = qo + 3.937 * rd
        dr = 400.0 * math.log(800.0 / qr)
        dc_prev = max(dr, 0.0)
    
    if temp > -2.8:
        day_length = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6]
        lf = day_length[month - 1]
        v = 0.36 * (temp + 2.8) + lf
        v = max(v, 0.0)
    else:
        v = 0.0
    
    return dc_prev + 0.5 * v

def calculate_isi(wind, ffmc):
    """Calculate Initial Spread Index (ISI)"""
    wind = max(0, min(wind, 100))  # Limit wind to reasonable range
    ffmc = max(0, min(ffmc, 101))  # Limit FFMC to valid range
    
    mo = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    
    # Prevent overflow in exponential calculations
    exp_arg1 = min(-0.1386 * mo, 700)  # Limit to prevent overflow
    ff = 19.115 * math.exp(exp_arg1) * (1.0 + mo ** 5.31 / 49300000.0)
    
    exp_arg2 = min(0.05039 * wind, 700)  # Limit to prevent overflow
    return ff * math.exp(exp_arg2)