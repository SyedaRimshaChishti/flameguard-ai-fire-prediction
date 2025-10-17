#!/usr/bin/env python3
"""Test script for FlameGuard app"""

from fwi_calculator import calculate_ffmc, calculate_dmc, calculate_dc, calculate_isi
from datetime import datetime

def test_fwi_calculations():
    """Test FWI calculations with sample data"""
    print("Testing FWI calculations...")
    
    # Sample inputs
    temp = 25.0
    rh = 45.0
    wind = 15.0
    rain = 0.0
    month = datetime.now().month
    
    try:
        ffmc = calculate_ffmc(temp, rh, wind, rain)
        print(f"FFMC: {ffmc:.2f}")
        
        dmc = calculate_dmc(temp, rh, rain, month)
        print(f"DMC: {dmc:.2f}")
        
        dc = calculate_dc(temp, rain, month)
        print(f"DC: {dc:.2f}")
        
        isi = calculate_isi(wind, ffmc)
        print(f"ISI: {isi:.2f}")
        
        print("All FWI calculations completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error in FWI calculations: {e}")
        return False

if __name__ == "__main__":
    test_fwi_calculations()