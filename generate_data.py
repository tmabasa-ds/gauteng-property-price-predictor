"""
Gauteng Property Dataset Generator
====================================
Generates a synthetic but market-realistic dataset of residential property
listings for Gauteng, South Africa.

Price anchors are sourced from:
- FNB Property Barometer (2024)
- Lightstone Residential Property Analytics (2024)
- The Africanvestor: Johannesburg Housing Prices (2026)
- Property24 suburb trend data

All prices in South African Rand (ZAR).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ---------------------------------------------------------------------------
# Suburb definitions
# Each entry: (suburb, area, median_price_zar, price_std, sqm_per_price_tier)
# Price tiers reflect Lightstone/FNB suburb-level data
# ---------------------------------------------------------------------------

SUBURBS = {
    # Premium northern suburbs — R2.5m to R9m (Lightstone/Africanvestor 2024)
    "Sandton":           {"area": "Northern Suburbs", "base_price": 4_500_000, "std": 1_800_000, "sqm_base": 220, "weight": 0.06},
    "Rosebank":          {"area": "Northern Suburbs", "base_price": 3_800_000, "std": 1_400_000, "sqm_base": 190, "weight": 0.04},
    "Morningside":       {"area": "Northern Suburbs", "base_price": 3_200_000, "std": 1_100_000, "sqm_base": 200, "weight": 0.05},
    "Bryanston":         {"area": "Northern Suburbs", "base_price": 3_500_000, "std": 1_300_000, "sqm_base": 240, "weight": 0.05},
    "Fourways":          {"area": "Northern Suburbs", "base_price": 2_200_000, "std": 900_000,   "sqm_base": 185, "weight": 0.07},
    "Dainfern":          {"area": "Northern Suburbs", "base_price": 3_000_000, "std": 1_000_000, "sqm_base": 210, "weight": 0.03},

    # Mid-market suburbs — R1m to R2.5m
    "Randburg":          {"area": "Western Suburbs", "base_price": 1_400_000, "std": 500_000,   "sqm_base": 145, "weight": 0.07},
    "Roodepoort":        {"area": "Western Suburbs", "base_price": 1_100_000, "std": 400_000,   "sqm_base": 130, "weight": 0.07},
    "Midrand":           {"area": "Central",          "base_price": 1_800_000, "std": 700_000,   "sqm_base": 160, "weight": 0.07},
    "Centurion":         {"area": "Pretoria",          "base_price": 1_700_000, "std": 650_000,   "sqm_base": 165, "weight": 0.07},
    "Pretoria East":     {"area": "Pretoria",          "base_price": 2_000_000, "std": 750_000,   "sqm_base": 180, "weight": 0.06},
    "Faerie Glen":       {"area": "Pretoria",          "base_price": 1_900_000, "std": 650_000,   "sqm_base": 170, "weight": 0.04},
    "Edenvale":          {"area": "East Rand",         "base_price": 1_500_000, "std": 550_000,   "sqm_base": 150, "weight": 0.05},
    "Bedfordview":       {"area": "East Rand",         "base_price": 2_100_000, "std": 800_000,   "sqm_base": 195, "weight": 0.04},
    "Boksburg":          {"area": "East Rand",         "base_price": 1_200_000, "std": 450_000,   "sqm_base": 135, "weight": 0.05},
    "Kempton Park":      {"area": "East Rand",         "base_price": 1_100_000, "std": 400_000,   "sqm_base": 130, "weight": 0.05},

    # Affordable suburbs — R600k to R1.2m (FNB affordable segment data)
    "Soweto":            {"area": "South",             "base_price": 750_000,   "std": 250_000,   "sqm_base": 95,  "weight": 0.06},
    "Lenasia":           {"area": "South",             "base_price": 850_000,   "std": 280_000,   "sqm_base": 105, "weight": 0.04},
    "Alberton":          {"area": "South",             "base_price": 1_050_000, "std": 350_000,   "sqm_base": 120, "weight": 0.05},
    "Benoni":            {"area": "East Rand",         "base_price": 1_000_000, "std": 350_000,   "sqm_base": 118, "weight": 0.05},
}

PROPERTY_TYPES = ["House", "Townhouse", "Apartment", "Cluster"]

# Property type modifiers on base price
PROPERTY_TYPE_MULTIPLIER = {
    "House":     1.10,
    "Townhouse": 0.92,
    "Apartment": 0.78,
    "Cluster":   1.05,
}

# Property type typical size adjustments
PROPERTY_TYPE_SQM_FACTOR = {
    "House":     1.20,
    "Townhouse": 0.90,
    "Apartment": 0.65,
    "Cluster":   1.00,
}

N = 1500


def generate_dataset(n=N, seed=42):
    np.random.seed(seed)

    suburbs = list(SUBURBS.keys())
    weights = np.array([SUBURBS[s]["weight"] for s in suburbs])
    weights /= weights.sum()

    suburb_col = np.random.choice(suburbs, size=n, p=weights)

    prop_type_col = []
    bedrooms_col = []
    bathrooms_col = []
    parking_col = []
    sqm_col = []
    erf_size_col = []
    age_col = []
    security_estate_col = []
    pool_col = []
    garden_col = []
    price_col = []
    area_col = []

    for suburb_name in suburb_col:
        s = SUBURBS[suburb_name]

        # Property type — apartments more common in premium/central areas
        if s["area"] in ["Northern Suburbs", "Central"]:
            pt_weights = [0.30, 0.30, 0.25, 0.15]
        elif s["area"] == "Pretoria":
            pt_weights = [0.40, 0.30, 0.15, 0.15]
        else:
            pt_weights = [0.45, 0.25, 0.15, 0.15]

        prop_type = np.random.choice(PROPERTY_TYPES, p=pt_weights)
        prop_type_col.append(prop_type)

        # Bedrooms: apartments skew smaller
        if prop_type == "Apartment":
            beds = np.random.choice([1, 2, 3], p=[0.30, 0.50, 0.20])
        elif prop_type == "Townhouse":
            beds = np.random.choice([2, 3, 4], p=[0.25, 0.55, 0.20])
        else:
            beds = np.random.choice([2, 3, 4, 5], p=[0.15, 0.40, 0.35, 0.10])
        bedrooms_col.append(beds)

        # Bathrooms: correlated with bedrooms
        baths = max(1, round(beds * np.random.uniform(0.5, 0.85)))
        bathrooms_col.append(baths)

        # Parking
        if prop_type == "Apartment":
            parking = np.random.choice([1, 2], p=[0.70, 0.30])
        else:
            parking = np.random.choice([1, 2, 3], p=[0.20, 0.55, 0.25])
        parking_col.append(parking)

        # Floor area (sqm)
        base_sqm = s["sqm_base"] * PROPERTY_TYPE_SQM_FACTOR[prop_type]
        sqm = max(40, round(np.random.normal(base_sqm + beds * 18, base_sqm * 0.18)))
        sqm_col.append(sqm)

        # Erf size — not applicable to apartments
        if prop_type == "Apartment":
            erf = 0
        elif prop_type in ["Townhouse", "Cluster"]:
            erf = max(sqm + 20, round(np.random.normal(sqm * 1.4, sqm * 0.25)))
        else:
            erf = max(sqm + 50, round(np.random.normal(sqm * 2.5, sqm * 0.6)))
        erf_size_col.append(erf)

        # Property age (years)
        age = max(0, round(np.random.exponential(12)))
        age_col.append(age)

        # Security estate — more common in premium areas and clusters
        if s["area"] == "Northern Suburbs" or prop_type == "Cluster":
            sec = np.random.choice([0, 1], p=[0.25, 0.75])
        elif prop_type == "Townhouse":
            sec = np.random.choice([0, 1], p=[0.45, 0.55])
        else:
            sec = np.random.choice([0, 1], p=[0.65, 0.35])
        security_estate_col.append(sec)

        # Pool — rare in apartments, common in houses/clusters
        if prop_type == "Apartment":
            pool = 0
        elif prop_type == "House" and s["area"] == "Northern Suburbs":
            pool = np.random.choice([0, 1], p=[0.35, 0.65])
        elif prop_type in ["House", "Cluster"]:
            pool = np.random.choice([0, 1], p=[0.55, 0.45])
        else:
            pool = np.random.choice([0, 1], p=[0.80, 0.20])
        pool_col.append(pool)

        # Garden
        if prop_type == "Apartment":
            garden = 0
        elif prop_type in ["House", "Cluster"]:
            garden = np.random.choice([0, 1], p=[0.20, 0.80])
        else:
            garden = np.random.choice([0, 1], p=[0.55, 0.45])
        garden_col.append(garden)

        # ---------------------------------------------------------------
        # Price model
        # Base: suburb median * property type multiplier
        # Adjustments: sqm, bedrooms, age, security, pool, garden, parking
        # Noise: log-normal to reflect real asking price distributions
        # ---------------------------------------------------------------
        base = s["base_price"] * PROPERTY_TYPE_MULTIPLIER[prop_type]

        # Size premium: R5,500 per sqm above/below suburb base sqm
        size_adj = (sqm - base_sqm) * 5_500

        # Bedroom premium
        bed_adj = (beds - 3) * 80_000

        # Age discount: ~0.8% per year, capped at 20%
        age_discount = min(0.20, age * 0.008)

        # Feature premiums
        security_adj = 180_000 if sec else 0
        pool_adj = 120_000 if pool else 0
        garden_adj = 60_000 if garden else 0
        parking_adj = (parking - 1) * 55_000

        price_raw = (base + size_adj + bed_adj + security_adj +
                     pool_adj + garden_adj + parking_adj) * (1 - age_discount)

        # Log-normal noise to simulate market variation (~12% std)
        noise = np.random.lognormal(mean=0, sigma=0.12)
        price = max(350_000, round(price_raw * noise, -3))
        price_col.append(price)
        area_col.append(s["area"])

    df = pd.DataFrame({
        "suburb":           suburb_col,
        "area":             area_col,
        "property_type":    prop_type_col,
        "bedrooms":         bedrooms_col,
        "bathrooms":        bathrooms_col,
        "parking":          parking_col,
        "floor_area_sqm":   sqm_col,
        "erf_size_sqm":     erf_size_col,
        "property_age_yrs": age_col,
        "security_estate":  security_estate_col,
        "pool":             pool_col,
        "garden":           garden_col,
        "price_zar":        price_col,
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out = "data/gauteng_property_listings.csv"
    df.to_csv(out, index=False)
    print(f"Dataset saved: {out}")
    print(f"Shape: {df.shape}")
    print(f"\nPrice summary (ZAR):")
    print(df["price_zar"].describe().apply(lambda x: f"R{x:,.0f}"))
    print(f"\nSuburb distribution:")
    print(df["suburb"].value_counts())
