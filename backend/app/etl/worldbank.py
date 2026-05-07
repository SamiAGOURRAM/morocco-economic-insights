"""
World Bank API client for Moroccan economic indicators.

Fetches time-series data for a curated set of ~50 indicators across 6 themes:
GDP, Inflation, Employment, Trade, Demographics, Fiscal.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.worldbank.org/v2"

# Country code for Morocco
COUNTRY_CODE = "MAR"

# Curated indicator catalog: (indicator_code, name_en, theme, unit, description)
INDICATOR_CATALOG: list[dict[str, str]] = [
    # ── GDP & National Accounts ──────────────────────────────────────────────
    {
        "code": "NY.GDP.MKTP.CD",
        "name_en": "GDP (Current US$)",
        "name_fr": "PIB (USD courants)",
        "theme": "gdp",
        "unit": "USD",
        "description": "Gross Domestic Product at market prices in current US dollars.",
    },
    {
        "code": "NY.GDP.MKTP.KD.ZG",
        "name_en": "GDP Growth (Annual %)",
        "name_fr": "Croissance du PIB (%)",
        "theme": "gdp",
        "unit": "%",
        "description": "Annual percentage growth rate of GDP at market prices.",
    },
    {
        "code": "NY.GDP.PCAP.CD",
        "name_en": "GDP per Capita (Current US$)",
        "name_fr": "PIB par habitant (USD courants)",
        "theme": "gdp",
        "unit": "USD",
        "description": "GDP per capita is gross domestic product divided by mid-year population.",
    },
    {
        "code": "NY.GDP.PCAP.KD.ZG",
        "name_en": "GDP per Capita Growth (Annual %)",
        "name_fr": "Croissance du PIB/habitant (%)",
        "theme": "gdp",
        "unit": "%",
        "description": "Annual percentage growth rate of GDP per capita.",
    },
    {
        "code": "NY.GDP.MKTP.PP.CD",
        "name_en": "GDP, PPP (Current International $)",
        "name_fr": "PIB, PPA (USD internationaux)",
        "theme": "gdp",
        "unit": "Intl$",
        "description": "GDP measured in purchasing power parity terms in current international dollars.",
    },
    {
        "code": "NE.CON.TOTL.ZS",
        "name_en": "Final Consumption Expenditure (% of GDP)",
        "name_fr": "Dépenses de consommation finale (% du PIB)",
        "theme": "gdp",
        "unit": "%",
        "description": "Final consumption expenditure as percentage of GDP.",
    },
    {
        "code": "NE.GDI.TOTL.ZS",
        "name_en": "Gross Capital Formation (% of GDP)",
        "name_fr": "Formation brute de capital (% du PIB)",
        "theme": "gdp",
        "unit": "%",
        "description": "Gross capital formation as percentage of GDP.",
    },
    {
        "code": "NE.EXP.GNFS.ZS",
        "name_en": "Exports of Goods & Services (% of GDP)",
        "name_fr": "Exportations (% du PIB)",
        "theme": "gdp",
        "unit": "%",
        "description": "Exports of goods and services as percentage of GDP.",
    },
    {
        "code": "NE.IMP.GNFS.ZS",
        "name_en": "Imports of Goods & Services (% of GDP)",
        "name_fr": "Importations (% du PIB)",
        "theme": "gdp",
        "unit": "%",
        "description": "Imports of goods and services as percentage of GDP.",
    },
    # ── Inflation ─────────────────────────────────────────────────────────────
    {
        "code": "FP.CPI.TOTL.ZG",
        "name_en": "Inflation, Consumer Prices (Annual %)",
        "name_fr": "Inflation, prix à la consommation (%)",
        "theme": "inflation",
        "unit": "%",
        "description": "Inflation as measured by the annual growth rate of the consumer price index.",
    },
    {
        "code": "FP.CPI.TOTL",
        "name_en": "Consumer Price Index (2010 = 100)",
        "name_fr": "Indice des prix à la consommation (2010=100)",
        "theme": "inflation",
        "unit": "index",
        "description": "Consumer price index with base year 2010.",
    },
    {
        "code": "NY.GDP.DEFL.ZS",
        "name_en": "GDP Deflator (Annual %) ",
        "name_fr": "Deflateur du PIB (%)",
        "theme": "inflation",
        "unit": "%",
        "description": "Annual growth rate of the GDP implicit deflator.",
    },
    {
        "code": "SL.UEM.TOTL.ZS",
        "name_en": "Unemployment Rate (% of Labour Force)",
        "name_fr": "Taux de chômage (%)",
        "theme": "inflation",
        "unit": "%",
        "description": "Share of unemployed persons in the total labour force.",
    },
    # ── Employment & Labour ───────────────────────────────────────────────────
    {
        "code": "SL.UEM.TOTL.ZS",
        "name_en": "Unemployment Rate (% of Labour Force)",
        "name_fr": "Taux de chômage (% de la population active)",
        "theme": "employment",
        "unit": "%",
        "description": "Unemployment as share of the labour force.",
    },
    {
        "code": "SL.TLF.TOTL.IN",
        "name_en": "Labour Force (Total)",
        "name_fr": "Population active (total)",
        "theme": "employment",
        "unit": "persons",
        "description": "Total labour force count.",
    },
    {
        "code": "SL.EMP.TOTL.SP.ZS",
        "name_en": "Employment to Population Ratio (% ages 15+)",
        "name_fr": "Taux d'emploi (% 15+ ans)",
        "theme": "employment",
        "unit": "%",
        "description": "Employment as percentage of population aged 15+.",
    },
    {
        "code": "SL.TLF.CACT.ZS",
        "name_en": "Labour Force Participation Rate (% ages 15+)",
        "name_fr": "Taux d'activité (% 15+ ans)",
        "theme": "employment",
        "unit": "%",
        "description": "Labour force participation rate for ages 15+.",
    },
    {
        "code": "SL.UEM.YG.ZS",
        "name_en": "Youth Unemployment Rate (% of youth labour force)",
        "name_fr": "Taux de chômage des jeunes (%)",
        "theme": "employment",
        "unit": "%",
        "description": "Youth unemployment as percentage of youth labour force (ages 15-24).",
    },
    {
        "code": "SL.EMP.WORK.ZS",
        "name_en": "Wage and Salaried Workers (% of employment)",
        "name_fr": "Salariés (% de l'emploi)",
        "theme": "employment",
        "unit": "%",
        "description": "Share of wage and salaried workers in total employment.",
    },
    {
        "code": "SL.TLF.TOTL.IN",
        "name_en": "Labour Force (Total)",
        "name_fr": "Population active totale",
        "theme": "employment",
        "unit": "persons",
        "description": "Total labour force in persons.",
    },
    # ── Trade ─────────────────────────────────────────────────────────────────
    {
        "code": "NE.EXP.GNFS.CD",
        "name_en": "Exports of Goods & Services (Current US$)",
        "name_fr": "Exportations (USD courants)",
        "theme": "trade",
        "unit": "USD",
        "description": "Exports of goods and services in current US dollars.",
    },
    {
        "code": "NE.IMP.GNFS.CD",
        "name_en": "Imports of Goods & Services (Current US$)",
        "name_fr": "Importations (USD courants)",
        "theme": "trade",
        "unit": "USD",
        "description": "Imports of goods and services in current US dollars.",
    },
    {
        "code": "BN.CAB.XOKA.CD",
        "name_en": "Current Account Balance (BoP, Current US$)",
        "name_fr": "Solde du compte courant (USD courants)",
        "theme": "trade",
        "unit": "USD",
        "description": "Current account balance in balance of payments basis.",
    },
    {
        "code": "BN.CAB.XOKA.GD.ZS",
        "name_en": "Current Account Balance (% of GDP)",
        "name_fr": "Solde courant (% du PIB)",
        "theme": "trade",
        "unit": "%",
        "description": "Current account balance as percentage of GDP.",
    },
    {
        "code": "TG.VAL.TOTL.GD.ZS",
        "name_en": "Merchandise Trade (% of GDP)",
        "name_fr": "Commerce de marchandises (% du PIB)",
        "theme": "trade",
        "unit": "%",
        "description": "Total merchandise trade as percentage of GDP.",
    },
    {
        "code": "BX.KLT.DINV.CD.WD",
        "name_en": "Net Foreign Direct Investment, Inflows (Current US$)",
        "name_fr": "IDE entrants nets (USD courants)",
        "theme": "trade",
        "unit": "USD",
        "description": "Foreign direct investment, net inflows in current US dollars (BoP basis).",
    },
    {
        "code": "BX.KLT.DINV.WD.GD.ZS",
        "name_en": "FDI Net Inflows (% of GDP)",
        "name_fr": "IDE entrants (% du PIB)",
        "theme": "trade",
        "unit": "%",
        "description": "Foreign direct investment, net inflows, as percentage of GDP.",
    },
    # ── Demographics ───────────────────────────────────────────────────────────
    {
        "code": "SP.POP.TOTL",
        "name_en": "Population (Total)",
        "name_fr": "Population (total)",
        "theme": "demographics",
        "unit": "persons",
        "description": "Total population count.",
    },
    {
        "code": "SP.POP.GROW",
        "name_en": "Population Growth (Annual %)",
        "name_fr": "Croissance démographique (%)",
        "theme": "demographics",
        "unit": "%",
        "description": "Population growth rate on a yearly basis.",
    },
    {
        "code": "SP.URB.TOTL.IN.ZS",
        "name_en": "Urban Population (% of Total)",
        "name_fr": "Population urbaine (% du total)",
        "theme": "demographics",
        "unit": "%",
        "description": "Urban population as percentage of total population.",
    },
    {
        "code": "SP.DYN.CDRT.IN",
        "name_en": "Death Rate, crude (per 1,000 people)",
        "name_fr": "Taux de mortalité (par 1 000)",
        "theme": "demographics",
        "unit": "per_1000",
        "description": "Crude death rate per 1,000 people.",
    },
    {
        "code": "SP.DYN.CBRT.IN",
        "name_en": "Birth Rate, crude (per 1,000 people)",
        "name_fr": "Taux de natalité (par 1 000)",
        "theme": "demographics",
        "unit": "per_1000",
        "description": "Crude birth rate per 1,000 people.",
    },
    {
        "code": "SP.POP.65UP.TO.ZS",
        "name_en": "Population Ages 65+ (% of Total)",
        "name_fr": "Population 65+ ans (%)",
        "theme": "demographics",
        "unit": "%",
        "description": "Population 65 years and older as percentage of total.",
    },
    {
        "code": "SP.POP.0014.TO.ZS",
        "name_en": "Population Ages 0-14 (% of Total)",
        "name_fr": "Population 0-14 ans (%)",
        "theme": "demographics",
        "unit": "%",
        "description": "Population between 0 and 14 years as percentage of total.",
    },
    {
        "code": "EN.POP.DNST",
        "name_en": "Population Density (people per sq. km)",
        "name_fr": "Densité de population (hab./km²)",
        "theme": "demographics",
        "unit": "per_km2",
        "description": "Population per square kilometer of land area.",
    },
    # ── Fiscal & Government ────────────────────────────────────────────────────
    {
        "code": "GC.REV.XGRT.GD.ZS",
        "name_en": "Government Revenue, etc. (% of GDP)",
        "name_fr": "Recettes publiques (% du PIB)",
        "theme": "fiscal",
        "unit": "%",
        "description": "Revenue (excluding grants) as percentage of GDP.",
    },
    {
        "code": "GC.XPN.TOTL.GD.ZS",
        "name_en": "Government Expenditure (% of GDP)",
        "name_fr": "Dépenses publiques (% du PIB)",
        "theme": "fiscal",
        "unit": "%",
        "description": "Government total expenditure as percentage of GDP.",
    },
    {
        "code": "GC.DOD.TOTL.GD.ZS",
        "name_en": "Central Government Debt (% of GDP)",
        "name_fr": "Dette publique (% du PIB)",
        "theme": "fiscal",
        "unit": "%",
        "description": "Central government debt as percentage of GDP.",
    },
    {
        "code": "GC.BAL.CASH.GD.ZS",
        "name_en": "Cash Surplus/Deficit (% of GDP)",
        "name_fr": "Solde budgétaire (% du PIB)",
        "theme": "fiscal",
        "unit": "%",
        "description": "Cash surplus or deficit as percentage of GDP.",
    },
    {
        "code": "GC.TAX.TOTL.GD.ZS",
        "name_en": "Tax Revenue (% of GDP)",
        "name_fr": "Recettes fiscales (% du PIB)",
        "theme": "fiscal",
        "unit": "%",
        "description": "Tax revenue as percentage of GDP.",
    },
    # ── Human Development ─────────────────────────────────────────────────────
    {
        "code": "SP.DYN.AMRT.MA",
        "name_en": "Adult Mortality Rate (per 1,000 adults)",
        "name_fr": "Taux de mortalité adulte (par 1 000)",
        "theme": "demographics",
        "unit": "per_1000",
        "description": "Adult mortality rate per 1,000 adults (probability of dying 15-60).",
    },
    {
        "code": "SH.DYN.MORT",
        "name_en": "Mortality Rate, under-5 (per 1,000 live births)",
        "name_fr": "Mortalité infantile (par 1 000)",
        "theme": "demographics",
        "unit": "per_1000",
        "description": "Under-5 mortality rate per 1,000 live births.",
    },
    {
        "code": "SH.XPD.CHEX.PP.CD",
        "name_en": "Current Health Expenditure (per capita, PPP)",
        "name_fr": "Dépenses de santé par habitant (PPA)",
        "theme": "demographics",
        "unit": "Intl$",
        "description": "Current health expenditure per capita in PPP.",
    },
    {
        "code": "SE.XPD.TOTL.GD.ZS",
        "name_en": "Government Expenditure on Education (% of GDP)",
        "name_fr": "Dépenses d'éducation (% du PIB)",
        "theme": "demographics",
        "unit": "%",
        "description": "Public spending on education as percentage of GDP.",
    },
    # ── Poverty ────────────────────────────────────────────────────────────────
    {
        "code": "SI.POV.DDAY",
        "name_en": "Poverty Headcount Ratio at $2.15 a Day (PPP)",
        "name_fr": "Pauvreté à 2,15$/jour (PPA)",
        "theme": "demographics",
        "unit": "%",
        "description": "Poverty headcount ratio at $2.15 per day (2017 PPP).",
    },
    {
        "code": "SI.POV.GINI",
        "name_en": "Gini Index",
        "name_fr": "Indice de Gini",
        "theme": "demographics",
        "unit": "index",
        "description": "Measure of income inequality (0 = perfect equality, 100 = perfect inequality).",
    },
]


def fetch_indicator(code: str, start_year: int = 2000, end_year: int = 2024) -> pd.DataFrame:
    """Fetch a single indicator time series for Morocco from the World Bank API."""
    url = f"{BASE_URL}/country/{COUNTRY_CODE}/indicator/{code}"
    params = {
        "format": "json",
        "per_page": 500,
        "date": f"{start_year}:{end_year}",
    }
    resp = requests.get(url, params=params, timeout=90)
    resp.raise_for_status()
    data = resp.json()

    # WB API returns [pagination, observations]
    if not isinstance(data, list) or len(data) < 2:
        logger.warning("No data for indicator %s", code)
        return pd.DataFrame(columns=["indicator_code", "year", "value"])

    observations = data[1]
    if not observations:
        return pd.DataFrame(columns=["indicator_code", "year", "value"])

    rows = []
    for obs in observations:
        year = int(obs.get("date", 0))
        val = obs.get("value")
        # Skip NaN / None values
        if val is None:
            continue
        rows.append({"indicator_code": code, "year": year, "value": float(val)})

    df = pd.DataFrame(rows)
    logger.debug("Fetched %d rows for %s", len(df), code)
    return df


def fetch_all_indicators() -> pd.DataFrame:
    """Fetch all catalogued indicators and concatenate into a single DataFrame."""
    all_rows = []
    for entry in INDICATOR_CATALOG:
        code = entry["code"]
        try:
            df = fetch_indicator(code)
            if not df.empty:
                all_rows.append(df)
        except Exception as exc:
            logger.error("Failed to fetch %s: %s", code, exc)

    if not all_rows:
        return pd.DataFrame(columns=["indicator_code", "year", "value"])

    result = pd.concat(all_rows, ignore_index=True)
    logger.info("Total observations fetched: %d", len(result))
    return result


def fetch_indicator_metadata(code: str) -> dict[str, Any]:
    """Fetch indicator metadata (description, source, methodology URL) from WB API."""
    url = f"{BASE_URL}/indicator/{code}"
    params = {"format": "json"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if not isinstance(data, list) or len(data) < 2 or not data[1]:
        return {}

    meta = data[1][0]
    return {
        "indicator_code": code,
        "name_en": meta.get("name"),
        "source": meta.get("source", {}).get("value") if isinstance(meta.get("source"), dict) else str(meta.get("source", "")),
        "topic": meta.get("topic"),
        "general_comments": meta.get("generalcomments"),
        "methodology": meta.get("methodology"),
        "notes": meta.get("notes"),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = fetch_all_indicators()
    print(df.head(10))
    print(f"\nTotal rows: {len(df)}")
