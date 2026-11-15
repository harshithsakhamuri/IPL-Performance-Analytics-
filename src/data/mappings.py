"""Static mappings used by the cleaning pipeline.

Everything here is plain data so it can be reviewed, tested and extended when
newer seasons (e.g. Cricsheet 2023+) are appended.
"""
from __future__ import annotations

# --------------------------------------------------------------------------
# Teams / franchises
# --------------------------------------------------------------------------
# Raw display name -> franchise_id. Renamed teams share an id.
TEAM_TO_FRANCHISE: dict[str, str] = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Kolkata Knight Riders": "KKR",
    "Royal Challengers Bangalore": "RCB",
    "Royal Challengers Bengaluru": "RCB",  # 2024+ name
    "Rajasthan Royals": "RR",
    "Delhi Daredevils": "DC",
    "Delhi Capitals": "DC",
    "Kings XI Punjab": "PBKS",
    "Punjab Kings": "PBKS",
    "Sunrisers Hyderabad": "SRH",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    # Defunct
    "Deccan Chargers": "DCG",
    "Kochi Tuskers Kerala": "KTK",
    "Pune Warriors": "PWI",
    "Gujarat Lions": "GL",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
}

# franchise_id -> current / canonical franchise name
FRANCHISE_NAME: dict[str, str] = {
    "CSK": "Chennai Super Kings",
    "MI": "Mumbai Indians",
    "KKR": "Kolkata Knight Riders",
    "RCB": "Royal Challengers Bangalore",
    "RR": "Rajasthan Royals",
    "DC": "Delhi Capitals",
    "PBKS": "Punjab Kings",
    "SRH": "Sunrisers Hyderabad",
    "GT": "Gujarat Titans",
    "LSG": "Lucknow Super Giants",
    "DCG": "Deccan Chargers",
    "KTK": "Kochi Tuskers Kerala",
    "PWI": "Pune Warriors",
    "GL": "Gujarat Lions",
    "RPS": "Rising Pune Supergiant",
}

DEFUNCT_FRANCHISES: frozenset[str] = frozenset({"DCG", "KTK", "PWI", "GL", "RPS"})

# Home grounds (canonical venue names) used for a "home" flag in models.
# A franchise can have several over its history.
FRANCHISE_HOME_VENUES: dict[str, tuple[str, ...]] = {
    "CSK": ("MA Chidambaram Stadium",),
    "MI": ("Wankhede Stadium",),
    "KKR": ("Eden Gardens",),
    "RCB": ("M Chinnaswamy Stadium",),
    "RR": ("Sawai Mansingh Stadium",),
    "DC": ("Arun Jaitley Stadium",),
    "PBKS": ("Punjab Cricket Association IS Bindra Stadium",
             "Himachal Pradesh Cricket Association Stadium"),
    "SRH": ("Rajiv Gandhi International Stadium",),
    "DCG": ("Rajiv Gandhi International Stadium",
            "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium"),
    "KTK": ("Nehru Stadium",),
    "PWI": ("Maharashtra Cricket Association Stadium",),
    "GL": ("Saurashtra Cricket Association Stadium", "Green Park"),
    "RPS": ("Maharashtra Cricket Association Stadium",),
    "GT": ("Narendra Modi Stadium, Ahmedabad",),
    "LSG": ("BRSABV Ekana Cricket Stadium",),
}

# --------------------------------------------------------------------------
# Venues
# --------------------------------------------------------------------------
# Raw venue name -> canonical ground name. Every raw name in the data must
# appear here (identity entries included) so unmapped names are detectable.
VENUE_MAP: dict[str, str] = {
    # Delhi
    "Arun Jaitley Stadium": "Arun Jaitley Stadium",
    "Arun Jaitley Stadium, Delhi": "Arun Jaitley Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    # Mumbai
    "Wankhede Stadium": "Wankhede Stadium",
    "Wankhede Stadium, Mumbai": "Wankhede Stadium",
    "Brabourne Stadium": "Brabourne Stadium",
    "Brabourne Stadium, Mumbai": "Brabourne Stadium",
    "Dr DY Patil Sports Academy": "Dr DY Patil Sports Academy",
    "Dr DY Patil Sports Academy, Mumbai": "Dr DY Patil Sports Academy",
    # Bengaluru
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    # Chennai
    "MA Chidambaram Stadium": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
    "MA Chidambaram Stadium, Chepauk, Chennai": "MA Chidambaram Stadium",
    # Kolkata
    "Eden Gardens": "Eden Gardens",
    "Eden Gardens, Kolkata": "Eden Gardens",
    # Mohali
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    "Punjab Cricket Association Stadium, Mohali": "Punjab Cricket Association IS Bindra Stadium",
    # Hyderabad
    "Rajiv Gandhi International Stadium": "Rajiv Gandhi International Stadium",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium",
    # Pune (Subrata Roy Sahara Stadium is the former name of the MCA ground at Gahunje)
    "Maharashtra Cricket Association Stadium": "Maharashtra Cricket Association Stadium",
    "Maharashtra Cricket Association Stadium, Pune": "Maharashtra Cricket Association Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    # Ahmedabad (Motera was rebuilt and renamed)
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium, Ahmedabad",
    "Narendra Modi Stadium, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    # UAE
    "Sheikh Zayed Stadium": "Zayed Cricket Stadium, Abu Dhabi",
    "Zayed Cricket Stadium, Abu Dhabi": "Zayed Cricket Stadium, Abu Dhabi",
    "Dubai International Cricket Stadium": "Dubai International Cricket Stadium",
    "Sharjah Cricket Stadium": "Sharjah Cricket Stadium",
    # Other Indian grounds
    "Barabati Stadium": "Barabati Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium",
    "Green Park": "Green Park",
    "Himachal Pradesh Cricket Association Stadium": "Himachal Pradesh Cricket Association Stadium",
    "Holkar Cricket Stadium": "Holkar Cricket Stadium",
    "JSCA International Stadium Complex": "JSCA International Stadium Complex",
    "Nehru Stadium": "Nehru Stadium",
    "Saurashtra Cricket Association Stadium": "Saurashtra Cricket Association Stadium",
    "Sawai Mansingh Stadium": "Sawai Mansingh Stadium",
    "Shaheed Veer Narayan Singh International Stadium": "Shaheed Veer Narayan Singh International Stadium",
    "Vidarbha Cricket Association Stadium, Jamtha": "Vidarbha Cricket Association Stadium, Jamtha",
    # South Africa 2009
    "Buffalo Park": "Buffalo Park",
    "De Beers Diamond Oval": "De Beers Diamond Oval",
    "Kingsmead": "Kingsmead",
    "New Wanderers Stadium": "New Wanderers Stadium",
    "Newlands": "Newlands",
    "OUTsurance Oval": "OUTsurance Oval",
    "St George's Park": "St George's Park",
    "SuperSport Park": "SuperSport Park",
}

# Canonical venue -> canonical city (overrides the raw City column).
VENUE_CITY: dict[str, str] = {
    "Arun Jaitley Stadium": "Delhi",
    "Wankhede Stadium": "Mumbai",
    "Brabourne Stadium": "Mumbai",
    "Dr DY Patil Sports Academy": "Mumbai",
    "M Chinnaswamy Stadium": "Bengaluru",
    "MA Chidambaram Stadium": "Chennai",
    "Eden Gardens": "Kolkata",
    "Punjab Cricket Association IS Bindra Stadium": "Chandigarh",
    "Rajiv Gandhi International Stadium": "Hyderabad",
    "Maharashtra Cricket Association Stadium": "Pune",
    "Narendra Modi Stadium, Ahmedabad": "Ahmedabad",
    "Zayed Cricket Stadium, Abu Dhabi": "Abu Dhabi",
    "Dubai International Cricket Stadium": "Dubai",
    "Sharjah Cricket Stadium": "Sharjah",
    "Barabati Stadium": "Cuttack",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": "Visakhapatnam",
    "Green Park": "Kanpur",
    "Himachal Pradesh Cricket Association Stadium": "Dharamsala",
    "Holkar Cricket Stadium": "Indore",
    "JSCA International Stadium Complex": "Ranchi",
    "Nehru Stadium": "Kochi",
    "Saurashtra Cricket Association Stadium": "Rajkot",
    "Sawai Mansingh Stadium": "Jaipur",
    "Shaheed Veer Narayan Singh International Stadium": "Raipur",
    "Vidarbha Cricket Association Stadium, Jamtha": "Nagpur",
    "Buffalo Park": "East London",
    "De Beers Diamond Oval": "Kimberley",
    "Kingsmead": "Durban",
    "New Wanderers Stadium": "Johannesburg",
    "Newlands": "Cape Town",
    "OUTsurance Oval": "Bloemfontein",
    "St George's Park": "Port Elizabeth",
    "SuperSport Park": "Centurion",
}

# Raw city spellings -> canonical (used only for venues missing from VENUE_CITY).
CITY_MAP: dict[str, str] = {
    "Bangalore": "Bengaluru",
    "Navi Mumbai": "Mumbai",
}

# --------------------------------------------------------------------------
# Match / ball semantics
# --------------------------------------------------------------------------
PLAYOFF_LABELS: frozenset[str] = frozenset({
    "Qualifier", "Qualifier 1", "Qualifier 2", "Eliminator", "Elimination Final",
    "Semi Final", "3rd Place Play-Off", "Final",
})

SEASON_MAP: dict[str, int] = {"2007/08": 2008, "2009/10": 2010, "2020/21": 2020}

NON_LEGAL_EXTRAS: frozenset[str] = frozenset({"wides", "noballs"})
NOBALL_PENALTY = 1  # runs; any further extras on a no-ball are byes / leg-byes
NON_BOWLER_DISMISSALS: frozenset[str] = frozenset(
    {"run out", "retired hurt", "retired out", "obstructing the field"}
)
# Dismissals that do not end an innings for batting-average purposes
NOT_OUT_DISMISSALS: frozenset[str] = frozenset({"retired hurt"})

PHASES: tuple[tuple[str, int, int], ...] = (
    ("Powerplay", 0, 5),
    ("Middle", 6, 14),
    ("Death", 15, 19),
)
