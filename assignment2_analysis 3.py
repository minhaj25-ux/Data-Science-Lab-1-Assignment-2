"""Assignment 2: Statistics and Trends"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


CO2_FILE = "co2_pc_ar5.xls"
GDP_FILE = "gdp_pc_kd.xls"
RENEWABLE_FILE = "renewable_share.xls"

COUNTRY_ORDER = ["USA", "DEU", "CHN", "IND", "ETH", "UGA"]

COUNTRY_NAME = {
    "USA": "United States",
    "DEU": "Germany",
    "CHN": "China",
    "IND": "India",
    "ETH": "Ethiopia",
    "UGA": "Uganda"
}

INCOME_GROUP = {
    "USA": "High income",
    "DEU": "High income",
    "CHN": "Middle income",
    "IND": "Middle income",
    "ETH": "Low income",
    "UGA": "Low income"
}

INDICATOR_LABEL = {
    "gdp_pc": "GDP per capita",
    "renewable_share": "Renewable energy share"
}


def read_worldbank_data(filename):
    """Read one World Bank Excel file and return two cleaned DataFrames.

    Parameters
    ----------
    filename : str
        Name of the World Bank Excel file.

    Returns
    -------
    years_as_columns : pandas.DataFrame
        Cleaned DataFrame with countries as rows and years as columns.
    countries_as_columns : pandas.DataFrame
        Transposed DataFrame with years as rows and countries as columns.
    """

    raw = pd.read_excel(filename, sheet_name="Data", header=None)

    header_row = None
    for i in range(len(raw)):
        row_list = raw.iloc[i].astype(str).tolist()
        if "Country Name" in row_list and "Country Code" in row_list:
            header_row = i
            break

    if header_row is None:
        raise ValueError("Could not find the correct World Bank header row.")

    years_as_columns = pd.read_excel(filename, sheet_name="Data", header=header_row)

    new_columns = []
    for column in years_as_columns.columns:
        text = str(column)
        if text.isdigit():
            new_columns.append(int(text))
        elif isinstance(column, (int, float)) and pd.notna(column):
            if float(column).is_integer():
                new_columns.append(int(column))
            else:
                new_columns.append(column)
        else:
            new_columns.append(column)

    years_as_columns.columns = new_columns

    year_columns = []
    for column in years_as_columns.columns:
        if isinstance(column, int):
            year_columns.append(column)

    for year in year_columns:
        years_as_columns[year] = pd.to_numeric(years_as_columns[year], errors="coerce")

    countries_as_columns = years_as_columns.set_index("Country Name")[year_columns].transpose()
    countries_as_columns.index.name = "Year"

    return years_as_columns, countries_as_columns


def make_long_data(filename, value_name):
    """Convert one cleaned World Bank file into long format."""

    years_as_columns, countries_as_columns = read_worldbank_data(filename)

    year_columns = []
    for column in years_as_columns.columns:
        if isinstance(column, int):
            year_columns.append(column)

    long_data = years_as_columns.melt(
        id_vars=["Country Name", "Country Code", "Indicator Name", "Indicator Code"],
        value_vars=year_columns,
        var_name="Year",
        value_name=value_name
    )

    long_data["Year"] = pd.to_numeric(long_data["Year"], errors="coerce")
    long_data = long_data[["Country Name", "Country Code", "Year", value_name]]

    return long_data, countries_as_columns


def build_panel():
    """Read the three indicator files and merge them into one table."""

    co2_long, co2_by_country = make_long_data(CO2_FILE, "co2_pc")
    gdp_long, gdp_by_country = make_long_data(GDP_FILE, "gdp_pc")
    renewable_long, renewable_by_country = make_long_data(RENEWABLE_FILE, "renewable_share")

    panel = pd.merge(
        co2_long,
        gdp_long,
        on=["Country Name", "Country Code", "Year"],
        how="left"
    )

    panel = pd.merge(
        panel,
        renewable_long,
        on=["Country Name", "Country Code", "Year"],
        how="left"
    )

    panel = panel[panel["Country Code"].isin(COUNTRY_ORDER)].copy()
    panel["Country"] = panel["Country Code"].map(COUNTRY_NAME)
    panel["Income"] = panel["Country Code"].map(INCOME_GROUP)
    panel = panel.sort_values(["Country Code", "Year"])

    return panel, co2_by_country, gdp_by_country, renewable_by_country


def describe_panel(panel):


    describe_table = panel[["co2_pc", "gdp_pc", "renewable_share"]].describe().transpose()
    describe_table.index = [
        "CO2 emissions per capita",
        "GDP per capita",
        "Renewable energy share"
    ]
    return describe_table


def latest_available_values(panel):
    """Find the latest available value for each country and indicator."""

    rows = []

    for code in COUNTRY_ORDER:
        one_country = panel[panel["Country Code"] == code].sort_values("Year")

        co2_data = one_country[["Year", "co2_pc"]].dropna()
        gdp_data = one_country[["Year", "gdp_pc"]].dropna()
        renewable_data = one_country[["Year", "renewable_share"]].dropna()

        row = {
            "Country Code": code,
            "Country": COUNTRY_NAME[code],
            "Income": INCOME_GROUP[code],
            "CO2 latest year": np.nan,
            "CO2 per capita": np.nan,
            "GDP latest year": np.nan,
            "GDP per capita": np.nan,
            "Renewable latest year": np.nan,
            "Renewable share": np.nan
        }

        if len(co2_data) > 0:
            row["CO2 latest year"] = int(co2_data["Year"].iloc[-1])
            row["CO2 per capita"] = float(co2_data["co2_pc"].iloc[-1])

        if len(gdp_data) > 0:
            row["GDP latest year"] = int(gdp_data["Year"].iloc[-1])
            row["GDP per capita"] = float(gdp_data["gdp_pc"].iloc[-1])

        if len(renewable_data) > 0:
            row["Renewable latest year"] = int(renewable_data["Year"].iloc[-1])
            row["Renewable share"] = float(renewable_data["renewable_share"].iloc[-1])

        rows.append(row)

    return pd.DataFrame(rows)


def safe_corr(x, y):
    """Calculate a correlation safely."""

    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)

    if len(x) < 2:
        return np.nan
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


def average_rate_of_change(series):
    """Calculate the average yearly change using first differences."""

    series = np.array(series, dtype=float)
    differences = np.diff(series)

    if len(differences) == 0:
        return np.nan

    return float(np.mean(differences))


def bootstrap_corr(x, y, reps=2000):
    """Bootstrap the correlation and return point estimate and 95% interval."""

    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    values = []

    for i in range(reps):
        index = np.random.choice(len(x), len(x), replace=True)
        boot_corr = safe_corr(x[index], y[index])
        if not np.isnan(boot_corr):
            values.append(boot_corr)

    values = np.array(values)
    point = safe_corr(x, y)
    low = float(np.quantile(values, 0.025))
    high = float(np.quantile(values, 0.975))

    return point, low, high


def bootstrap_mean_change(series, reps=2000):
    """Bootstrap the mean yearly change and return a 95% interval."""

    series = np.array(series, dtype=float)
    differences = np.diff(series)

    if len(differences) == 0:
        return np.nan, np.nan, np.nan

    values = []
    for i in range(reps):
        sample = np.random.choice(differences, len(differences), replace=True)
        values.append(np.mean(sample))

    values = np.array(values)
    point = float(np.mean(differences))
    low = float(np.quantile(values, 0.025))
    high = float(np.quantile(values, 0.975))

    return point, low, high


def bootstrap_corr_shift(early_x, early_y, recent_x, recent_y, reps=2000):
    """Bootstrap the change in correlation from early years to recent years."""

    early_x = np.array(early_x, dtype=float)
    early_y = np.array(early_y, dtype=float)
    recent_x = np.array(recent_x, dtype=float)
    recent_y = np.array(recent_y, dtype=float)

    values = []
    for i in range(reps):
        early_index = np.random.choice(len(early_x), len(early_x), replace=True)
        recent_index = np.random.choice(len(recent_x), len(recent_x), replace=True)

        early_corr = safe_corr(early_x[early_index], early_y[early_index])
        recent_corr = safe_corr(recent_x[recent_index], recent_y[recent_index])

        if not np.isnan(early_corr) and not np.isnan(recent_corr):
            values.append(recent_corr - early_corr)

    values = np.array(values)
    point = safe_corr(recent_x, recent_y) - safe_corr(early_x, early_y)
    low = float(np.quantile(values, 0.025))
    high = float(np.quantile(values, 0.975))

    return point, low, high


def get_pair_data(panel, country_code, x_column):
    """Get aligned yearly values for one country and one indicator pair."""

    pair = panel[panel["Country Code"] == country_code][["Year", x_column, "co2_pc"]].dropna()
    pair = pair.sort_values("Year").reset_index(drop=True)
    return pair


def split_windows(pair):
    """Split one pair into an early 20-year window and a recent 20-year window."""

    early = pair.head(20).copy()
    recent = pair.tail(20).copy()
    return early, recent


def build_bootstrap_tables(panel):
    """Create the main results table and the correlation shift table."""

    results_rows = []
    shift_rows = []

    for code in COUNTRY_ORDER:
        for indicator in ["gdp_pc", "renewable_share"]:
            pair = get_pair_data(panel, code, indicator)

            if len(pair) < 20:
                continue

            early, recent = split_windows(pair)

            for window_name, window_data in [["Early", early], ["Recent", recent]]:
                x = np.array(window_data[indicator], dtype=float)
                y = np.array(window_data["co2_pc"], dtype=float)

                corr, corr_low, corr_high = bootstrap_corr(x, y)
                emissions_change, emissions_low, emissions_high = bootstrap_mean_change(y)
                indicator_change, indicator_low, indicator_high = bootstrap_mean_change(x)

                results_rows.append({
                    "Country Code": code,
                    "Country": COUNTRY_NAME[code],
                    "Income": INCOME_GROUP[code],
                    "Indicator": indicator,
                    "Indicator label": INDICATOR_LABEL[indicator],
                    "Window": window_name,
                    "Start": int(window_data["Year"].iloc[0]),
                    "End": int(window_data["Year"].iloc[-1]),
                    "Correlation": corr,
                    "Corr low": corr_low,
                    "Corr high": corr_high,
                    "Emissions change": emissions_change,
                    "Emissions low": emissions_low,
                    "Emissions high": emissions_high,
                    "Indicator change": indicator_change,
                    "Indicator low": indicator_low,
                    "Indicator high": indicator_high
                })

            early_x = np.array(early[indicator], dtype=float)
            early_y = np.array(early["co2_pc"], dtype=float)
            recent_x = np.array(recent[indicator], dtype=float)
            recent_y = np.array(recent["co2_pc"], dtype=float)

            shift, shift_low, shift_high = bootstrap_corr_shift(
                early_x, early_y, recent_x, recent_y
            )

            shift_rows.append({
                "Country Code": code,
                "Country": COUNTRY_NAME[code],
                "Income": INCOME_GROUP[code],
                "Indicator": indicator,
                "Indicator label": INDICATOR_LABEL[indicator],
                "Correlation shift": shift,
                "Shift low": shift_low,
                "Shift high": shift_high
            })

    results_df = pd.DataFrame(results_rows)
    shift_df = pd.DataFrame(shift_rows)
    return results_df, shift_df


def build_summary_table(results_df, shift_df):
    """Create a small summary table for the report."""

    rows = []

    for code in COUNTRY_ORDER:
        row = {
            "Country": COUNTRY_NAME[code],
            "Income": INCOME_GROUP[code]
        }

        for indicator in ["gdp_pc", "renewable_share"]:
            one_result = results_df[
                (results_df["Country Code"] == code) &
                (results_df["Indicator"] == indicator)
            ]

            one_shift = shift_df[
                (shift_df["Country Code"] == code) &
                (shift_df["Indicator"] == indicator)
            ]

            if len(one_result) == 0 or len(one_shift) == 0:
                continue

            early = one_result[one_result["Window"] == "Early"].iloc[0]
            recent = one_result[one_result["Window"] == "Recent"].iloc[0]
            shift = one_shift.iloc[0]

            if indicator == "gdp_pc":
                row["GDP early r"] = early["Correlation"]
                row["GDP recent r"] = recent["Correlation"]
                row["GDP shift"] = shift["Correlation shift"]
            else:
                row["Renewables early r"] = early["Correlation"]
                row["Renewables recent r"] = recent["Correlation"]
                row["Renewables shift"] = shift["Correlation shift"]

        recent_gdp = results_df[
            (results_df["Country Code"] == code) &
            (results_df["Indicator"] == "gdp_pc") &
            (results_df["Window"] == "Recent")
        ]

        if len(recent_gdp) > 0:
            recent_gdp = recent_gdp.iloc[0]
            row["Recent emissions change"] = recent_gdp["Emissions change"]
            row["Recent emissions window"] = str(int(recent_gdp["Start"])) + "-" + str(int(recent_gdp["End"]))

        rows.append(row)

    return pd.DataFrame(rows)


def plot_emissions_trends(panel):
    """Line graph of CO2 emissions per person over time."""

    plt.figure(figsize=(10, 6))

    for code in COUNTRY_ORDER:
        one_country = panel[panel["Country Code"] == code].sort_values("Year")
        moving_average = one_country["co2_pc"].rolling(5, min_periods=1).mean()
        plt.plot(one_country["Year"], moving_average, label=COUNTRY_NAME[code], linewidth=2)

    plt.title("CO2 emissions per person over time (5-year moving average)")
    plt.xlabel("Year")
    plt.ylabel("CO2 emissions per capita")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figure1_emissions_trends.png", dpi=300)
    plt.close()


def plot_emissions_change(results_df):
    """Bar chart of average annual CO2 change in early and recent windows."""

    early = results_df[
        (results_df["Indicator"] == "gdp_pc") &
        (results_df["Window"] == "Early")
    ].copy()

    recent = results_df[
        (results_df["Indicator"] == "gdp_pc") &
        (results_df["Window"] == "Recent")
    ].copy()

    early = early.set_index("Country Code").loc[COUNTRY_ORDER].reset_index()
    recent = recent.set_index("Country Code").loc[COUNTRY_ORDER].reset_index()

    x = np.arange(len(COUNTRY_ORDER))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, early["Emissions change"], width, label="Early window")
    plt.bar(x + width / 2, recent["Emissions change"], width, label="Recent window")
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(x, [COUNTRY_NAME[code] for code in COUNTRY_ORDER], rotation=30)
    plt.ylabel("Average annual change in emissions")
    plt.title("Average annual emissions change: early vs recent")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figure2_emissions_change.png", dpi=300)
    plt.close()


def plot_correlation_shift(shift_df):
    """Bar chart of how correlations changed between the two time windows."""

    gdp = shift_df[shift_df["Indicator"] == "gdp_pc"].copy()
    renewable = shift_df[shift_df["Indicator"] == "renewable_share"].copy()

    gdp = gdp.set_index("Country Code").loc[COUNTRY_ORDER].reset_index()
    renewable = renewable.set_index("Country Code").loc[COUNTRY_ORDER].reset_index()

    x = np.arange(len(COUNTRY_ORDER))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, gdp["Correlation shift"], width, label="GDP and emissions")
    plt.bar(x + width / 2, renewable["Correlation shift"], width, label="Renewables and emissions")
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(x, [COUNTRY_NAME[code] for code in COUNTRY_ORDER], rotation=30)
    plt.ylabel("Recent correlation minus early correlation")
    plt.title("Change in correlation over time")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figure3_correlation_shift.png", dpi=300)
    plt.close()


def main():
    """Run the full analysis."""

    np.random.seed(42)

    try:
        panel, co2_by_country, gdp_by_country, renewable_by_country = build_panel()
    except FileNotFoundError as error:
        print("File not found:")
        print(error)
        print("Put the three Excel files in the same folder as this script.")
        return

    describe_table = describe_panel(panel)
    latest_table = latest_available_values(panel)
    results_df, shift_df = build_bootstrap_tables(panel)
    summary_df = build_summary_table(results_df, shift_df)

    print("\nDESCRIPTIVE STATISTICS\n")
    print(describe_table.round(3))

    print("\nFIRST FEW ROWS OF THE TRANSPOSED CO2 DATA\n")
    print(co2_by_country.head())

    describe_table.round(3).to_csv("descriptive_statistics.csv")
    latest_table.round(3).to_csv("latest_values.csv", index=False)
    results_df.round(3).to_csv("bootstrap_results.csv", index=False)
    shift_df.round(3).to_csv("correlation_shifts.csv", index=False)
    summary_df.round(3).to_csv("report_summary.csv", index=False)

    plot_emissions_trends(panel)
    plot_emissions_change(results_df)
    plot_correlation_shift(shift_df)

    print("\nDone. The CSV tables and PNG figures have been saved in the same folder as the script.")


if __name__ == "__main__":
    main()
