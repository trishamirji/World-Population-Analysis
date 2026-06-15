import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("world_population.csv")

# =========================================================
# FIRST LOOK AT DATA
# =========================================================

print("First 10 rows of the dataset:")
print(df.head(10))

print("\nDataset Shape (Rows, Columns):")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nColumn Data Types:")
print(df.dtypes)


# =========================================================
# --- DATA CLEANING ---
# =========================================================

print("\nMissing Values Per Column:")
print(df.isnull().sum())


# Fill missing values with 0 to maintain dataset size
df = df.fillna(0)


# Convert numeric columns to numeric datatype
numeric_columns = ["pop2025", "pop2050", "density", "growthRate"]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# Create population growth column
df["Growth_2025_to_2050"] = df["pop2050"] - df["pop2025"]


# Check duplicates
print("\nNumber of Duplicate Rows:")
print(df.duplicated().sum())


# Remove duplicates
df = df.drop_duplicates()


print("\nCleaned Dataset Shape:")
print(df.shape)


# Save cleaned dataset
df.to_csv("outputs/cleaned_world_population.csv", index=False)

print("\nCleaned dataset saved to outputs/cleaned_world_population.csv")


# =========================================================
# --- ANALYSIS ---
# =========================================================

print("\n================ STATISTICAL ANALYSIS ================\n")


# Convert columns to NumPy arrays
population_array = df["pop2025"].values
density_array = df["density"].values


# Total world population
total_population = np.sum(population_array)
print(f"Total World Population (2025): {total_population:,}")


# Average population per country
average_population = np.mean(population_array)
print(f"Average Population per Country (2025): {average_population:,.2f}")


# Maximum population
max_population = np.max(population_array)
print(f"Maximum Population of a Country: {max_population:,}")


# Minimum population
min_population = np.min(population_array)
print(f"Minimum Population of a Country: {min_population:,}")


# Standard deviation
population_std = np.std(population_array)
print(f"Standard Deviation of Population: {population_std:,.2f}")


# Average population density
average_density = np.mean(density_array)
print(f"Average Population Density: {average_density:,.2f}")


print("\n================ COUNTRY ANALYSIS ================\n")


# Top 10 most populated countries
top10_population = df.sort_values(by="pop2025", ascending=False).head(10)

print("Top 10 Most Populated Countries (2025):")
print(top10_population[["country", "pop2025"]])


# Top 10 countries by density
top10_density = df.sort_values(by="density", ascending=False).head(10)

print("\nTop 10 Countries by Population Density:")
print(top10_density[["country", "density"]])


# Country with highest population growth
highest_growth = df.loc[df["Growth_2025_to_2050"].idxmax()]

print("\nCountry With Highest Population Growth:")
print(highest_growth[["country", "Growth_2025_to_2050"]])


# Country with lowest population growth
lowest_growth = df.loc[df["Growth_2025_to_2050"].idxmin()]

print("\nCountry With Lowest Population Growth:")
print(lowest_growth[["country", "Growth_2025_to_2050"]])


# =========================================================
# --- VISUALIZATIONS ---
# =========================================================

print("\n================ GENERATING CHARTS ================\n")


# ---------------------------------------------------------
# Chart 1 – Top 10 Most Populated Countries (Horizontal Bar)
# ---------------------------------------------------------

plt.figure()

plt.barh(top10_population["country"], top10_population["pop2025"])

plt.title("Top 10 Most Populated Countries (2025)")
plt.xlabel("Population")
plt.ylabel("Country")

plt.gca().invert_yaxis() 

plt.savefig("outputs/chart1_top10_population.png", bbox_inches="tight")
#plt.close()


# ---------------------------------------------------------
# Chart 2 – Population of Top 10 Countries (Vertical Bar)
# ---------------------------------------------------------

plt.figure()

plt.bar(
    top10_population["country"],
    top10_population["pop2025"],
    color=["red","blue","green","orange","purple","brown","pink","gray","cyan","gold"]
)

plt.title("Population of Top 10 Countries (2025)")
plt.xlabel("Country")
plt.ylabel("Population")

plt.xticks(rotation=45)

plt.savefig("outputs/chart2_population_bar.png", bbox_inches="tight")
plt.close()


# ---------------------------------------------------------
# Chart 3 – Population Share of Top 10 Countries (Pie Chart)
# ---------------------------------------------------------

plt.figure()

plt.pie(
    top10_population["pop2025"],
    labels=top10_population["country"],
    autopct="%f%%"
)

plt.title("Population Share of Top 10 Countries")

plt.savefig("outputs/chart3_population_pie.png", bbox_inches="tight")
plt.close()


# ---------------------------------------------------------
# Chart 4 – Population Growth (2025 → 2050) Line Chart
# ---------------------------------------------------------

top_growth = df.sort_values(by="Growth_2025_to_2050", ascending=False).head(5)

years = ["2025", "2050"]

plt.figure()

for _, row in top_growth.iterrows():

    plt.plot(
        years,
        [row["pop2025"], row["pop2050"]],
        marker="o",
        label=row["country"]
    )

plt.title("Population Growth Projection (2025 → 2050)")
plt.xlabel("Year")
plt.ylabel("Population")

plt.legend()

plt.savefig("outputs/chart4_population_growth.png", bbox_inches="tight")
plt.close()


# ---------------------------------------------------------
# Chart 5 – Top 10 Countries by Population Density
# ---------------------------------------------------------

plt.figure()

plt.bar(top10_density["country"], top10_density["density"])

plt.title("Top 10 Countries by Population Density")
plt.xlabel("Country")
plt.ylabel("Population Density")

plt.xticks(rotation=45)

plt.savefig("outputs/chart5_density.png", bbox_inches="tight")
plt.close()


print("All 5 charts saved successfully in outputs folder.")