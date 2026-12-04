# %% E-above – Phase 1: descriptive analysis of New York taxi trips
# Data: TLC yellow taxi trip records, January 2015 (`yellow_tripdata_2015-01.parquet`) and the
# taxi zone lookup table (`taxi_zone_lookup.csv`), both from https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
# Field definitions: TLC data dictionary for yellow taxi trips. Reading `.parquet` files needs pyarrow
# (`conda install pyarrow` or `pip install pyarrow`).
# Run it cell by cell in Spyder (Ctrl+Enter runs the current cell). Each cell says which slide it belongs to.
# Every chart is saved as a .png file in the same folder, ready to insert into the slides.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', 1000)

# only the columns we need (saves memory with 12.7 million rows)
cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime', 'passenger_count', 'trip_distance',
        'RatecodeID', 'PULocationID', 'DOLocationID', 'payment_type', 'fare_amount', 'tip_amount', 'total_amount']
full = pd.read_parquet("yellow_tripdata_2015-01.parquet", columns=cols)
zones = pd.read_csv("taxi_zone_lookup.csv")
print(full.shape)

# %% 1. What is in the data?  -> slide 4
# 12.7 million trips are too many to handle comfortably, so we take a random sample of 500,000 trips
# (as in the Pandas slides: `df.sample(..., random_state=42)`).
data = full.sample(500000, random_state=42)
factor = full.shape[0] / data.shape[0]   # to scale counts in the sample up to the whole month
del full

print(data.dtypes)
print("first pickup:", data['tpep_pickup_datetime'].min())
print("last pickup: ", data['tpep_pickup_datetime'].max())
print(data.head())

# %%
# Add zone names: join on the zone number, as in the joins from the Pandas slides
zones = zones.rename(columns={'Borough': 'pu_borough', 'Zone': 'pu_zone'})
data = data.set_index('PULocationID').join(zones.set_index('LocationID')[['pu_borough', 'pu_zone']], how='left')
data = data.reset_index().rename(columns={'index': 'PULocationID'})
print(data[['PULocationID', 'pu_borough', 'pu_zone']].head())

# %% 2. Data quality  -> slide 4
data['minutes'] = (data['tpep_dropoff_datetime'] - data['tpep_pickup_datetime']).dt.total_seconds() / 60

print("duplicates:", data.duplicated().sum())
print("pickups outside January 2015:", (data['tpep_pickup_datetime'].dt.month != 1).sum())

unknown_zone = data['PULocationID'].isin([264, 265])
print(f"unknown pickup zone: {unknown_zone.mean()*100:.1f} %")

implausible = (data['trip_distance'] <= 0) | (data['trip_distance'] > 100) | \
              (data['minutes'] <= 0) | (data['minutes'] > 180) | (data['fare_amount'] <= 0)
print(f"implausible trips: {implausible.mean()*100:.1f} %")

# %%
# Payment type: 1 = card, 2 = cash, 3 = no charge, 4 = dispute (data dictionary)
print(data['payment_type'].value_counts(normalize=True))

# The data dictionary says tips are recorded for card payments only. Check:
cash = data.loc[data['payment_type'] == 2, :]
print(f"cash trips with a tip recorded: {(cash['tip_amount'] > 0).mean()*100:.3f} %")

# %%
clean = data.loc[~unknown_zone & ~implausible, :].copy()
print("trips after cleaning:", clean.shape[0], f"({clean.shape[0] / data.shape[0]*100:.1f} %)")

clean['km'] = clean['trip_distance'] * 1.609      # miles -> km
clean['hour'] = clean['tpep_pickup_datetime'].dt.hour
clean['weekday'] = clean['tpep_pickup_datetime'].dt.dayofweek   # 0 = Monday
print(clean[['km', 'minutes', 'fare_amount']].describe())

# %% 3. What impacts how much tip drivers get? (card payments only)  -> slide 6, chart nyc_tips.png
card = clean.loc[clean['payment_type'] == 1, :].copy()
card['tip_pct'] = card['tip_amount'] / card['fare_amount'] * 100
card = card.loc[(card['tip_pct'] >= 0) & (card['tip_pct'] <= 100), :]

print("card trips:", card.shape[0])
print(f"average tip: {card['tip_pct'].mean():.1f} % of the fare (median {card['tip_pct'].median():.1f} %), "
      f"{card['tip_amount'].mean():.2f} $")
print(f"card trips without tip: {(card['tip_amount'] == 0).mean()*100:.1f} %")

# %%
# Tip by hour of the day
tip_hour = card.groupby('hour')['tip_pct'].mean()
print(tip_hour.round(1))

# Tip by trip distance
bands = [(0, 2, '<2 km'), (2, 5, '2-5'), (5, 10, '5-10'), (10, 20, '10-20'), (20, 300, '>20 km')]
tip_band = []
for low, high, label in bands:
    t = card.loc[(card['km'] > low) & (card['km'] <= high), 'tip_pct'].mean()
    tip_band.append(t)
    print(label, round(t, 1))

# Tip by borough and weekday vs weekend
print(card.groupby('pu_borough')['tip_pct'].agg(['count', 'mean']))
print("weekday:", round(card.loc[card['weekday'] < 5, 'tip_pct'].mean(), 1),
      " weekend:", round(card.loc[card['weekday'] >= 5, 'tip_pct'].mean(), 1))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [2, 1]})
axes[0].plot(tip_hour.index, tip_hour.values, color='#14213D', marker='o')
axes[0].set_ylim(0, 25)
axes[0].set_xticks(range(0, 24, 3))
axes[0].set_xlabel('Hour of pickup')
axes[0].set_ylabel('Average tip (% of fare)')
axes[1].bar(range(len(bands)), tip_band, color='#1F7A5A')
axes[1].set_ylim(0, 25)
axes[1].set_xticks(range(len(bands)))
axes[1].set_xticklabels([b[2] for b in bands])
axes[1].set_xlabel('Trip distance')
for i, v in enumerate(tip_band):
    axes[1].annotate(f"{v:.0f}%", (i, v + 0.4), ha='center')
fig.suptitle('Card payments only (cash tips are not recorded)', x=0.01, ha='left', fontsize=11)
plt.savefig('nyc_tips.png', dpi=160, bbox_inches='tight')
plt.show()

# %% 4. Where and when should e-taxis operate?  -> slide 5, chart nyc_demand.png
print(clean['pu_borough'].value_counts(normalize=True))

top10 = clean['pu_zone'].value_counts().head(10)
print(top10 / clean.shape[0])
print(f"top 10 zones: {top10.sum() / clean.shape[0]*100:.0f} % of pickups")

airports = clean['pu_zone'].isin(['JFK Airport', 'LaGuardia Airport', 'Newark Airport'])
print(f"airport pickups: {airports.mean()*100:.1f} %")

# %%
per_hour = clean['hour'].value_counts(normalize=True).sort_index()
print((per_hour * 100).round(1))
print("busiest hour:", per_hour.idxmax(), " quietest hour:", per_hour.idxmin(),
      " ratio:", round(per_hour.max() / per_hour.min(), 1))
print(f"6 pm to 11 pm: {per_hour.loc[18:22].sum()*100:.0f} % of trips")

# %%
# Trips per hour on an average day, scaled up to the whole month
clean['date'] = clean['tpep_pickup_datetime'].dt.date
groups = [('Mon-Thu', [0, 1, 2, 3]), ('Friday', [4]), ('Saturday', [5]), ('Sunday', [6])]
colors = ['#14213D', '#7FA3C9', '#1F7A5A', '#B9BDC4']

fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [1, 1.2]})
axes[0].barh(range(10), (top10[::-1] / clean.shape[0] * 100).values, color='#14213D')
axes[0].set_yticks(range(10))
axes[0].set_yticklabels(top10.index[::-1])
axes[0].set_xlabel('Share of all pickups (%)')
axes[0].set_title('Top 10 pickup zones', loc='left')
for (name, days), col in zip(groups, colors):
    g = clean.loc[clean['weekday'].isin(days), :]
    n_days = g['date'].nunique()
    trips = g['hour'].value_counts().sort_index() / n_days * factor
    axes[1].plot(trips.index, trips.values, color=col, marker='o', markersize=4, label=name)
axes[1].set_xticks(range(0, 24, 3))
axes[1].set_xlabel('Hour of pickup')
axes[1].set_ylabel('Trips per hour (all of NYC)')
axes[1].set_title('Trips per hour on an average day, January 2015', loc='left')
axes[1].legend(frameon=False)
plt.savefig('nyc_demand.png', dpi=160, bbox_inches='tight')
plt.show()

# %% 5. Do e-taxis face range issues?  -> slide 7, chart nyc_range.png
print(clean['km'].quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1))
print("median trip time (minutes):", clean['minutes'].median())
for limit in [10, 20, 30]:
    print(f"trips over {limit} km: {(clean['km'] > limit).mean()*100:.1f} %")

airport_trips = clean.loc[clean['RatecodeID'].isin([2, 3]) | airports, :]
print(f"airport trips: {airport_trips.shape[0] / clean.shape[0]*100:.1f} % of trips, "
      f"median {airport_trips['km'].median():.0f} km")
# Note: this data has no taxi ID, so we cannot add up the distance one taxi drives per day

# %%
median_km = clean['km'].median()
p95 = clean['km'].quantile(0.95)

plt.figure(figsize=(11, 5.5))
plt.hist(clean['km'], bins=80, range=(0, 40), color='#14213D')
plt.axvline(median_km, color='#1F7A5A', linewidth=2)
plt.axvline(p95, color='#1F7A5A', linewidth=2)
plt.annotate(f"Median {median_km:.1f} km", (median_km + 0.4, 60000), color='#1F7A5A')
plt.annotate(f"95% of trips < {p95:.0f} km", (p95 + 0.4, 60000), color='#1F7A5A')
plt.xlabel('Trip distance with passenger (km; trips over 40 km not shown)')
plt.ylabel('Trips in sample')
plt.savefig('nyc_range.png', dpi=160, bbox_inches='tight')
plt.show()

# %% 6. Own question (our X factor): where do the cars end up?  -> slide 8, chart nyc_flows.png
# A taxi that drops a passenger where few people need a taxi often drives back empty.
# For an e-taxi, empty kilometres use battery and earn nothing. So we compare drop-offs and pickups per borough.
zones_do = pd.read_csv("taxi_zone_lookup.csv").rename(columns={'Borough': 'do_borough', 'Zone': 'do_zone'})
clean = clean.set_index('DOLocationID').join(zones_do.set_index('LocationID')[['do_borough', 'do_zone']], how='left')
clean = clean.reset_index().rename(columns={'index': 'DOLocationID'})

flows = pd.DataFrame({'pickups': clean['pu_borough'].value_counts(),
                      'dropoffs': clean['do_borough'].value_counts()})
flows['dropoffs_per_pickup'] = flows['dropoffs'] / flows['pickups']
flows = flows.loc[['Manhattan', 'Queens', 'Brooklyn', 'Bronx'], :]   # Staten Island and Newark: too few trips
flows[['pickups', 'dropoffs']] = flows[['pickups', 'dropoffs']].astype(int)
print(flows.round(2))

manhattan_out = clean.loc[clean['pu_borough'] == 'Manhattan', 'do_borough']
print(f"Manhattan pickups that end outside Manhattan: {(manhattan_out != 'Manhattan').mean()*100:.1f} %")

# How many cars end up there without a passenger back? Excess = drop-offs - pickups, scaled to the whole month.
# Upper estimate: some drivers will still find a passenger or wait.
excess = (flows.loc[['Brooklyn', 'Bronx'], 'dropoffs'] - flows.loc[['Brooklyn', 'Bronx'], 'pickups']).sum()
empty_month = excess * factor
to_outer = clean.loc[(clean['pu_borough'] == 'Manhattan') & (clean['do_borough'].isin(['Brooklyn', 'Bronx'])), 'km']
print(f"excess drop-offs in Brooklyn and the Bronx (sample): {excess:,}")
print(f"scaled to January: {empty_month:,.0f} empty returns, about {empty_month / 31:,.0f} per day")
print(f"median trip Manhattan -> Brooklyn/Bronx: {to_outer.median():.1f} km "
      f"-> about {empty_month * to_outer.median() / 1e6:.1f} million empty km per month")

# Airports: more pickups than drop-offs, so a car that drops someone there can find a return trip
for zone_id, name in [(132, 'JFK'), (138, 'LaGuardia')]:
    print(name, "drop-offs:", (clean['DOLocationID'] == zone_id).sum(), " pickups:", (clean['PULocationID'] == zone_id).sum())

# %%
plt.figure(figsize=(9, 4.5))
colors = ['#1F7A5A' if v > 1.5 else '#14213D' for v in flows['dropoffs_per_pickup']]
plt.barh(flows.index[::-1], flows['dropoffs_per_pickup'][::-1], color=colors[::-1])
plt.axvline(1, color='#6B7280', linestyle='--', linewidth=1)
for y, v in enumerate(flows['dropoffs_per_pickup'][::-1]):
    plt.text(v + 0.1, y, f"{v:.2f}" if v < 1.5 else f"{v:.1f}", va='center')
plt.xlabel("Drop-offs per pickup (1 = balanced; above 1 = cars arrive, few passengers leave)")
plt.title("Where the cars end up, January 2015", loc='left')
plt.savefig('nyc_flows.png', dpi=160, bbox_inches='tight')
plt.show()

# %% 7. Backup: correlation of trip features (preparation for the Phase 2 tip model)  -> backup slide 12, chart nyc_correlation.png
# As in the regression slides (39–41): features should correlate with the label (tip),
# but not with each other (redundant features).
import seaborn as sns

features = card[['km', 'minutes', 'fare_amount', 'tip_amount', 'tip_pct', 'passenger_count', 'hour']]

# compute the correlation matrix
corr_matrix = features.corr()
print(corr_matrix.round(2))

# %%
# Heat map of the correlation matrix (red = positive, blue = negative)
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1,
            xticklabels=['Distance', 'Trip time', 'Fare', 'Tip $', 'Tip %', 'Passengers', 'Hour'],
            yticklabels=['Distance', 'Trip time', 'Fare', 'Tip $', 'Tip %', 'Passengers', 'Hour'])
plt.title('Correlation of trip features, card trips', loc='left')
plt.savefig('nyc_correlation.png', dpi=160, bbox_inches='tight')
plt.show()

# %%
# Visual check as on slide 40 (on 2,000 trips, otherwise the plot is very slow)
sns.pairplot(card[['km', 'fare_amount', 'tip_amount', 'tip_pct']].sample(2000, random_state=42))
plt.show()

# %% 8. Every number on the slides, in one place  -> backup slide 11 (and slides 3-8, 12)
print("--- Data quality (slides 3, 4) ---")
print(f"97.5%: trips after cleaning / sampled trips = {clean.shape[0]:,} / {data.shape[0]:,} "
      f"= {clean.shape[0] / data.shape[0]*100:.1f} %")
print(f"38%: cash payments = {(data['payment_type'] == 2).mean()*100:.0f} % of sampled trips")

print("--- Where and when (slides 3, 5) ---")
manhattan = (clean['pu_borough'] == 'Manhattan').sum()
print(f"93%: Manhattan pickups / cleaned trips = {manhattan:,} / {clean.shape[0]:,} = {manhattan / clean.shape[0]*100:.0f} %")
print("peak hours:", list(per_hour.sort_values(ascending=False).index[:2]), "(18 = 6 pm, 19 = 7 pm)")

print("--- Tips (slides 3, 6) ---")
print(f"21%: average of tip / fare x 100 over {card.shape[0]:,} card trips = {card['tip_pct'].mean():.1f} %")

print("--- Range (slide 7) ---")
print(f"95% of trips under {clean['km'].quantile(0.95):.1f} km; median trip {clean['km'].median():.1f} km")

print("--- X factor: where the cars end up (slides 3, 8) ---")
bk = flows.loc['Brooklyn']
print(f"Brooklyn: drop-offs / pickups = {int(bk['dropoffs']):,} / {int(bk['pickups']):,} = {bk['dropoffs_per_pickup']:.1f}")
bx = flows.loc['Bronx']
print(f"Bronx: drop-offs / pickups = {int(bx['dropoffs']):,} / {int(bx['pickups']):,} = {bx['dropoffs_per_pickup']:.1f}")

print(f"empty returns: ({int(bk['dropoffs'] - bk['pickups']):,} + {int(bx['dropoffs'] - bx['pickups']):,}) x {factor:.1f} = {empty_month:,.0f} per month = {empty_month / 31:,.0f} per day")
print(f"empty km: {empty_month:,.0f} x {to_outer.median():.1f} km = {empty_month * to_outer.median() / 1e6:.1f} million per month")

print("--- Correlation (slide 12) ---")
print(f"r = {card['km'].corr(card['fare_amount']):.2f} between distance and fare ({card.shape[0]:,} card trips)")

# %% 9. Summer check: do the findings hold in July 2015?  -> slide 9 (January vs July table) and backup slide 13
# Needs yellow_tripdata_2015-07.parquet in the same folder (TLC website, Yellow Taxi Trip Records, 2015, July).
# The function repeats the same steps as above (sample, clean, measure) for any month.
def month_summary(file, month, days):
    full = pd.read_parquet(file, columns=cols)
    n_month = full.shape[0]
    sample = full.sample(500000, random_state=42)
    f = n_month / sample.shape[0]
    del full
    z = pd.read_csv("taxi_zone_lookup.csv").set_index('LocationID')
    sample['pu_borough'] = sample['PULocationID'].map(z['Borough'])
    sample['do_borough'] = sample['DOLocationID'].map(z['Borough'])
    sample['minutes'] = (sample['tpep_dropoff_datetime'] - sample['tpep_pickup_datetime']).dt.total_seconds() / 60
    unknown = sample['PULocationID'].isin([264, 265])
    bad = (sample['trip_distance'] <= 0) | (sample['trip_distance'] > 100) | \
          (sample['minutes'] <= 0) | (sample['minutes'] > 180) | (sample['fare_amount'] <= 0)
    c = sample.loc[~unknown & ~bad, :].copy()
    c['km'] = c['trip_distance'] * 1.609
    c['hour'] = c['tpep_pickup_datetime'].dt.hour
    cd = c.loc[c['payment_type'] == 1, :].copy()
    cd['tip_pct'] = cd['tip_amount'] / cd['fare_amount'] * 100
    cd = cd.loc[(cd['tip_pct'] >= 0) & (cd['tip_pct'] <= 100), :]
    fl = pd.DataFrame({'pickups': c['pu_borough'].value_counts(), 'dropoffs': c['do_borough'].value_counts()})
    ex = (fl.loc[['Brooklyn', 'Bronx'], 'dropoffs'] - fl.loc[['Brooklyn', 'Bronx'], 'pickups']).sum()
    back = c.loc[(c['pu_borough'] == 'Manhattan') & c['do_borough'].isin(['Brooklyn', 'Bronx']), 'km'].median()
    return pd.Series({
        'trips in month (m)': round(n_month / 1e6, 1),
        'usable %': round(c.shape[0] / sample.shape[0] * 100, 1),
        'cash %': round((sample['payment_type'] == 2).mean() * 100, 1),
        'Manhattan pickups %': round((c['pu_borough'] == 'Manhattan').mean() * 100, 1),
        'busiest hours': list(c['hour'].value_counts().index[:2]),
        'card tip %': round(cd['tip_pct'].mean(), 1),
        '95% of trips under (km)': round(c['km'].quantile(0.95), 1),
        'Brooklyn drop-offs per pickup': round(fl.loc['Brooklyn', 'dropoffs'] / fl.loc['Brooklyn', 'pickups'], 1),
        'Bronx drop-offs per pickup': round(fl.loc['Bronx', 'dropoffs'] / fl.loc['Bronx', 'pickups'], 1),
        'excess drop-offs (sample)': int(ex),
        'scale factor': round(f, 1),
        'empty returns per day': int(round(ex * f / days)),
        'empty km per month (m)': round(ex * f * back / 1e6, 1),
        'r distance-fare': round(cd['km'].corr(cd['fare_amount']), 2)})

season = pd.DataFrame({'January 2015': month_summary("yellow_tripdata_2015-01.parquet", 1, 31),
                       'July 2015': month_summary("yellow_tripdata_2015-07.parquet", 7, 31)})
print(season)
